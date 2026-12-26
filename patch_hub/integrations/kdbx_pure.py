"""Permissive-licensed (MIT / Apache-2.0) pure Python KDBX 3.1 / 4.x in-memory reader & writer.

Replaces GPL-3.0 `pykeepass` using ONLY `cryptography` (Apache-2.0/BSD),
`argon2-cffi` (MIT), and the Python standard library.

Security invariants:
- Master password is used strictly in memory and never stored or logged.
- `read_kdbx_entries` NEVER decrypts or returns entry passwords, TOTP seeds,
  or raw notes; it only inspects non-sensitive metadata (`title`, `username`,
  `url`, `group`, `has_totp`).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import os
from pathlib import Path
import re
import struct
from typing import Any
import uuid
import xml.etree.ElementTree as ET
import zlib

from argon2.low_level import Type as Argon2Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

_SIG1 = 0x9AA2D903
_SIG2 = 0xB54BFB67

_CIPHER_AES256 = bytes.fromhex("31c1f2e6bf714350be5805216afc5aff")
_CIPHER_CHACHA20 = bytes.fromhex("d6038a2b8b6f4cb5a524339a31dbb59a")

_KDF_AES = bytes.fromhex("c9d9f39a628a4460bf740d08c18a4fea")
_KDF_ARGON2D = bytes.fromhex("ef636ddf8c29444b91f7a9a403e30a0c")
_KDF_ARGON2ID = bytes.fromhex("9e298b1956db4773b23dfc3ec6f0a1e6")

_V4_HEADER_END = 0
_V4_HEADER_CIPHER_ID = 2
_V4_HEADER_COMPRESSION = 3
_V4_HEADER_MASTER_SEED = 4
_V4_HEADER_TRANSFORM_SEED = 5  # v3
_V4_HEADER_TRANSFORM_ROUNDS = 6  # v3
_V4_HEADER_ENCRYPTION_IV = 7
_V4_HEADER_PROTECTED_STREAM_KEY = 8  # v3
_V4_HEADER_STREAM_START_BYTES = 9  # v3
_V4_HEADER_INNER_RANDOM_STREAM_ID = 10  # v3
_V4_HEADER_KDF_PARAMS = 11  # v4

_INNER_HEADER_END = 0
_INNER_HEADER_STREAM_ID = 1
_INNER_HEADER_STREAM_KEY = 2

_VAR_UINT32 = 0x04
_VAR_UINT64 = 0x05
_VAR_BOOL = 0x08
_VAR_INT32 = 0x0C
_VAR_INT64 = 0x0D
_VAR_STRING = 0x18
_VAR_BYTES = 0x42

MAX_ARGON2_MEMORY_BYTES = 1024 * 1024 * 1024  # 1 GiB
MAX_ARGON2_ITERATIONS = 64
MAX_ARGON2_PARALLELISM = 16
MAX_AES_KDF_ROUNDS = 10_000_000
MAX_KDBX_DECOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_KDBX_XML_BYTES = 64 * 1024 * 1024  # 64 MiB

_XML_DTD_OR_ENTITY_RE = re.compile(rb"<!\s*(?:doctype|entity)\b", re.IGNORECASE)


def _read_variant_dict(data: bytes) -> dict[str, Any]:
    if len(data) < 2:
        raise ValueError("Truncated KDBX VariantDictionary")
    pos = 2  # version (uint16 LE)
    out: dict[str, Any] = {}
    total = len(data)
    while pos < total:
        vtype = data[pos]
        pos += 1
        if vtype == 0:
            break
        if pos + 4 > total:
            raise ValueError("Truncated VariantDictionary key length")
        klen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + klen > total:
            raise ValueError("Truncated VariantDictionary key")
        key = data[pos : pos + klen].decode("utf-8")
        pos += klen
        if pos + 4 > total:
            raise ValueError("Truncated VariantDictionary value length")
        vlen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + vlen > total:
            raise ValueError("Truncated VariantDictionary value")
        raw = data[pos : pos + vlen]
        pos += vlen
        if vtype == _VAR_UINT32:
            if len(raw) != 4:
                raise ValueError("Invalid VariantDictionary uint32 length")
            out[key] = struct.unpack("<I", raw)[0]
        elif vtype == _VAR_UINT64:
            if len(raw) != 8:
                raise ValueError("Invalid VariantDictionary uint64 length")
            out[key] = struct.unpack("<Q", raw)[0]
        elif vtype == _VAR_INT32:
            if len(raw) != 4:
                raise ValueError("Invalid VariantDictionary int32 length")
            out[key] = struct.unpack("<i", raw)[0]
        elif vtype == _VAR_INT64:
            if len(raw) != 8:
                raise ValueError("Invalid VariantDictionary int64 length")
            out[key] = struct.unpack("<q", raw)[0]
        elif vtype == _VAR_BOOL:
            out[key] = bool(raw[0]) if raw else False
        elif vtype == _VAR_STRING:
            out[key] = raw.decode("utf-8")
        else:
            out[key] = raw
    return out


def _encode_variant_dict(items: list[tuple[int, str, bytes]]) -> bytes:
    buf = bytearray(struct.pack("<H", 0x0100))
    for vtype, key, val_bytes in items:
        kb = key.encode("utf-8")
        buf.append(vtype)
        buf.extend(struct.pack("<I", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", len(val_bytes)))
        buf.extend(val_bytes)
    buf.append(0)
    return bytes(buf)


def _derive_composite_key(master_password: str) -> bytes:
    pw_hash = hashlib.sha256(master_password.encode("utf-8")).digest()
    return hashlib.sha256(pw_hash).digest()


def _transform_aes_kdf(composite_key: bytes, seed: bytes, rounds: int) -> bytes:
    if len(seed) != 32:
        raise ValueError("Invalid AES-KDF seed length")
    n_rounds = int(rounds)
    if n_rounds < 1 or n_rounds > MAX_AES_KDF_ROUNDS:
        raise ValueError(f"KDBX AES-KDF rounds out of safe bounds: {n_rounds}")
    encryptor = Cipher(algorithms.AES(seed), modes.ECB()).encryptor()
    left = composite_key[:16]
    right = composite_key[16:32]
    for _ in range(n_rounds):
        left = encryptor.update(left)
        right = encryptor.update(right)
    encryptor.finalize()
    return hashlib.sha256(left + right).digest()


def _derive_transformed_key(composite_key: bytes, kdf_params: dict[str, Any]) -> bytes:
    kdf_uuid = kdf_params.get("$UUID")
    if kdf_uuid in (_KDF_ARGON2D, _KDF_ARGON2ID):
        salt = bytes(kdf_params["S"])
        parallelism = int(kdf_params["P"])
        memory_bytes = int(kdf_params["M"])
        iterations = int(kdf_params["I"])
        version = int(kdf_params.get("V", 0x13))
        if (
            memory_bytes < 1024
            or memory_bytes > MAX_ARGON2_MEMORY_BYTES
            or iterations < 1
            or iterations > MAX_ARGON2_ITERATIONS
            or parallelism < 1
            or parallelism > MAX_ARGON2_PARALLELISM
        ):
            raise ValueError("Argon2 KDF parameters exceed safety bounds")
        a_type = Argon2Type.ID if kdf_uuid == _KDF_ARGON2ID else Argon2Type.D
        return hash_secret_raw(
            secret=composite_key,
            salt=salt,
            time_cost=iterations,
            memory_cost=max(8, memory_bytes // 1024),
            parallelism=parallelism,
            hash_len=32,
            type=a_type,
            version=version,
        )
    if kdf_uuid == _KDF_AES:
        seed = bytes(kdf_params["S"])
        rounds = int(kdf_params["R"])
        if rounds < 1 or rounds > MAX_AES_KDF_ROUNDS:
            raise ValueError(f"KDBX AES-KDF rounds out of safe bounds: {rounds}")
        return _transform_aes_kdf(composite_key, seed, rounds)
    raise ValueError("Unsupported KDBX KDF algorithm")


def _compute_hmac_block_key(block_index: int, hmac_key64: bytes) -> bytes:
    return hashlib.sha512(struct.pack("<Q", block_index) + hmac_key64).digest()


def _decrypt_outer(cipher_id: bytes, key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
    if cipher_id == _CIPHER_AES256:
        if len(iv) != 16:
            raise ValueError("Invalid AES-256-CBC IV length")
        dec = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
        padded = dec.update(ciphertext) + dec.finalize()
        if not padded:
            return b""
        pad_len = padded[-1]
        if pad_len < 1 or pad_len > 16 or padded[-pad_len:] != bytes([pad_len]) * pad_len:
            raise ValueError("Invalid KDBX master password or corrupted vault")
        return padded[:-pad_len]
    if cipher_id == _CIPHER_CHACHA20:
        if len(iv) != 12:
            raise ValueError("Invalid ChaCha20 nonce length")
        # cryptography's ChaCha20 expects a 16-byte nonce: 4-byte LE counter (0) + 12-byte nonce
        nonce16 = b"\x00\x00\x00\x00" + iv
        dec = Cipher(algorithms.ChaCha20(key, nonce16), mode=None).decryptor()
        return dec.update(ciphertext) + dec.finalize()
    raise ValueError("Unsupported KDBX outer cipher")


def _encrypt_outer(cipher_id: bytes, key: bytes, iv: bytes, plaintext: bytes) -> bytes:
    if cipher_id == _CIPHER_AES256:
        pad_len = 16 - (len(plaintext) % 16)
        padded = plaintext + bytes([pad_len]) * pad_len
        enc = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
        return enc.update(padded) + enc.finalize()
    if cipher_id == _CIPHER_CHACHA20:
        nonce16 = b"\x00\x00\x00\x00" + iv
        enc = Cipher(algorithms.ChaCha20(key, nonce16), mode=None).encryptor()
        return enc.update(plaintext) + enc.finalize()
    raise ValueError("Unsupported KDBX outer cipher")


def _parse_hmac_block_stream(data: bytes, hmac_key64: bytes) -> bytes:
    pos = 0
    block_idx = 0
    out = bytearray()
    total = len(data)
    while pos < total:
        if pos + 36 > total:
            raise ValueError("Truncated KDBX HMAC block header")
        expected_hmac = data[pos : pos + 32]
        pos += 32
        blen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + blen > total:
            raise ValueError("Truncated KDBX HMAC block payload")
        block = data[pos : pos + blen]
        pos += blen
        msg = struct.pack("<Q", block_idx) + struct.pack("<I", blen) + block
        bkey = _compute_hmac_block_key(block_idx, hmac_key64)
        actual_hmac = hmac.new(bkey, msg, hashlib.sha256).digest()
        if not hmac.compare_digest(actual_hmac, expected_hmac):
            raise ValueError("Invalid KDBX master password or corrupted vault")
        if blen == 0:
            break
        out.extend(block)
        block_idx += 1
    return bytes(out)


def _build_hmac_block_stream(payload: bytes, hmac_key64: bytes, block_size: int = 1048576) -> bytes:
    out = bytearray()
    idx = 0
    pos = 0
    while pos < len(payload):
        chunk = payload[pos : pos + block_size]
        pos += len(chunk)
        bkey = _compute_hmac_block_key(idx, hmac_key64)
        msg = struct.pack("<Q", idx) + struct.pack("<I", len(chunk)) + chunk
        out.extend(hmac.new(bkey, msg, hashlib.sha256).digest())
        out.extend(struct.pack("<I", len(chunk)))
        out.extend(chunk)
        idx += 1
    # Terminating empty block
    bkey = _compute_hmac_block_key(idx, hmac_key64)
    msg = struct.pack("<Q", idx) + struct.pack("<I", 0)
    out.extend(hmac.new(bkey, msg, hashlib.sha256).digest())
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def _parse_hashed_block_stream(data: bytes) -> bytes:
    pos = 0
    out = bytearray()
    total = len(data)
    expected_idx = 0
    while pos < total:
        if pos + 40 > total:
            raise ValueError("Truncated KDBX v3 hashed block header")
        idx = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        h = data[pos : pos + 32]
        pos += 32
        blen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if idx != expected_idx:
            raise ValueError("KDBX v3 block index mismatch")
        if blen == 0:
            break
        if pos + blen > total:
            raise ValueError("Truncated KDBX v3 hashed block payload")
        block = data[pos : pos + blen]
        pos += blen
        if not hmac.compare_digest(hashlib.sha256(block).digest(), h):
            raise ValueError("KDBX v3 block SHA-256 mismatch")
        out.extend(block)
        expected_idx += 1
    return bytes(out)


def _safe_gzip_decompress(data: bytes, max_bytes: int = MAX_KDBX_DECOMPRESSED_BYTES) -> bytes:
    """Stream-decompress a GZip payload with a strict upper bound to defeat GZip bombs."""
    if not data:
        raise ValueError("Empty KDBX GZip stream")
    if max_bytes < 1:
        raise ValueError("Invalid max_bytes limit")

    step = 64 * 1024
    out = bytearray()
    pending = memoryview(data)
    try:
        while pending:
            dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
            pos = 0
            n_pending = len(pending)
            while pos < n_pending or dobj.unconsumed_tail:
                remaining = max_bytes - len(out)
                limit = min(step, max(1, remaining + 1))
                if dobj.unconsumed_tail:
                    chunk_out = dobj.decompress(dobj.unconsumed_tail, limit)
                else:
                    end = min(n_pending, pos + step)
                    chunk_out = dobj.decompress(pending[pos:end], limit)
                    pos = end
                if chunk_out:
                    out.extend(chunk_out)
                    if len(out) > max_bytes:
                        raise ValueError("KDBX decompressed payload exceeds 64 MiB safety limit")
            flushed = dobj.flush()
            if flushed:
                out.extend(flushed)
                if len(out) > max_bytes:
                    raise ValueError("KDBX decompressed payload exceeds 64 MiB safety limit")
            if not dobj.eof:
                raise ValueError("Truncated KDBX GZip stream")
            if dobj.unused_data:
                pending = memoryview(dobj.unused_data)
            else:
                break
    except zlib.error as exc:
        raise ValueError("Corrupted KDBX GZip payload") from exc
    return bytes(out)


def _strip_inner_header_v4(data: bytes) -> bytes:
    pos = 0
    total = len(data)
    while pos < total:
        if pos + 5 > total:
            raise ValueError("Truncated KDBX v4 inner header")
        fid = data[pos]
        pos += 1
        flen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + flen > total:
            raise ValueError("Truncated KDBX v4 inner header payload")
        pos += flen
        if fid == _INNER_HEADER_END:
            return data[pos:]
    raise ValueError("Missing KDBX v4 inner header terminator")


def _extract_entries_from_xml(xml_bytes: bytes) -> list[dict[str, Any]]:
    if len(xml_bytes) > MAX_KDBX_XML_BYTES:
        raise ValueError("KDBX XML payload exceeds 64 MiB safety limit")
    head_low = xml_bytes[:65536].lower()
    if b"<!doctype" in head_low or b"<!entity" in head_low or _XML_DTD_OR_ENTITY_RE.search(xml_bytes):
        raise ValueError("Forbidden XML DTD or ENTITY declaration in KDBX payload")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError("Invalid KDBX XML payload") from exc

    root_group = root.find("./Root/Group")
    if root_group is None:
        return []

    entries: list[dict[str, Any]] = []

    def _walk_group(grp: ET.Element, is_recycle: bool = False) -> None:
        gname = (grp.findtext("Name") or "").strip()
        # Skip Recycle Bin entries
        if is_recycle or gname.lower() in {"recycle bin", "回收站"}:
            return
        for entry_el in grp.findall("Entry"):
            title = ""
            username = ""
            url = ""
            has_totp = False
            for str_el in entry_el.findall("String"):
                key = (str_el.findtext("Key") or "").strip()
                val_el = str_el.find("Value")
                val_text = (val_el.text or "").strip() if val_el is not None else ""
                is_protected = (
                    val_el is not None
                    and str(val_el.attrib.get("Protected", "")).lower() == "true"
                )
                kl = key.lower()
                if kl == "title":
                    title = val_text
                elif kl == "username":
                    username = val_text
                elif kl == "url":
                    url = val_text
                elif ("totp" in kl or kl == "otp" or "2fa" in kl or "timeotp-secret" in kl) and (
                    val_text or is_protected
                ):
                    has_totp = True
            entries.append(
                {
                    "title": title,
                    "username": username,
                    "url": url,
                    "group": gname,
                    "has_totp": has_totp,
                }
            )
        for child_grp in grp.findall("Group"):
            _walk_group(child_grp, is_recycle=False)

    _walk_group(root_group, is_recycle=False)
    return entries


def read_kdbx_entries(kdbx_path: str | Path, master_password: str) -> list[dict[str, Any]]:
    """Decrypt a KDBX 3.1 or 4.x vault strictly in memory and return non-secret entry metadata."""
    data = Path(kdbx_path).read_bytes()
    if len(data) < 12:
        raise ValueError("Invalid KDBX file (too small)")

    sig1, sig2, ver_minor, ver_major = struct.unpack_from("<IIHH", data, 0)
    if sig1 != _SIG1 or sig2 != _SIG2:
        raise ValueError("Invalid KDBX file signature")
    if ver_major not in (3, 4):
        raise ValueError(f"Unsupported KDBX major version: {ver_major}.{ver_minor}")

    pos = 12
    headers: dict[int, bytes] = {}
    len_fmt = "<I" if ver_major == 4 else "<H"
    len_size = 4 if ver_major == 4 else 2

    while True:
        if pos + 1 + len_size > len(data):
            raise ValueError("Truncated KDBX outer header")
        fid = data[pos]
        pos += 1
        flen = struct.unpack_from(len_fmt, data, pos)[0]
        pos += len_size
        if pos + flen > len(data):
            raise ValueError("Truncated KDBX outer header value")
        val = data[pos : pos + flen]
        pos += flen
        headers[fid] = val
        if fid == _V4_HEADER_END:
            break

    header_bytes = data[:pos]
    cipher_id = headers.get(_V4_HEADER_CIPHER_ID, b"")
    raw_comp = headers.get(_V4_HEADER_COMPRESSION, b"\x00\x00\x00\x00")
    if len(raw_comp) != 4:
        raise ValueError("Invalid KDBX compression header length")
    compression = struct.unpack("<I", raw_comp)[0]
    master_seed = headers.get(_V4_HEADER_MASTER_SEED, b"")
    enc_iv = headers.get(_V4_HEADER_ENCRYPTION_IV, b"")
    composite_key = _derive_composite_key(master_password)

    if ver_major == 4:
        if pos + 64 > len(data):
            raise ValueError("Truncated KDBX v4 header checksums")
        hdr_sha = data[pos : pos + 32]
        hdr_hmac = data[pos + 32 : pos + 64]
        pos += 64
        if not hmac.compare_digest(hashlib.sha256(header_bytes).digest(), hdr_sha):
            raise ValueError("Corrupted KDBX v4 header SHA-256")

        kdf_params = _read_variant_dict(headers.get(_V4_HEADER_KDF_PARAMS, b""))
        transformed = _derive_transformed_key(composite_key, kdf_params)
        master_key = hashlib.sha256(master_seed + transformed).digest()
        hmac_key64 = hashlib.sha512(master_seed + transformed + b"\x01").digest()

        hdr_hmac_key = _compute_hmac_block_key(0xFFFFFFFFFFFFFFFF, hmac_key64)
        calc_hdr_hmac = hmac.new(hdr_hmac_key, header_bytes, hashlib.sha256).digest()
        if not hmac.compare_digest(calc_hdr_hmac, hdr_hmac):
            raise ValueError("Invalid KDBX master password or corrupted vault")

        raw_stream = _parse_hmac_block_stream(data[pos:], hmac_key64)
        inner = _decrypt_outer(cipher_id, master_key, enc_iv, raw_stream)
        if compression == 1:
            inner = _safe_gzip_decompress(inner)
        elif compression != 0:
            raise ValueError(f"Unsupported KDBX compression: {compression}")
        xml_bytes = _strip_inner_header_v4(inner)
        return _extract_entries_from_xml(xml_bytes)

    # KDBX 3.1
    t_seed = headers.get(_V4_HEADER_TRANSFORM_SEED, b"")
    raw_rounds = headers.get(_V4_HEADER_TRANSFORM_ROUNDS, struct.pack("<Q", 6000))
    if len(raw_rounds) != 8:
        raise ValueError("Invalid KDBX v3 transform rounds field length")
    t_rounds = struct.unpack("<Q", raw_rounds)[0]
    if t_rounds < 1 or t_rounds > MAX_AES_KDF_ROUNDS:
        raise ValueError(f"KDBX v3 AES-KDF rounds out of safe bounds: {t_rounds}")
    stream_start = headers.get(_V4_HEADER_STREAM_START_BYTES, b"")
    transformed = _transform_aes_kdf(composite_key, t_seed, t_rounds)
    master_key = hashlib.sha256(master_seed + transformed).digest()
    decrypted = _decrypt_outer(cipher_id, master_key, enc_iv, data[pos:])
    if not stream_start or not decrypted.startswith(stream_start):
        raise ValueError("Invalid KDBX master password or corrupted vault")
    payload = _parse_hashed_block_stream(decrypted[len(stream_start) :])
    if compression == 1:
        payload = _safe_gzip_decompress(payload)
    elif compression != 0:
        raise ValueError(f"Unsupported KDBX compression: {compression}")
    return _extract_entries_from_xml(payload)


def create_kdbx_v4(
    out_path: str | Path,
    master_password: str,
    entries: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a standard KeePass KDBX 4.0 vault (Argon2id + ChaCha20 + HMAC + GZip)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    master_seed = os.urandom(32)
    salt = os.urandom(32)
    enc_iv = os.urandom(12)  # ChaCha20 nonce
    inner_stream_key = os.urandom(64)

    kdf_dict = _encode_variant_dict(
        [
            (_VAR_BYTES, "$UUID", _KDF_ARGON2ID),
            (_VAR_BYTES, "S", salt),
            (_VAR_UINT32, "P", struct.pack("<I", 2)),
            (_VAR_UINT64, "M", struct.pack("<Q", 64 * 1024 * 1024)),
            (_VAR_UINT64, "I", struct.pack("<Q", 2)),
            (_VAR_UINT32, "V", struct.pack("<I", 0x13)),
        ]
    )

    kdf_params = _read_variant_dict(kdf_dict)
    composite_key = _derive_composite_key(master_password)
    transformed = _derive_transformed_key(composite_key, kdf_params)
    master_key = hashlib.sha256(master_seed + transformed).digest()
    hmac_key64 = hashlib.sha512(master_seed + transformed + b"\x01").digest()

    hdr = bytearray(struct.pack("<IIHH", _SIG1, _SIG2, 0, 4))

    def _add_hdr(fid: int, val: bytes) -> None:
        hdr.append(fid)
        hdr.extend(struct.pack("<I", len(val)))
        hdr.extend(val)

    _add_hdr(_V4_HEADER_CIPHER_ID, _CIPHER_CHACHA20)
    _add_hdr(_V4_HEADER_COMPRESSION, struct.pack("<I", 1))
    _add_hdr(_V4_HEADER_MASTER_SEED, master_seed)
    _add_hdr(_V4_HEADER_ENCRYPTION_IV, enc_iv)
    _add_hdr(_V4_HEADER_KDF_PARAMS, kdf_dict)
    _add_hdr(_V4_HEADER_END, b"\r\n\r\n")
    header_bytes = bytes(hdr)

    hdr_sha = hashlib.sha256(header_bytes).digest()
    hdr_hmac_key = _compute_hmac_block_key(0xFFFFFFFFFFFFFFFF, hmac_key64)
    hdr_hmac = hmac.new(hdr_hmac_key, header_bytes, hashlib.sha256).digest()

    # Build inner XML
    kf_el = ET.Element("KeePassFile")
    meta_el = ET.SubElement(kf_el, "Meta")
    ET.SubElement(meta_el, "Generator").text = "PatchHub"
    ET.SubElement(meta_el, "DatabaseName").text = "PatchHubVault"
    root_el = ET.SubElement(kf_el, "Root")
    grp_el = ET.SubElement(root_el, "Group")
    ET.SubElement(grp_el, "UUID").text = base64.b64encode(uuid.uuid4().bytes).decode("ascii")
    ET.SubElement(grp_el, "Name").text = "Root"

    for item in entries or []:
        e_el = ET.SubElement(grp_el, "Entry")
        ET.SubElement(e_el, "UUID").text = base64.b64encode(uuid.uuid4().bytes).decode("ascii")
        fields = [
            ("Title", str(item.get("title", "Test Entry")), False),
            ("UserName", str(item.get("username", "")), False),
            ("Password", str(item.get("password", "")), False),
            ("URL", str(item.get("url", "")), False),
            ("Notes", str(item.get("notes", "")), False),
        ]
        if item.get("totp"):
            fields.append(("TOTP", str(item["totp"]), False))
        for k, v, prot in fields:
            s_el = ET.SubElement(e_el, "String")
            ET.SubElement(s_el, "Key").text = k
            v_el = ET.SubElement(s_el, "Value", {"Protected": "True"} if prot else {})
            v_el.text = v

    xml_bytes = b'<?xml version="1.0" encoding="utf-8" standalone="yes"?>' + ET.tostring(
        kf_el, encoding="utf-8"
    )

    inner_hdr = bytearray()
    inner_hdr.append(_INNER_HEADER_STREAM_ID)
    inner_hdr.extend(struct.pack("<I", 4))
    inner_hdr.extend(struct.pack("<I", 3))  # ChaCha20 inner random stream
    inner_hdr.append(_INNER_HEADER_STREAM_KEY)
    inner_hdr.extend(struct.pack("<I", len(inner_stream_key)))
    inner_hdr.extend(inner_stream_key)
    inner_hdr.append(_INNER_HEADER_END)
    inner_hdr.extend(struct.pack("<I", 0))

    compressed = gzip.compress(bytes(inner_hdr) + xml_bytes)
    ciphertext = _encrypt_outer(_CIPHER_CHACHA20, master_key, enc_iv, compressed)
    block_stream = _build_hmac_block_stream(ciphertext, hmac_key64)

    dest.write_bytes(header_bytes + hdr_sha + hdr_hmac + block_stream)
    return dest
