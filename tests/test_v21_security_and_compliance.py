"""Comprehensive PatchHub v2.1.0 security remediation, color-lock, prompt sanitizer & license compliance tests."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import zipfile

import av
from fastapi.testclient import TestClient
import numpy as np
import pytest

from patch_hub import __version__
from patch_hub.config import Settings
from patch_hub.core.mv_prompt_spec import ensure_clarity_and_audio_prompt, sanitize_flow_prompt
from patch_hub.integrations import kdbx_pure
from patch_hub.security import validate_safe_kdbx_path, validate_safe_media_path
from patch_hub.server import create_app
from io_v4 import V4Encoder, extract_planes_10bit, pack_planes_to_p010le
from scripts import audit_compliance, upgrade_app

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent


def test_kdbx_argon2_aes_gzip_header_and_xml_bomb_defenses() -> None:
    comp_key = b"\x11" * 32
    salt = b"\x22" * 32

    # 1. Argon2 KDF DoS caps: memory > 1 GiB, iterations > 64, parallelism > 16
    for bad_params in (
        {"$UUID": kdbx_pure._KDF_ARGON2ID, "S": salt, "P": 2, "M": 1024 * 1024 * 1024 + 1024, "I": 2},
        {"$UUID": kdbx_pure._KDF_ARGON2ID, "S": salt, "P": 2, "M": 64 * 1024 * 1024, "I": 65},
        {"$UUID": kdbx_pure._KDF_ARGON2D, "S": salt, "P": 17, "M": 64 * 1024 * 1024, "I": 2},
        {"$UUID": kdbx_pure._KDF_AES, "S": salt, "R": 10_000_001},
        {"$UUID": kdbx_pure._KDF_AES, "S": salt, "R": 0},
    ):
        with pytest.raises(ValueError, match="bounds"):
            kdbx_pure._derive_transformed_key(comp_key, bad_params)

    # KDBX v3 outer header excessive t_rounds rejected before running AES-KDF loop
    v3_hdr = bytearray(struct.pack("<IIHH", kdbx_pure._SIG1, kdbx_pure._SIG2, 1, 3))
    v3_hdr.append(kdbx_pure._V4_HEADER_TRANSFORM_SEED)
    v3_hdr.extend(struct.pack("<H", 32))
    v3_hdr.extend(salt)
    v3_hdr.append(kdbx_pure._V4_HEADER_TRANSFORM_ROUNDS)
    v3_hdr.extend(struct.pack("<H", 8))
    v3_hdr.extend(struct.pack("<Q", 50_000_000))
    v3_hdr.append(kdbx_pure._V4_HEADER_END)
    v3_hdr.extend(struct.pack("<H", 4))
    v3_hdr.extend(b"\r\n\r\n")

    fake_v3_file = Path(os.environ.get("TEMP", ".")) / "_tmp_kdbx_v3_dos_check.kdbx"
    try:
        fake_v3_file.write_bytes(bytes(v3_hdr))
        with pytest.raises(ValueError, match="AES-KDF rounds out of safe bounds"):
            kdbx_pure.read_kdbx_entries(fake_v3_file, "pw")
    finally:
        fake_v3_file.unlink(missing_ok=True)

    # 2. VariantDictionary & inner header bounds checks
    trunc_key = struct.pack("<HBI", 0x0100, kdbx_pure._VAR_STRING, 500) + b"abc"
    with pytest.raises(ValueError, match="Truncated VariantDictionary key"):
        kdbx_pure._read_variant_dict(trunc_key)

    trunc_val = struct.pack("<HBI", 0x0100, kdbx_pure._VAR_BYTES, 1) + b"K" + struct.pack("<I", 999) + b"xy"
    with pytest.raises(ValueError, match="Truncated VariantDictionary value"):
        kdbx_pure._read_variant_dict(trunc_val)

    trunc_inner = bytes([kdbx_pure._INNER_HEADER_STREAM_KEY]) + struct.pack("<I", 256) + b"short"
    with pytest.raises(ValueError, match="Truncated KDBX v4 inner header payload"):
        kdbx_pure._strip_inner_header_v4(trunc_inner)

    # 3. Streaming GZip bomb defense
    valid_raw = b"<KeePassFile><Root><Group><Name>Root</Name></Group></Root></KeePassFile>" * 64
    assert kdbx_pure._safe_gzip_decompress(gzip.compress(valid_raw), max_bytes=1024 * 1024) == valid_raw

    bomb_compressed = gzip.compress(b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="exceeds 64 MiB safety limit"):
        kdbx_pure._safe_gzip_decompress(bomb_compressed, max_bytes=256 * 1024)

    # 4. XML Billion Laughs / XXE entity bomb defense
    xxe_xml = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        b"<KeePassFile><Root><Group><Name>&lol2;</Name></Group></Root></KeePassFile>"
    )
    with pytest.raises(ValueError, match="Forbidden XML DTD or ENTITY"):
        kdbx_pure._extract_entries_from_xml(xxe_xml)

    padded_xxe = (b" " * 70000) + xxe_xml[21:]
    with pytest.raises(ValueError, match="Forbidden XML DTD or ENTITY"):
        kdbx_pure._extract_entries_from_xml(padded_xxe)


def test_ntfs_ads_and_windows_reserved_device_names_rejected() -> None:
    ads_paths = (
        r"C:\dir\video.mp4:secret",
        r"C:\dir\video.mp4:$DATA",
        "video.mp4:$DATA",
        "F:/shots/clip.mp4:hidden.mp4",
    )
    for bad in ads_paths:
        with pytest.raises(PermissionError, match="Alternate Data Streams"):
            validate_safe_media_path(bad)

    with pytest.raises(PermissionError, match="Alternate Data Streams"):
        validate_safe_kdbx_path(r"C:\vaults\accounts.kdbx:stream.kdbx")

    reserved_media = (
        "CON.mp4",
        "prn.mov",
        "Aux.wav",
        r"C:\Users\Admin\NUL.mp4",
        r"C:\COM1\shot.mp4",
        r"D:\media\LPT9.tar.mp4",
    )
    for dev_p in reserved_media:
        with pytest.raises(PermissionError, match="reserved device name"):
            validate_safe_media_path(dev_p)

    with pytest.raises(PermissionError, match="reserved device name"):
        validate_safe_kdbx_path(r"C:\vaults\CON.kdbx")

    # Normal filenames sharing prefixes with device names remain allowed
    assert validate_safe_media_path(r"C:\media\concert_01.mp4").name == "concert_01.mp4"
    assert validate_safe_media_path(r"C:\media\aux_vocal.wav").name == "aux_vocal.wav"
    assert validate_safe_kdbx_path(r"C:\vaults\company_accounts.kdbx").name == "company_accounts.kdbx"


def test_real_host_csrf_token_no_store_cache_symlink_block_and_compliance_api(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PATCHHUB_REQUIRE_TOKEN", raising=False)
    monkeypatch.delenv("PATCHHUB_DISABLE_AUTH", raising=False)

    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    # 1. Version & Cache-Control: no-store on / and /api/*
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "no-store" in (r_idx.headers.get("Cache-Control") or "")
    tok_match = re.search(r'<meta name="patchhub-token" content="([^"]+)"', r_idx.text)
    assert tok_match is not None
    tok = tok_match.group(1)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["version"] == "1.0.0"
    assert r_health.json()["version"] == __version__
    assert "no-store" in (r_health.headers.get("Cache-Control") or "")

    # 2. Real localhost Host header requires X-PatchHub-Token by default even WITHOUT Origin or Referer
    master = make_test_mp4("csrf_real_host.mp4", width=128, height=128, frames=6)
    real_host_hdr = {"Host": f"127.0.0.1:{isolated_settings.web_port}"}

    r_no_tok = client.post("/api/probe-frame", json={"path": str(master)}, headers=real_host_hdr)
    assert r_no_tok.status_code == 403
    assert "X-PatchHub-Token" in r_no_tok.json()["detail"]

    r_bad_tok = client.post(
        "/api/probe-frame",
        json={"path": str(master)},
        headers={**real_host_hdr, "X-PatchHub-Token": "wrong-token"},
    )
    assert r_bad_tok.status_code == 403

    r_with_tok = client.post(
        "/api/probe-frame",
        json={"path": str(master)},
        headers={**real_host_hdr, "X-PatchHub-Token": tok},
    )
    assert r_with_tok.status_code == 200
    assert "no-store" in (r_with_tok.headers.get("Cache-Control") or "")

    # Origin: null is ALWAYS blocked even on testserver
    r_null = client.post("/api/probe-frame", json={"path": str(master)}, headers={"Origin": "null"})
    assert r_null.status_code == 403

    # 3. Symlink block in api_get_job_media
    r_job = client.post(
        "/api/jobs",
        json={
            "master_path": str(master),
            "patch_mode": "green_box",
            "roi": {"x": 16, "y": 16, "w": 48, "h": 48},
        },
    )
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]
    client.post(f"/api/jobs/{job_id}/prepare")
    dirs = app.state.pipeline.store.job_dirs(job_id)
    sym_file = dirs["keyframes"] / "symlink_escape.png"

    created_real_symlink = False
    try:
        os.symlink(dirs["root"] / "job.json", sym_file)
        created_real_symlink = True
    except OSError:
        sym_file.write_bytes(b"placeholder")

    if created_real_symlink:
        r_sym = client.get(f"/api/jobs/{job_id}/media/keyframes/symlink_escape.png")
        assert r_sym.status_code == 403
    else:
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self.name == "symlink_escape.png":
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        r_sym = client.get(f"/api/jobs/{job_id}/media/keyframes/symlink_escape.png")
        assert r_sym.status_code == 403

    # 4. Live GET /api/compliance endpoint
    r_comp = client.get("/api/compliance")
    assert r_comp.status_code == 200
    comp_data = r_comp.json()
    assert comp_data["ok"] is True
    assert comp_data["first_party_license"] == "MIT"
    assert "no-store" in (r_comp.headers.get("Cache-Control") or "")


def test_upgrader_restores_unix_0755_and_verifies_release_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "installed_app"
    target.mkdir()

    chmod_calls: list[tuple[str, int]] = []
    real_chmod = os.chmod

    def _spy_chmod(p, mode, *args, **kwargs):
        chmod_calls.append((Path(p).as_posix(), int(mode)))
        try:
            real_chmod(p, mode, *args, **kwargs)
        except OSError:
            pass

    monkeypatch.setattr(os, "chmod", _spy_chmod)

    core_py = b'__version__ = "2.1.0"\n'
    core_sha = hashlib.sha256(core_py).hexdigest()
    manifest = {
        "version": "2.1.0",
        "files": {
            "patch_hub/__init__.py": core_sha,
        },
    }

    good_zip = tmp_path / "upgrade_v210.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("PatchHub/patch_hub/__init__.py", core_py)
        zf.writestr("PatchHub/启动工作台_macOS.command", "#!/bin/bash\necho ok\n")
        zf.writestr("PatchHub/scripts/patchhub.sh", "#!/bin/sh\necho ok\n")
        zf.writestr("PatchHub/PatchHub.app/Contents/MacOS/PatchHubLauncher", "#!/bin/bash\nexec python3\n")
        zi_bin = zipfile.ZipInfo("PatchHub/tools/custom_helper")
        zi_bin.external_attr = (0o100755) << 16
        zf.writestr(zi_bin, b"#!/bin/sh\n")
        zf.writestr("PatchHub/RELEASE_MANIFEST.json", json.dumps(manifest))

    res = upgrade_app.upgrade_from_zip(good_zip, target)
    assert res["ok"] is True
    assert res["manifest_present"] is True
    assert res["manifest_verified_count"] == 1
    assert res["executable_restored_count"] == 4

    flagged_rels = {
        Path(p).relative_to(target.resolve()).as_posix()
        for p, mode in chmod_calls
        if mode == 0o755
    }
    assert flagged_rels == {
        "启动工作台_macOS.command",
        "scripts/patchhub.sh",
        "PatchHub.app/Contents/MacOS/PatchHubLauncher",
        "tools/custom_helper",
    }

    # Tampered payload fails RELEASE_MANIFEST.json SHA-256 verification and cleans up corrupted file
    bad_target = tmp_path / "tampered_app"
    bad_target.mkdir()
    bad_zip = tmp_path / "tampered_v210.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("PatchHub/patch_hub/__init__.py", b'__version__ = "TAMPERED"\n')
        zf.writestr("PatchHub/RELEASE_MANIFEST.json", json.dumps(manifest))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        upgrade_app.upgrade_from_zip(bad_zip, bad_target)
    assert not (bad_target / "patch_hub" / "__init__.py").exists()


def test_sanitize_flow_prompt_and_pack_planes_to_p010le_zero_drift(tmp_path: Path) -> None:
    # 1. Flow retraction trigger-word sanitization + clarity & audio enforcement
    raw_prompt = "请把纯黑框和绿色方框里的多余手去掉，注意双唇爆破音口型自然"
    cleaned, warnings = sanitize_flow_prompt(raw_prompt)
    assert len(warnings) >= 2
    for forbidden_term in ("纯黑框", "黑框", "绿色方框", "绿框", "爆破音", "爆破"):
        assert forbidden_term not in cleaned
    assert "画面局部遮挡区域" in cleaned
    assert "双唇轻合蓄力后自然张开" in cleaned
    assert "清晰" in cleaned and "原音频" in cleaned
    assert ensure_clarity_and_audio_prompt(raw_prompt) == cleaned

    # 2. pack_planes_to_p010le exact bit-packing + V4Encoder zero-drift (< 1.5/255) roundtrip
    y10 = np.full((144, 256), 540, dtype=np.uint16)
    u10 = np.full((72, 128), 488, dtype=np.uint16)
    v10 = np.full((72, 128), 642, dtype=np.uint16)
    y_p010, uv_p010 = pack_planes_to_p010le([y10, u10, v10])
    assert y_p010.shape == (144, 256) and y_p010.dtype == np.uint16
    assert uv_p010.shape == (72, 256) and uv_p010.dtype == np.uint16
    assert int(y_p010[0, 0]) == (540 << 6)
    assert int(uv_p010[0, 0]) == (488 << 6)
    assert int(uv_p010[0, 1]) == (642 << 6)

    # Full V4Encoder Main10 MP4 roundtrip on rose-pink BGR (158, 128, 226)
    rose_bgr = np.empty((144, 256, 3), dtype=np.uint8)
    rose_bgr[:, :, 0] = 158
    rose_bgr[:, :, 1] = 128
    rose_bgr[:, :, 2] = 226

    src_mp4 = tmp_path / "rose_src.mp4"
    with av.open(str(src_mp4), mode="w") as container:
        vs = container.add_stream("libx264", rate=24)
        vs.width = 256
        vs.height = 144
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": "10"}
        ast = container.add_stream("aac", rate=48000)
        ast.layout = "stereo"
        for _ in range(6):
            vf = av.VideoFrame.from_ndarray(rose_bgr, format="bgr24").reformat(
                format="yuv420p", dst_colorspace=1, dst_color_range=1
            )
            for pkt in vs.encode(vf):
                container.mux(pkt)
        for pkt in vs.encode():
            container.mux(pkt)
        af = av.AudioFrame.from_ndarray(np.zeros((2, 2048), dtype=np.float32), format="fltp", layout="stereo")
        af.sample_rate = 48000
        af.pts = 0
        for pkt in ast.encode(af):
            container.mux(pkt)
        for pkt in ast.encode():
            container.mux(pkt)

    ref_frame = av.VideoFrame.from_ndarray(rose_bgr, format="bgr24").reformat(
        format="yuv420p10le", dst_colorspace=1, dst_color_range=1
    )
    planes_10 = extract_planes_10bit(ref_frame, promote_8_to_10=True)
    ref_roundtrip_bgr = ref_frame.reformat(format="bgr24", src_colorspace=1, src_color_range=1).to_ndarray()

    out_mp4 = tmp_path / "rose_v4_p010le.mp4"
    enc = V4Encoder(out_mp4, src_mp4, 256, 144, 24, codec="main10-hq", has_audio=True)
    for _ in range(6):
        enc.write(planes_10)
    count, _ = enc.finish()
    assert count == 6 and out_mp4.is_file()

    with av.open(str(out_mp4)) as dec:
        assert dec.streams.audio and dec.streams.audio[0].codec_context.name == "aac"
        assert dec.streams.audio[0].rate == 48000
        decoded_frame = next(dec.decode(dec.streams.video[0]))
        got_bgr = decoded_frame.reformat(format="bgr24", src_colorspace=1, src_color_range=1).to_ndarray()

    mean_diff = np.abs(got_bgr.astype(np.float32) - ref_roundtrip_bgr.astype(np.float32)).mean(axis=(0, 1))
    assert float(mean_diff.max()) < 1.5, f"Unexpected chroma drift across p010le encode: {mean_diff}"


def test_compliance_auditor_passes_repo_and_detects_violations(tmp_path: Path) -> None:
    report = audit_compliance.run_compliance_audit(PATCHHUB_ROOT, write_sbom=True)
    assert report["ok"] is True, f"Compliance issues: {report['issues']}"
    assert report["version"] == "1.0.0"
    assert report["first_party_license"] == "MIT"
    assert report["package_count"] >= 50
    assert report["xpi_verified"]["ok"] is True
    assert report["xpi_verified"]["wasm_count"] == 0
    assert report["xpi_verified"]["banned_domain_hits"] == []
    assert report["xpi_verified"]["external_references"] == []
    assert report["web_system_fonts_only"] is True
    sbom_file = PATCHHUB_ROOT / "SBOM_LICENSES.json"
    assert sbom_file.is_file()
    sbom = json.loads(sbom_file.read_text(encoding="utf-8"))
    pkg_names = {p["name"].lower() for p in sbom["python_packages"]}
    assert "pykeepass" not in pkg_names
    assert "pyside6" not in pkg_names
    assert "shiboken6" not in pkg_names
    assert any(m["model_id"] == "depth-anything/Depth-Anything-V2-Small-hf" for m in sbom["on_demand_ai_models"])
    assert len(sbom["gpu_runtimes"]) >= 1
    assert len(sbom["cloud_ai_services"]) >= 8
    assert sbom["extension_external_references"] == []
    assert not (PATCHHUB_ROOT / "browser" / "skills" / "h3-multi-skill.md").exists()
    assert not (PATCHHUB_ROOT / "browser" / "skills" / "h3-mv-skill.md").exists()
    with zipfile.ZipFile(PATCHHUB_ROOT / "browser" / "ext" / "flow-ext.xpi", "r") as zf:
        xpi_names = set(zf.namelist())
        assert "src/colab-workflow.js" not in xpi_names
        assert "src/colab-workflow-l4.js" not in xpi_names
        assert "colabH3: false" in zf.read("src/features.js").decode("utf-8")
    assert (PATCHHUB_ROOT / "licenses" / "GPL-3.0.txt").stat().st_size >= 30000
    assert (PATCHHUB_ROOT / "licenses" / "MPL-2.0.txt").stat().st_size >= 15000
    assert "*.xml -text" in (PATCHHUB_ROOT / ".gitattributes").read_text(encoding="utf-8")

    # Negative audit test on a synthetic violated workspace
    bad_root = tmp_path / "bad_repo"
    (bad_root / "models").mkdir(parents=True)
    (bad_root / "models" / "depth-anything-v2-large-cc-by-nc.safetensors").write_bytes(b"nc")
    (bad_root / "leaked_vault.kdbx").write_bytes(b"kdbx")
    fake_api_key = "sk-" + ("A" * 26)
    (bad_root / "leak.py").write_text(f'API_KEY = "{fake_api_key}"\n', encoding="utf-8")

    bad_report = audit_compliance.run_compliance_audit(bad_root, write_sbom=False)
    assert bad_report["ok"] is False
    assert "leaked_vault.kdbx" in bad_report["forbidden_files"]
    assert any(h["file"] == "leak.py" for h in bad_report["secret_hits"])
    assert any("CC-BY-NC" in issue for issue in bad_report["issues"])


def test_higgsfield_console_and_remote_mcp_security_controls() -> None:
    from patch_hub.integrations.huohu_client import build_huohu_payload
    from patch_hub.models import validate_huohu_payload

    # 1. Extension XPI contains Higgsfield console modules + Remote MCP disable/rotate/clear controls
    xpi = PATCHHUB_ROOT / "browser" / "ext" / "flow-ext.xpi"
    with zipfile.ZipFile(xpi, "r") as zf:
        names = set(zf.namelist())
        for req_file in (
            "icons/platforms/higgsfield.png",
            "src/platforms/higgsfield/meta.js",
            "src/platforms/higgsfield/accounts.js",
            "src/platforms/higgsfield/create.js",
            "src/higgsfield-web.js",
            "src/higgsfield-tasks.js",
            "src/ai-modules/higgsfield-submit.js",
        ):
            assert req_file in names, f"Missing Higgsfield module in flow-ext.xpi: {req_file}"
        features = zf.read("src/features.js").decode("utf-8")
        assert "higgsfield: true" in features
        settings_js = zf.read("src/tasks-settings.js").decode("utf-8")
        assert "启用云端 AI / 远程 MCP 连接" in settings_js
        assert "作废并重置密钥" in settings_js
        assert "清除本机连接" in settings_js
        cf_js = zf.read("src/cf-deployer.js").decode("utf-8")
        assert "forceRotateKey" in cf_js
        mb_js = zf.read("src/mcp-bridge.js").decode("utf-8")
        assert "clearConfig" in mb_js
        assert "rotateCloudflareKeys" in mb_js

    # 2. Local MCP server enables Higgsfield
    mcp_src = (PATCHHUB_ROOT / "browser" / "tools" / "bam-mcp-server.cjs").read_text(encoding="utf-8")
    assert "const HIGGSFIELD_ENABLED = true;" in mcp_src

    # 3. PatchHub Python payload builder & Pydantic schema validate Higgsfield models cleanly
    for model_id in ("cinema_studio", "seedance_20", "kling_26", "wan_25", "veo_31"):
        payload = build_huohu_payload(
            platform="higgsfield",
            prompt="电影质感人物特写，镜头缓缓推进，让画面变清晰",
            keyframes=["ref1.png"],
            model=model_id,
            aspect="16:9",
            resolution="720p",
            duration=5,
            copies=1,
        )
        validated = validate_huohu_payload(payload)
        assert validated.platform == "higgsfield"
        assert validated.model == model_id
        assert validated.copies == 1

