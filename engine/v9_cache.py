"""Bounded opt-in on-disk ROI cache with per-frame roto content hashing and automatic LRU eviction."""
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
import numpy as np
from sync_v4 import file_fingerprint
from v9_core import unpack


class FrameCache:
    def __init__(self, root, master, patches, roto, opts, *params, roto_stack_u8=None, roto_roi_box=None):
        self.rules = opts.get("masks", [])
        self.roto_stack_u8 = roto_stack_u8
        self.roto_roi_box = tuple(roto_roi_box) if roto_roi_box is not None else None
        base = {k: v for k, v in opts.items() if k not in ("masks", "preview_frames", "cache_gb")}
        self.root = Path(root) / "v9_roi"
        self.root.mkdir(parents=True, exist_ok=True)
        # When roto_stack_u8 is provided, hash per-frame mask content in path() instead of temp filename/mtime!
        # That way editing frame 42 in GUI still gives 99%+ cache hit on all other frames.
        self.files = [master, *patches] + ([roto] if (roto and roto_stack_u8 is None) else [])
        self.key = file_fingerprint(
            *self.files,
            extra=json.dumps(["9.1.0", params, base, self.roto_roi_box], sort_keys=True),
        )
        self.max_bytes = int(min(256, max(0, opts.get("cache_gb", 6))) * 2**30)
        self.min_free_bytes = 4 * 2**30

    def _evict_if_needed(self, need_bytes: int) -> bool:
        if self.max_bytes < need_bytes:
            return False
        files = []
        total = 0
        for p in self.root.glob("*.roi"):
            try:
                st = p.stat()
                total += st.st_size
                files.append((st.st_mtime_ns, st.st_size, p))
            except OSError:
                continue
        free_now = shutil.disk_usage(self.root).free
        if total + need_bytes <= self.max_bytes and free_now - need_bytes >= self.min_free_bytes:
            return True
        # Automatic LRU eviction: drop oldest .roi entries until both budget and disk reserve are satisfied
        files.sort(key=lambda x: x[0])
        for _, sz, p in files:
            if total + need_bytes <= self.max_bytes and free_now - need_bytes >= self.min_free_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
                free_now += sz
            except OSError:
                continue
        return (total + need_bytes <= self.max_bytes) and (free_now - need_bytes >= self.min_free_bytes)

    def path(self, i, idx):
        active = [r for r in self.rules if r.get("start", 0) <= i <= r.get("end", 10**9)]
        h = hashlib.sha256(json.dumps(active, sort_keys=True).encode("utf-8"))
        if self.roto_stack_u8 is not None and len(self.roto_stack_u8) > 0:
            ri = min(int(i), len(self.roto_stack_u8) - 1)
            h.update(b"|roto|")
            h.update(np.ascontiguousarray(self.roto_stack_u8[ri]).tobytes())
        sig = h.hexdigest()[:16]
        return self.root / f"{self.key}_{sig}_{idx}_{i}.roi"

    def get(self, i, idx, planes):
        p = self.path(i, idx)
        if not p.exists():
            return False
        h, w = planes[0].shape
        if p.stat().st_size != w * h * 3 + 32:
            return False
        with p.open("rb") as f:
            digest = f.read(32)
            arr = np.fromfile(f, dtype=np.uint16)
        if digest != hashlib.sha256(arr).digest():
            return False
        try:
            os.utime(p, None)  # Refresh LRU timestamp on cache hit
        except OSError:
            pass
        for dst, src in zip(planes, unpack(arr, w, h)):
            dst[:] = src
        return True

    def put(self, i, idx, planes):
        p = self.path(i, idx)
        size = sum(a.nbytes for a in planes) + 32
        if not self._evict_if_needed(size):
            return
        temp = p.with_suffix("." + uuid.uuid4().hex + ".part")
        arr = np.concatenate([a.ravel() for a in planes])
        try:
            with temp.open("xb") as f:
                f.write(hashlib.sha256(arr).digest())
                f.write(arr)
            os.replace(temp, p)
        except OSError:
            temp.unlink(missing_ok=True)
