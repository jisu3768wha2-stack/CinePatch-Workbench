"""Shared pytest fixtures for PatchHub black-box acceptance & regression tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Callable

# Ensure repository root is importable under embeddable Python (`python313._pth`).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import numpy as np
import pytest

from patch_hub import bootstrap as _bootstrap_mod

# Call bootstrap idempotently (supports `ensure_bootstrap` alias if present).
_ensure_fn = getattr(_bootstrap_mod, "ensure_bootstrap", _bootstrap_mod.bootstrap)
_ensure_fn()

from patch_hub.config import Settings, load_settings  # noqa: E402
from patch_hub.state import JobStore  # noqa: E402


def create_synthetic_mp4(
    out_path: str | Path,
    *,
    width: int = 128,
    height: int = 128,
    frames: int = 12,
    fps: int = 24,
    with_audio: bool = True,
    bg_bgr: tuple[int, int, int] = (45, 70, 110),
    rect_bgr: tuple[int, int, int] | None = (210, 180, 150),
    rect_xywh: tuple[int, int, int, int] | None = None,
) -> Path:
    """Generate a tiny synthetic H.264 (+ AAC audio) MP4 via PyAV."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with av.open(str(dest), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"preset": "ultrafast", "crf": "18"}

        astream = None
        if with_audio:
            astream = container.add_stream("aac", rate=44100)
            astream.layout = "stereo"

        for idx in range(frames):
            img = np.empty((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = bg_bgr[0]
            img[:, :, 1] = bg_bgr[1]
            img[:, :, 2] = bg_bgr[2]

            # Add subtle per-frame gradient so frames are distinct
            img[:8, :, 0] = (bg_bgr[0] + idx * 7) % 256

            if rect_bgr is not None:
                if rect_xywh is not None:
                    rx, ry, rw, rh = rect_xywh
                else:
                    rw = max(16, width // 3)
                    rh = max(16, height // 3)
                    rx = (width - rw) // 2
                    ry = (height - rh) // 2
                img[ry : ry + rh, rx : rx + rw] = rect_bgr

            vframe = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in vstream.encode(vframe):
                container.mux(pkt)

        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None:
            sample_rate = 44100
            total_samples = max(1024, int(math.ceil((frames / float(fps)) * sample_rate)))
            chunk = 1024
            pts = 0
            while pts < total_samples:
                n = min(chunk, total_samples - pts)
                t = (np.arange(n, dtype=np.float32) + pts) / float(sample_rate)
                tone = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                stereo = np.stack([tone, tone], axis=0)
                aframe = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
                aframe.sample_rate = sample_rate
                aframe.pts = pts
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
                pts += n
            for pkt in astream.encode():
                container.mux(pkt)

    return dest


def create_temp_kdbx(
    out_path: str | Path,
    password: str,
    entries: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a temporary KeePass KDBX 4.0 database in tmp_path using dummy test creds."""
    from patch_hub.integrations.kdbx_pure import create_kdbx_v4

    return create_kdbx_v4(out_path, password, entries=entries)


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings rooted inside pytest `tmp_path`."""
    base = load_settings()
    projects_dir = tmp_path / "projects"
    cache_dir = tmp_path / "cache"
    models_dir = tmp_path / "models"
    projects_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    return base.model_copy(
        update={
            "projects_root": str(projects_dir),
            "cache_dir": str(cache_dir),
            "models_dir": str(models_dir),
        }
    )


@pytest.fixture
def job_store(isolated_settings: Settings) -> JobStore:
    return JobStore(settings=isolated_settings)


@pytest.fixture
def make_test_mp4(tmp_path: Path) -> Callable[..., Path]:
    counter = {"n": 0}

    def _factory(
        filename: str | None = None,
        *,
        width: int = 128,
        height: int = 128,
        frames: int = 12,
        fps: int = 24,
        with_audio: bool = True,
        bg_bgr: tuple[int, int, int] = (45, 70, 110),
        rect_bgr: tuple[int, int, int] | None = (210, 180, 150),
        rect_xywh: tuple[int, int, int, int] | None = None,
    ) -> Path:
        counter["n"] += 1
        name = filename or f"synthetic_{counter['n']:02d}.mp4"
        return create_synthetic_mp4(
            tmp_path / "media" / name,
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            with_audio=with_audio,
            bg_bgr=bg_bgr,
            rect_bgr=rect_bgr,
            rect_xywh=rect_xywh,
        )

    return _factory
