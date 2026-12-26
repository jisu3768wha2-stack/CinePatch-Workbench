"""PatchHub unified video patching and compositing package."""

from __future__ import annotations

from patch_hub import bootstrap as _bootstrap_mod
from patch_hub.bootstrap import (
    FFMPEG_BIN,
    detect_os,
    detect_torch_device,
    find_ffmpeg_binary,
    find_node_binary,
    find_python_executable,
)

_bootstrap_mod.bootstrap()

__all__ = [
    "FFMPEG_BIN",
    "detect_os",
    "detect_torch_device",
    "find_ffmpeg_binary",
    "find_node_binary",
    "find_python_executable",
    "__version__",
]
__version__ = "1.0.0"
