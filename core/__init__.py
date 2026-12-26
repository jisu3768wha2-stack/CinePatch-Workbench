"""Cross-platform media inspection, FlowPatch V9.1 bridge, and shimmed xiufu core."""

from __future__ import annotations

from patch_hub.bootstrap import bootstrap

bootstrap()

from core.media_probe import (
    encode_video_frames,
    extract_keyframes,
    mux_audio,
    probe_media,
    read_frame_bgr,
    write_image_unicode,
)

__all__ = [
    "encode_video_frames",
    "extract_keyframes",
    "mux_audio",
    "probe_media",
    "read_frame_bgr",
    "write_image_unicode",
]
