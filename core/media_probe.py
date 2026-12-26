"""Cross-platform PyAV media inspector & FFmpeg segment/audio utilities.

Replaces external `ffprobe` binary calls using PyAV (`av.open()`) and resolves
FFmpeg solely through `patch_hub.bootstrap.resolve_ffmpeg_bin()` (`FFMPEG_BIN`).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

import av
import cv2
import numpy as np

from patch_hub.bootstrap import resolve_ffmpeg_bin

# ITU / FFmpeg integer code -> FFmpeg color string mappings
_COLOR_RANGE_MAP: dict[int, str] = {
    0: "unspecified",
    1: "tv",
    2: "pc",
}

_COLOR_SPACE_MAP: dict[int, str] = {
    0: "rgb",
    1: "bt709",
    2: "unspecified",
    4: "fcc",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    8: "ycgco",
    9: "bt2020nc",
    10: "bt2020c",
}

_COLOR_PRIMARIES_MAP: dict[int, str] = {
    1: "bt709",
    2: "unspecified",
    4: "bt470m",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    8: "film",
    9: "bt2020",
    10: "smpte428",
    11: "smpte431",
    12: "smpte432",
}

_COLOR_TRC_MAP: dict[int, str] = {
    1: "bt709",
    2: "unspecified",
    4: "gamma22",
    5: "gamma28",
    6: "smpte170m",
    7: "smpte240m",
    8: "linear",
    13: "iec61966-2-1",
    14: "bt2020-10",
    15: "bt2020-12",
    16: "smpte2084",
    18: "arib-std-b67",
}


def _subproc_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def require_ffmpeg_bin() -> str:
    exe = resolve_ffmpeg_bin()
    if not exe:
        raise RuntimeError(
            "FFmpeg binary not found. Install imageio-ffmpeg or ffmpeg in PATH / Homebrew."
        )
    return exe


def write_image_unicode(path: str | Path, bgr: np.ndarray, png_compression: int = 3) -> Path:
    """Write BGR/BGRA image safely even when path contains non-ASCII characters."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower() or ".png"
    params: list[int] = []
    if ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)]
    elif ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {out}")
    out.write_bytes(buf.tobytes())
    return out


def read_image_unicode(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """Read image safely even when path contains non-ASCII characters."""
    p = Path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"Empty or unreadable image file: {p}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"Failed to decode image file: {p}")
    return img


def probe_media(path: str | Path) -> dict[str, Any]:
    """Inspect video/audio container using PyAV (`av.open()`), zero external ffprobe."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")

    with av.open(str(p)) as container:
        fmt_start = (
            float(container.start_time) / float(av.time_base)
            if container.start_time is not None
            else 0.0
        )
        fmt_dur = (
            float(container.duration) / float(av.time_base)
            if container.duration is not None
            else 0.0
        )
        fmt_tags = dict(container.metadata or {})

        vstreams = [
            s
            for s in container.streams.video
            if (s.codec_context.name or "").lower() not in {"mjpeg", "png", "bmp", "webp"}
            or len(container.streams.video) == 1
        ]
        if not vstreams:
            raise ValueError(f"No video stream found in {p}")

        vs = vstreams[0]
        cc = vs.codec_context
        rate: Fraction | None = vs.average_rate or vs.guessed_rate
        if rate is None or rate <= 0:
            rate = Fraction(24, 1)
        fps = float(rate)
        fps_str = f"{rate.numerator}/{rate.denominator}"

        frames = int(vs.frames or 0)
        if frames <= 0:
            # Containers like MKV or short synthetic files may omit stream.frames
            pkt_count = 0
            for pkt in container.demux(vs):
                if pkt.dts is not None or pkt.pts is not None or pkt.size > 0:
                    if not pkt.is_corrupt:
                        pkt_count += 1
            if pkt_count <= 0:
                with av.open(str(p)) as c2:
                    vs2 = c2.streams.video[0]
                    pkt_count = sum(1 for _ in c2.decode(vs2))
            frames = pkt_count

        if vs.duration is not None and vs.time_base is not None:
            v_dur = float(vs.duration * vs.time_base)
        elif frames > 0 and fps > 0:
            v_dur = frames / fps
        else:
            v_dur = fmt_dur
        duration_s = round(v_dur if v_dur > 0 else fmt_dur, 6)

        v_start = (
            float(vs.start_time * vs.time_base)
            if vs.start_time is not None and vs.time_base is not None
            else 0.0
        )

        c_range = int(getattr(cc, "color_range", 0) or 0)
        c_matrix = int(getattr(cc, "colorspace", 2) or 2)
        c_prim = int(getattr(cc, "color_primaries", 2) or 2)
        c_trc = int(getattr(cc, "color_trc", 2) or 2)

        vs_tags = dict(vs.metadata or {})
        timecode = vs_tags.get("timecode") or fmt_tags.get("timecode")

        audio_list: list[dict[str, Any]] = []
        for idx, aus in enumerate(container.streams.audio):
            acc = aus.codec_context
            a_start = (
                float(aus.start_time * aus.time_base)
                if aus.start_time is not None and aus.time_base is not None
                else 0.0
            )
            audio_list.append(
                {
                    "index": idx,
                    "stream_index": int(aus.index),
                    "codec": str(acc.name or ""),
                    "sample_rate": int(aus.sample_rate or getattr(acc, "sample_rate", 48000) or 48000),
                    "channels": int(aus.channels or getattr(acc, "channels", 2) or 2),
                    "start_time": round(a_start - fmt_start, 6),
                }
            )

        return {
            "path": str(p),
            "width": int(vs.width),
            "height": int(vs.height),
            "fps": round(fps, 6),
            "fps_str": fps_str,
            "frames": int(frames),
            "duration_s": duration_s,
            "codec": str(cc.name or ""),
            "pix_fmt": str(cc.pix_fmt or "yuv420p"),
            "color_range": c_range,
            "color_range_name": _COLOR_RANGE_MAP.get(c_range, "unknown"),
            "color_matrix": c_matrix,
            "color_matrix_name": _COLOR_SPACE_MAP.get(c_matrix, "unspecified"),
            "color_primaries": c_prim,
            "color_primaries_name": _COLOR_PRIMARIES_MAP.get(c_prim, "unspecified"),
            "color_trc": c_trc,
            "color_trc_name": _COLOR_TRC_MAP.get(c_trc, "unspecified"),
            "audio_streams": audio_list,
            "has_audio": len(audio_list) > 0,
            "video_start_time": round(v_start - fmt_start, 6),
            "format_start_time": round(fmt_start, 6),
            "timecode": timecode,
        }


def read_frame_bgr(video_path: str | Path, frame_idx: int = 0) -> np.ndarray:
    """Decode a specific zero-based frame index as BGR uint8 ndarray."""
    target = max(0, int(frame_idx))
    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        vs.thread_type = "AUTO"
        last: np.ndarray | None = None
        for idx, frame in enumerate(container.decode(vs)):
            arr = frame.to_ndarray(format="bgr24")
            last = arr
            if idx == target:
                return arr
        if last is not None:
            return last
    raise ValueError(f"Could not decode frame {frame_idx} from {video_path}")


def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    frame_indices: list[int] | None = None,
    prefix: str = "kf",
) -> list[str]:
    """Extract selected frames (default first/mid/last) as lossless PNGs."""
    meta = probe_media(video_path)
    total = max(1, int(meta["frames"]))
    if frame_indices is None:
        raw_ids = [0, total // 2, max(0, total - 1)]
    else:
        raw_ids = [max(0, min(total - 1, int(i))) for i in frame_indices]
    want = sorted(set(raw_ids))
    want_set = set(want)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    saved: dict[int, str] = {}
    max_target = max(want)

    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        vs.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(vs)):
            if idx in want_set:
                bgr = frame.to_ndarray(format="bgr24")
                out_file = dest / f"{prefix}_f{idx:05d}.png"
                write_image_unicode(out_file, bgr)
                saved[idx] = str(out_file)
            if idx >= max_target:
                break

    return [saved[i] for i in want if i in saved]


def _select_video_encoder(codec: str, crf: int = 16) -> list[str]:
    c = (codec or "h264").strip().lower()
    if c in {"ffv1", "lossless"}:
        return ["-c:v", "ffv1", "-level", "3"]
    if c in {"h265", "hevc", "libx265", "main10", "main10-hq"}:
        return [
            "-c:v",
            "libx265",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "log-level=error",
        ]
    if c == "prores":
        if sys.platform == "darwin":
            return ["-c:v", "prores_videotoolbox", "-profile:v", "3"]
        return ["-c:v", "prores_ks", "-profile:v", "3"]
    # Default H.264 (universally accepted by web/Flow/Seedance/H3)
    return [
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
    ]


def _exact_video_duration(width: int, height: int, fps_str: str, frames: int | None) -> float | None:
    if not frames or frames <= 0:
        return None
    try:
        fps = float(Fraction(str(fps_str)))
    except Exception:
        fps = 24.0
    return frames / max(fps, 1e-6)


def encode_video_frames(
    frames_iter: Iterable[np.ndarray],
    out_path: str | Path,
    width: int,
    height: int,
    fps_str: str = "24/1",
    *,
    codec: str = "h264",
    crf: int = 16,
    pix_fmt: str = "yuv420p",
    in_pix_fmt: str = "bgr24",
    audio_source: str | Path | None = None,
    audio_start_sec: float = 0.0,
    audio_duration_sec: float | None = None,
    color_matrix: str | None = None,
) -> Path:
    """Encode raw BGR24 (or RGB48LE) frames to video via FFMPEG_BIN, safely muxing audio."""
    ffmpeg = require_ffmpeg_bin()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".tmp_{out.name}")

    has_audio = False
    if audio_source is not None and Path(audio_source).is_file():
        try:
            has_audio = bool(probe_media(audio_source).get("has_audio"))
        except Exception:
            has_audio = False

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        in_pix_fmt,
        "-s",
        f"{int(width)}x{int(height)}",
        "-r",
        str(fps_str),
        "-i",
        "-",
    ]

    if has_audio and audio_source is not None:
        if audio_start_sec > 0.0:
            cmd += ["-ss", f"{audio_start_sec:.6f}"]
        if audio_duration_sec is not None and audio_duration_sec > 0.0:
            cmd += ["-t", f"{audio_duration_sec:.6f}"]
        cmd += ["-i", str(audio_source)]

    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0?"]
        if (codec or "").lower() in {"ffv1", "lossless"} and audio_start_sec <= 0.0 and audio_duration_sec is None:
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-c:a", "aac", "-b:a", "320k"]

    vf_parts: list[str] = []
    if (int(width) % 2 != 0 or int(height) % 2 != 0) and (
        "420" in (pix_fmt or "")
        or (codec or "").strip().lower()
        in {"h264", "libx264", "h265", "hevc", "libx265", "main10", "main10-hq"}
    ):
        vf_parts.append("pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black")
    if color_matrix and color_matrix not in {"unspecified", "rgb"}:
        vf_parts.append(
            f"scale=in_range=pc:out_range=tv:out_color_matrix={color_matrix}:flags=accurate_rnd+full_chroma_int"
        )
    vf_parts.append(f"format={pix_fmt}")
    cmd += ["-vf", ",".join(vf_parts)]
    cmd += _select_video_encoder(codec, crf=crf)
    if has_audio and audio_duration_sec is not None and audio_duration_sec > 0.0:
        cmd += ["-af", f"apad=whole_dur={audio_duration_sec:.6f},atrim=0:{audio_duration_sec:.6f}"]
    cmd += [str(tmp_out)]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_subproc_flags(),
    )
    assert proc.stdin is not None
    written = 0
    try:
        for frame in frames_iter:
            arr = np.ascontiguousarray(frame)
            proc.stdin.write(arr.tobytes())
            written += 1
        proc.stdin.close()
    except BrokenPipeError:
        pass
    _, err = proc.communicate()
    if proc.returncode != 0 or written == 0:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        msg = err.decode("utf-8", "replace") if isinstance(err, bytes) else str(err)
        raise RuntimeError(
            f"FFmpeg encode failed (rc={proc.returncode}, frames={written}): {msg}"
        )

    tmp_out.replace(out)
    return out


def mux_audio(
    video_path: str | Path,
    audio_source: str | Path,
    out_path: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    copy_audio: bool = True,
) -> Path:
    """Mux audio from `audio_source` onto `video_path` safely using `FFMPEG_BIN`."""
    ffmpeg = require_ffmpeg_bin()
    v_p = Path(video_path)
    a_p = Path(audio_source)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    info_a = probe_media(a_p)
    if not info_a.get("has_audio"):
        if v_p.resolve() != out.resolve():
            out.write_bytes(v_p.read_bytes())
        return out

    tmp_out = out.with_name(f".mux_{out.name}")
    info_v = probe_media(v_p)
    exact_dur = float(info_v.get("frames") or 0) / max(float(info_v.get("fps") or 24.0), 1e-6)
    cmd: list[str] = [ffmpeg, "-y", "-v", "error", "-i", str(v_p)]
    if start_sec > 0.0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    if duration_sec is not None and duration_sec > 0.0:
        cmd += ["-t", f"{duration_sec:.6f}"]
    cmd += ["-i", str(a_p), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"]
    if copy_audio and start_sec <= 0.0 and duration_sec is None:
        cmd += ["-c:a", "copy"]
    else:
        if exact_dur > 0.0:
            cmd += ["-af", f"apad=whole_dur={exact_dur:.6f},atrim=0:{exact_dur:.6f}"]
        cmd += ["-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
    cmd += [str(tmp_out)]

    res = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=_subproc_flags(),
    )
    if res.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg audio mux failed: {res.stderr.decode('utf-8', 'replace')}"
        )
    tmp_out.replace(out)
    return out
