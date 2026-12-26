"""Cross-platform shim layer for `core.xiufu_modules`.

Provides:
  1. `ffmpeg_bin()` resolved via `patch_hub.bootstrap.resolve_ffmpeg_bin()`
  2. `ffprobe_run()` backed by `core.media_probe.probe_media()` + PyAV (zero external ffprobe)
  3. `subprocess` proxy rewriting bare `ffmpeg` / `ffprobe` commands & adding
     `CREATE_NO_WINDOW` on Windows
  4. Minimal stubs for `ProjectError`, `safe_name`, `ensure_path`, `gpuenv`, `sam`
  5. Built-in cross-platform face/eyes detector fallback (MediaPipe / OpenCV Haar / skin)
     speaking the exact stdin-BGRA / stdout-JSON protocol used by `face.py` & `upscale.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess as _std_subprocess
import sys
from typing import Any

import av
import cv2
import numpy as np

# Ensure PatchHub root is on sys.path when `_shim.py` is invoked as a subprocess
# (FlowPatch's embeddable Python ignores PYTHONPATH).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from patch_hub.bootstrap import PATCHHUB_ROOT, bootstrap, resolve_ffmpeg_bin
from core.media_probe import probe_media

bootstrap()


class ProjectError(Exception):
    """Compatibility exception matching xiufu.project.ProjectError."""


def safe_name(name: str, label: str = "名称") -> str:
    if not name or not str(name).strip():
        raise ProjectError(f"{label}不能为空")
    s = str(name).strip()
    if any(c in s for c in ("/", "\\", "\0")) or ".." in s:
        raise ProjectError(f"{label}不合法：{name!r}")
    return s


def ensure_path() -> None:
    """Append Homebrew paths on macOS/Linux so ffmpeg/swiftc are discoverable."""
    if sys.platform == "win32":
        return
    parts = os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin").split(os.pathsep)
    extra = ["/opt/homebrew/bin", "/usr/local/bin"]
    merged = parts + [d for d in extra if d not in parts]
    os.environ["PATH"] = os.pathsep.join(merged)


def ffmpeg_bin() -> str:
    exe = resolve_ffmpeg_bin() or shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(
            "FFmpeg binary not found (checked FFMPEG_BIN, imageio_ffmpeg, PATH, Homebrew)."
        )
    return exe


def _is_bare_tool(arg: Any, tool: str) -> bool:
    if not isinstance(arg, (str, Path)):
        return False
    name = Path(str(arg)).name.lower()
    return name in {tool, f"{tool}.exe"}


def rewrite_ffmpeg_cmd(cmd: Any) -> Any:
    if isinstance(cmd, (list, tuple)) and cmd and _is_bare_tool(cmd[0], "ffmpeg"):
        return [ffmpeg_bin(), *cmd[1:]]
    return cmd


def _parse_ffprobe_args(cmd: list[str]) -> tuple[str, list[str], str, str, bool]:
    """Extract (file_path, entries, out_fmt, select_streams, count_packets) from ffprobe args."""
    entries = ""
    out_fmt = "default"
    select_streams = ""
    count_packets = False
    target_file = ""

    i = 1
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in {"-v", "-select_streams", "-show_entries", "-of"}:
            val = str(cmd[i + 1]) if i + 1 < len(cmd) else ""
            if tok == "-select_streams":
                select_streams = val
            elif tok == "-show_entries":
                entries = val
            elif tok == "-of":
                out_fmt = val
            i += 2
            continue
        if tok == "-count_packets":
            count_packets = True
            i += 1
            continue
        if not tok.startswith("-"):
            target_file = tok
        i += 1

    entry_list = [e.strip() for e in re.split(r"[:,]", entries) if e.strip()]
    return target_file, entry_list, out_fmt, select_streams, count_packets


def _packet_flags_lines(path: str) -> str:
    lines: list[str] = []
    with av.open(path) as c:
        if not c.streams.video:
            return ""
        vs = c.streams.video[0]
        for pkt in c.demux(vs):
            if pkt.size == 0 and pkt.dts is None and pkt.pts is None:
                continue
            flags = "K_" if pkt.is_keyframe else "__"
            if pkt.is_corrupt:
                flags += "C"
            lines.append(flags)
    return ("\n".join(lines) + "\n") if lines else ""


def ffprobe_run(cmd: list[str], **kwargs: Any) -> _std_subprocess.CompletedProcess[Any]:
    """Emulate `ffprobe` CLI queries in-process via PyAV (`core.media_probe`)."""
    target_file, _, out_fmt, _, _ = _parse_ffprobe_args([str(x) for x in cmd])
    text_mode = bool(kwargs.get("text") or kwargs.get("universal_newlines"))
    encoding = kwargs.get("encoding") or "utf-8"

    def _finish(out_str: str, rc: int = 0, err_str: str = "") -> _std_subprocess.CompletedProcess[Any]:
        stdout: Any = out_str if text_mode else out_str.encode(encoding, "replace")
        stderr: Any = err_str if text_mode else err_str.encode(encoding, "replace")
        cp = _std_subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr=stderr)
        if kwargs.get("check") and rc != 0:
            raise _std_subprocess.CalledProcessError(rc, cmd, output=stdout, stderr=stderr)
        return cp

    if not target_file:
        return _finish("", 1, "ffprobe shim: missing input path")

    joined = " ".join(str(x) for x in cmd)
    if "packet=flags" in joined:
        return _finish(_packet_flags_lines(target_file))

    try:
        info = probe_media(target_file)
    except Exception as exc:
        return _finish("", 1, str(exc))

    if out_fmt == "json":
        vstream: dict[str, Any] = {
            "index": 0,
            "codec_type": "video",
            "codec_name": info["codec"],
            "width": info["width"],
            "height": info["height"],
            "r_frame_rate": info["fps_str"],
            "nb_read_packets": str(info["frames"]),
            "pix_fmt": info["pix_fmt"],
            "start_time": str(info["video_start_time"]),
            "color_space": info["color_matrix_name"],
            "color_transfer": info["color_trc_name"],
            "color_primaries": info["color_primaries_name"],
        }
        streams: list[dict[str, Any]] = [vstream]
        if "-select_streams" not in [str(x) for x in cmd]:
            for aus in info["audio_streams"]:
                streams.append(
                    {
                        "index": aus["stream_index"],
                        "codec_type": "audio",
                        "codec_name": aus["codec"],
                        "sample_rate": str(aus["sample_rate"]),
                        "channels": aus["channels"],
                        "start_time": str(aus["start_time"]),
                    }
                )
        payload = {
            "streams": streams,
            "format": {
                "start_time": str(info["format_start_time"]),
                "duration": str(info["duration_s"]),
            },
        }
        return _finish(json.dumps(payload, ensure_ascii=False))

    # CSV (`-of csv=p=0`) outputs
    if "r_frame_rate" in joined:
        return _finish(f"{info['fps_str']}\n")
    if "nb_read_packets" in joined:
        return _finish(f"{info['frames']}\n")
    if "pix_fmt" in joined:
        return _finish(f"{info['pix_fmt']}\n")
    if "timecode" in joined:
        tc = info.get("timecode")
        return _finish(f"{tc}\n" if tc else "")

    return _finish("")


class _ShimSubprocess:
    """Drop-in proxy for `subprocess` inside `xiufu_modules`."""

    PIPE = _std_subprocess.PIPE
    DEVNULL = _std_subprocess.DEVNULL
    STDOUT = _std_subprocess.STDOUT
    SubprocessError = _std_subprocess.SubprocessError
    TimeoutExpired = _std_subprocess.TimeoutExpired
    CalledProcessError = _std_subprocess.CalledProcessError
    CompletedProcess = _std_subprocess.CompletedProcess
    CREATE_NO_WINDOW = getattr(_std_subprocess, "CREATE_NO_WINDOW", 0)
    CREATE_NEW_PROCESS_GROUP = getattr(_std_subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    CREATE_BREAKAWAY_FROM_JOB = getattr(_std_subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)

    @staticmethod
    def _with_win_flags(kwargs: dict[str, Any]) -> dict[str, Any]:
        if sys.platform == "win32" and "creationflags" not in kwargs:
            kwargs = dict(kwargs)
            kwargs["creationflags"] = getattr(_std_subprocess, "CREATE_NO_WINDOW", 0)
        return kwargs

    def run(self, cmd: Any, *args: Any, **kwargs: Any) -> _std_subprocess.CompletedProcess[Any]:
        if isinstance(cmd, (list, tuple)) and cmd and _is_bare_tool(cmd[0], "ffprobe"):
            return ffprobe_run([str(x) for x in cmd], **kwargs)
        cmd2 = rewrite_ffmpeg_cmd(cmd)
        return _std_subprocess.run(cmd2, *args, **self._with_win_flags(kwargs))

    def Popen(self, cmd: Any, *args: Any, **kwargs: Any) -> _std_subprocess.Popen[Any]:
        cmd2 = rewrite_ffmpeg_cmd(cmd)
        return _std_subprocess.Popen(cmd2, *args, **self._with_win_flags(kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(_std_subprocess, name)


subprocess = _ShimSubprocess()


def builtin_face_detector_command(mode: str = "face") -> list[str]:
    """Cross-platform built-in in-process YuNet face/eyes detector command (zero external venv)."""
    return [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), mode]


def _run_detector_loop(mode: str, width: int, height: int) -> None:
    """Stdin-BGRA -> Stdout-JSON face/eyes detector backed by unified in-process YuNet tracker."""
    from patch_hub.core.face_tracker import get_face_tracker

    tracker = get_face_tracker()
    size = int(width) * int(height) * 4
    inp = sys.stdin.buffer

    while True:
        buf = bytearray()
        while len(buf) < size:
            chunk = inp.read(size - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) < size:
            break

        bgra = np.frombuffer(bytes(buf), dtype=np.uint8).reshape(height, width, 4)
        bgr = bgra[:, :, :3]
        dets = tracker.detect_frame(
            bgr,
            allow_skin_fallback=True,
            allow_geometric_fallback=False,
        )
        boxes: list[list[float]] = [[float(v) for v in d.bbox] for d in dets]
        if mode == "eyes":
            boxes = [[*b[:5], 0.35, 0.35, 0.0] for b in boxes]

        sys.stdout.write(json.dumps(boxes) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        _run_detector_loop(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
