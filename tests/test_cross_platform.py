"""Cross-platform macOS (`darwin`) & Windows (`win32`) acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tokenize
import types

import pytest

from core import flowpatch_bridge
from core.xiufu_modules import _shim, face, facedet, plat
from patch_hub import bootstrap, config
from patch_hub.integrations import huohu_client


def test_zero_hardcoded_windows_drive_letters_in_core_and_example_config() -> None:
    root = bootstrap.PATCHHUB_ROOT
    example_cfg = root / "config" / "settings.example.json"
    example_text = example_cfg.read_text(encoding="utf-8")
    # Match standalone Windows drive-letter paths (e.g. "C:\..." or "F:/...") without matching URLs (http://) or POSIX PATH (/usr/bin:/bin)
    drive_re = re.compile(r"(?<![A-Za-z0-9_/])[A-Za-z]:[/\\]")
    assert not drive_re.search(example_text), "settings.example.json must be portable"

    # Also verify settings.example.json parses cleanly
    parsed = json.loads(example_text)
    assert parsed["runtime_root"] == ""
    assert parsed["huohu_mcp_entry"] in ("", "./browser/tools/bam-mcp-server.cjs")

    scan_dirs = [root / "patch_hub", root / "core", root / "web"]
    offenders: list[str] = []
    for base in scan_dirs:
        for file_path in base.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.suffix == ".py":
                with file_path.open("rb") as fh:
                    for tok in tokenize.tokenize(fh.readline):
                        if tok.type == tokenize.STRING and drive_re.search(tok.string):
                            offenders.append(f"{file_path}:{tok.start[0]}: {tok.string}")
            elif file_path.suffix in {".js", ".html", ".css"}:
                for lineno, line in enumerate(
                    file_path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
                ):
                    stripped = line.lstrip()
                    if stripped.startswith("//"):
                        continue
                    if drive_re.search(line):
                        offenders.append(f"{file_path}:{lineno}: {stripped}")
    assert offenders == [], f"Found hardcoded Windows drive letters in: {offenders}"


def test_macos_and_windows_path_and_binary_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Mock macOS (darwin)
    fake_home = tmp_path / "mac_home"
    mac_huohu = (
        fake_home
        / "Library"
        / "Application Support"
        / "火狐多账号管理器"
        / "tools"
        / "bam-mcp-server.cjs"
    )
    mac_huohu.parent.mkdir(parents=True, exist_ok=True)
    mac_huohu.write_text("// mock mcp", encoding="utf-8")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(plat, "IS_WIN", False)
    monkeypatch.setattr(plat, "IS_MAC", True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("PATCHHUB_HUOHU_MCP_ENTRY", raising=False)
    monkeypatch.delenv("PATCHHUB_NODE_BIN", raising=False)
    monkeypatch.delenv("NODE_BIN", raising=False)
    monkeypatch.delenv("FFMPEG_BIN", raising=False)

    assert bootstrap.detect_os() == "macos"
    assert config.default_huohu_mcp_entry() == mac_huohu.as_posix()
    assert huohu_client.resolve_huohu_mcp_entry() == mac_huohu

    assert "Library/Application Support/PatchHub" in plat.state_dir().replace("\\", "/")
    assert "Library/Caches/PatchHub" in plat.cache_dir().replace("\\", "/")
    assert plat.exe_name("FlowPatchCLI") == "FlowPatchCLI"
    assert plat.venv_python("/tmp/v").replace("\\", "/").endswith("/bin/python")

    # Mock Homebrew node & ffmpeg on darwin
    hb_node = Path("/opt/homebrew/bin/node")
    hb_ffmpeg = Path("/opt/homebrew/bin/ffmpeg")
    orig_is_file = Path.is_file
    monkeypatch.setattr(bootstrap.shutil, "which", lambda _name: None)
    monkeypatch.setattr(huohu_client.shutil, "which", lambda _name: None)
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        types.SimpleNamespace(get_ffmpeg_exe=lambda: ""),
    )
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: True if self in (hb_node, hb_ffmpeg) else orig_is_file(self),
    )
    assert bootstrap.find_node_binary() == str(hb_node)
    assert huohu_client.resolve_node_bin() == str(hb_node)
    assert bootstrap.find_ffmpeg_binary() == str(hb_ffmpeg)

    # 2. Mock Windows (win32)
    win_local = tmp_path / "win_local"
    win_huohu = win_local / "Programs" / "火狐多账号管理器" / "tools" / "bam-mcp-server.cjs"
    win_huohu.parent.mkdir(parents=True, exist_ok=True)
    win_huohu.write_text("// win mock mcp", encoding="utf-8")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(plat, "IS_WIN", True)
    monkeypatch.setattr(plat, "IS_MAC", False)
    monkeypatch.setenv("LOCALAPPDATA", str(win_local))

    assert bootstrap.detect_os() == "windows"
    bundled_win = (bootstrap.PATCHHUB_ROOT / "browser" / "firefox" / "firefox.exe").is_file()
    expected_win = "./browser/tools/bam-mcp-server.cjs" if bundled_win else win_huohu.as_posix()
    assert config.default_huohu_mcp_entry() == expected_win
    assert huohu_client.resolve_huohu_mcp_entry() == win_huohu
    assert plat.state_dir().startswith(str(win_local))
    assert plat.exe_name("FlowPatchCLI") == "FlowPatchCLI.exe"
    assert plat.venv_python("C:/venv").replace("\\", "/").endswith("/Scripts/python.exe")


def test_cross_platform_compute_device_and_cli_command_building(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fake torch supporting mps / cuda selection tests
    class _FakeCuda:
        def __init__(self, avail: bool) -> None:
            self._avail = avail

        def is_available(self) -> bool:
            return self._avail

    class _FakeMps:
        def __init__(self, avail: bool) -> None:
            self._avail = avail

        def is_available(self) -> bool:
            return self._avail

    def _make_torch(cuda_avail: bool, mps_avail: bool) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            cuda=_FakeCuda(cuda_avail),
            backends=types.SimpleNamespace(mps=_FakeMps(mps_avail)),
        )

    # macOS Apple Silicon MPS selection + PYTORCH_ENABLE_MPS_FALLBACK=1
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(plat, "IS_WIN", False)
    monkeypatch.setattr(plat, "IS_MAC", True)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setenv("FLOWPATCH_DEVICE", "auto")
    monkeypatch.setitem(sys.modules, "torch", _make_torch(cuda_avail=False, mps_avail=True))

    assert flowpatch_bridge.detect_compute_device() == "mps"
    assert plat.torch_device(sys.modules["torch"]) == "mps"

    # macOS CPU fallback when MPS unavailable
    monkeypatch.setitem(sys.modules, "torch", _make_torch(cuda_avail=False, mps_avail=False))
    assert flowpatch_bridge.detect_compute_device() == "cpu"

    # Explicit FLOWPATCH_DEVICE=cpu override even if CUDA available
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torch", _make_torch(cuda_avail=True, mps_avail=False))
    assert flowpatch_bridge.detect_compute_device() == "cuda"
    monkeypatch.setenv("FLOWPATCH_DEVICE", "cpu")
    assert flowpatch_bridge.detect_compute_device() == "cpu"

    # FlowPatch v2.0 single-engine strictly invokes in-process compose_pipeline_v8 (no FlowPatchCLI subprocess)
    called_args: list[dict] = []

    def _fake_compose_v8(**kwargs):
        called_args.append(kwargs)
        return {"ok": True}

    monkeypatch.setitem(
        sys.modules,
        "compositor_v8",
        types.SimpleNamespace(compose_pipeline_v8=_fake_compose_v8),
    )
    fp_home = tmp_path / "fp_home"
    fp_home.mkdir()
    cache_dir = tmp_path / "fp_cache"
    qc_p = tmp_path / "qc"
    recipe = flowpatch_bridge.FlowPatchRecipeV91(
        master=str(tmp_path / "master.mp4"),
        patches=[str(tmp_path / "patch.mp4")],
        out=str(tmp_path / "out_V01.mkv"),
    )

    res_prev = flowpatch_bridge._invoke_inprocess_compose(
        fp_home, recipe, cache_dir, qc_p, preview_only=True
    )
    assert res_prev["ok"] is True
    assert called_args[-1]["cache_dir"] == str(cache_dir)
    assert called_args[-1]["qc_dir"] == str(qc_p)
    assert called_args[-1]["preview_only"] is True

    res_full = flowpatch_bridge._invoke_inprocess_compose(
        fp_home, recipe, cache_dir, qc_p, preview_only=False
    )
    assert res_full["ok"] is True
    assert called_args[-1]["preview_only"] is False
    assert called_args[-1]["out_path"] == str(tmp_path / "out_V01.mkv")
    assert not hasattr(flowpatch_bridge, "_invoke_cli_fallback")


def test_cross_platform_face_detector_and_preview_encoder_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Windows dispatches to MediaPipe / builtin detector command
    monkeypatch.setattr(plat, "IS_WIN", True)
    monkeypatch.setattr(plat, "IS_MAC", False)
    monkeypatch.delenv("XIUFU_FACE_DETECTOR", raising=False)
    monkeypatch.delenv("XIUFU_FACE_BACKEND", raising=False)
    monkeypatch.setenv("XIUFU_FACE", str(tmp_path / "no_face_env"))

    assert face.use_mediapipe() is True
    win_cmd = face.detector(mode="face")
    assert isinstance(win_cmd, list)
    assert Path(win_cmd[-2]).name == "_shim.py"
    assert win_cmd[-1] == "face"

    # macOS uses Vision (swiftc) when available, or falls back cleanly to facedet/builtin when swiftc absent
    monkeypatch.setattr(plat, "IS_WIN", False)
    monkeypatch.setattr(plat, "IS_MAC", True)
    monkeypatch.setattr(face, "CACHE", str(tmp_path / "mac_cache"))
    assert face.use_mediapipe() is False

    def _raise_missing(*args, **kwargs):
        raise FileNotFoundError("swiftc not installed")

    monkeypatch.setattr(face.subprocess, "run", _raise_missing)
    mac_fallback_cmd = face.detector(mode="face")
    assert isinstance(mac_fallback_cmd, list)
    assert mac_fallback_cmd[-1] == "face"

    # preview_venc dispatch on darwin (VideoToolbox vs libx265 fallback)
    monkeypatch.setattr(plat, "_vt_hevc", True)
    assert "hevc_videotoolbox" in plat.preview_venc()
    monkeypatch.setattr(plat, "_vt_hevc", False)
    assert "libx265" in plat.preview_venc()

    # preview_venc dispatch on win32 (NVENC vs libx265 fallback)
    monkeypatch.setattr(plat, "IS_WIN", True)
    monkeypatch.setattr(plat, "IS_MAC", False)
    monkeypatch.setattr(plat, "_nvenc", True)
    assert "hevc_nvenc" in plat.preview_venc()
    monkeypatch.setattr(plat, "_nvenc", False)
    assert "libx265" in plat.preview_venc()


def test_macos_shell_scripts_strict_lf_line_endings() -> None:
    patchhub_root = bootstrap.PATCHHUB_ROOT
    workspace_root = patchhub_root.parent
    shell_scripts = [
        workspace_root / "启动工作台.command",
        patchhub_root / "scripts" / "patchhub.sh",
    ]
    for script_path in shell_scripts:
        assert script_path.is_file(), f"Missing macOS launcher script: {script_path}"
        raw = script_path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {script_path}"
        assert b"\r" not in raw, f"CR byte detected in {script_path}"
        assert raw.startswith(b"#!/usr/bin/env bash\n"), (
            f"Expected LF bash shebang in {script_path}"
        )
