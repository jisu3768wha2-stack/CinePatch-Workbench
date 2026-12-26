"""Unified CLI for PatchHub v2.0.0 (`app`, `doctor`, `serve`, `mcp`, `test`, `run`, `jobs`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Sequence

from patch_hub.bootstrap import PATCHHUB_ROOT, bootstrap
from patch_hub.config import load_settings
from patch_hub.pipeline import PatchPipeline

bootstrap()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patchhub",
        description="PatchHub unified video patching, compositing & MCP workbench",
    )
    parser.add_argument("--config", default=None, help="Optional path to settings.json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python, CUDA/MPS, SAM 2.1, YuNet, unified engine, and Huohu")

    p_app = sub.add_parser("app", help="Launch PatchHub v2.0.0 in a zero-bloat desktop app window")
    p_app.add_argument("--host", default=None, help="Bind host (default from settings)")
    p_app.add_argument("--port", type=int, default=None, help="Preferred bind port (auto-shifts if busy)")
    p_app.add_argument("--width", type=int, default=1460, help="App window width in pixels")
    p_app.add_argument("--height", type=int, default=940, help="App window height in pixels")
    p_app.add_argument("--no-browser", action="store_true", help="Start server without opening a window")
    p_app.add_argument(
        "--browser",
        default="auto",
        choices=["auto", "edge", "chrome", "system"],
        help="Preferred desktop app window browser",
    )

    p_serve = sub.add_parser("serve", help="Start FastAPI server and local Web UI")
    p_serve.add_argument("--host", default=None, help="Bind host (default from settings)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default from settings)")

    sub.add_parser("mcp", help="Start `patch-hub` MCP stdio server (clean stdout)")

    p_test = sub.add_parser("test", help="Run pytest suite (`pytest -q tests/`)")
    p_test.add_argument("pytest_args", nargs=argparse.REMAINDER, help="Extra arguments passed to pytest")

    p_run = sub.add_parser("run", help="Run a PatchHub job end-to-end from CLI")
    p_run.add_argument("--master", required=True, help="Path to source master video")
    p_run.add_argument("--donor", default=None, help="Optional donor path for effect_only modes")
    p_run.add_argument("--audio", default=None, help="Optional external final-mix audio track")
    p_run.add_argument("--shot-label", default=None, help="Optional shot label for ZB_YYYYMMDD_<label>_V01.mp4")
    p_run.add_argument("--fps-24", action="store_true", help="Decimate 30fps prep segments to 24fps preserving duration")
    p_run.add_argument("--keep-agent", action="store_true", help="Keep Flow Creative Agent enabled")
    p_run.add_argument("--no-colocate", action="store_true", help="Do not copy ZB_ output next to source master")
    p_run.add_argument(
        "--no-interpolate",
        action="store_true",
        help="Disable automatic pre-compose DIS optical-flow patch frame interpolation",
    )
    p_run.add_argument(
        "--patch-subdir",
        default="补丁",
        help="Subfolder under source master directory for archived patches (default: 补丁)",
    )
    p_run.add_argument("--target-res", default="4k", choices=["4k", "native", "1080p", "8k"])
    p_run.add_argument("--codec", default="main10-hq", choices=["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"])
    p_run.add_argument("--patch-mode", default="green_face", help="Patch mode")
    p_run.add_argument("--engine", default="auto", help="Compose engine (auto|flowpatch_v9|xiufu|effect_only)")
    p_run.add_argument("--effect-type", default=None, help="Pure-effect mode when engine/patch_mode=effect_only")
    p_run.add_argument("--platform", default="flow", help="Huohu target platform")
    p_run.add_argument("--delivery", default="both", help="Delivery mode (local|cloud|both)")
    p_run.add_argument("--prompt", default="", help="Generation prompt")
    p_run.add_argument("--auto-confirm", action="store_true", help="Auto-confirm generation/master gates")
    p_run.add_argument("--dry-run", action="store_true", help="Validate payload without submitting to Huohu")
    p_run.add_argument("--preview-only", action="store_true", help="Only produce preview stills")

    p_jobs = sub.add_parser("jobs", help="List jobs or inspect one job")
    p_jobs.add_argument("--id", dest="job_id", default=None, help="Optional job_id")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Ensure all logging goes to stderr so `mcp` stdout framing stays pristine.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "mcp":
        from patch_hub.mcp_server import run_stdio

        run_stdio()
        return 0

    if args.command == "test":
        import pytest

        tests_dir = PATCHHUB_ROOT / "tests"
        extra = [a for a in (args.pytest_args or []) if a != "--"]
        pytest_argv = ["-q", str(tests_dir), *extra]
        return int(pytest.main(pytest_argv))

    settings = load_settings(args.config)

    if args.command == "app":
        from patch_hub.desktop import launch_desktop_app

        return launch_desktop_app(
            settings=settings,
            host=args.host,
            port=args.port,
            width=args.width,
            height=args.height,
            no_browser=args.no_browser,
            browser_preference=args.browser,
        )

    if args.command == "serve":
        import os
        import uvicorn

        from patch_hub.server import create_app

        os.environ.setdefault("PATCHHUB_REQUIRE_TOKEN", "1")
        host = args.host or settings.web_host
        port = args.port or settings.web_port
        app = create_app(settings=settings)
        uvicorn.run(app, host=host, port=port, log_level="info")
        return 0

    pipeline = PatchPipeline(settings=settings)

    if args.command == "doctor":
        diag = pipeline.doctor()
        print(json.dumps(diag, ensure_ascii=False, indent=2))
        return 0 if diag.get("ok") else 1

    if args.command == "jobs":
        if args.job_id:
            job = pipeline.store.get_job(args.job_id)
            print(json.dumps(job.model_dump(mode="json"), ensure_ascii=False, indent=2))
        else:
            jobs = pipeline.store.list_jobs()
            print(
                json.dumps(
                    {"jobs": [j.model_dump(mode="json") for j in jobs]},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0

    if args.command == "run":
        job = pipeline.create_job(
            master_path=args.master,
            donor_path=args.donor,
            audio_source_path=args.audio,
            shot_label=args.shot_label,
            colocate_output=not args.no_colocate,
            auto_interpolate_patches=not args.no_interpolate,
            patch_subdir_name=args.patch_subdir,
            fps_24_decimate=args.fps_24,
            keep_agent=args.keep_agent,
            patch_mode=args.patch_mode,
            compose_engine=args.engine,
            effect_type=args.effect_type,
            target_platform=args.platform,
            delivery_mode=args.delivery,
            prompt=args.prompt,
            confirm_before_generate=not args.auto_confirm,
            confirm_before_master=not args.auto_confirm,
        )
        job = pipeline.prepare(job.job_id)
        if args.patch_mode != "effect_only" and args.engine != "effect_only":
            job = pipeline.generate(
                job.job_id,
                platform=args.platform,
                delivery_mode=args.delivery,
                prompt=args.prompt,
                auto_confirm=args.auto_confirm,
                dry_run=args.dry_run,
            )
        if job.status.value in {"downloaded", "prepared"} and not args.dry_run:
            job = pipeline.compose(
                job.job_id,
                target_res=args.target_res,
                codec=args.codec,
                preview_only=args.preview_only,
                auto_confirm=args.auto_confirm,
            )
            if job.status.value == "done":
                job = pipeline.verify(job.job_id)
        print(json.dumps(job.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    parser.print_help(sys.stderr)
    return 2
