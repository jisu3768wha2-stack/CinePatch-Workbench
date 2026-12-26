"""End-to-end runner for the R5 test videos using in-memory KDBX reconciliation.

Security invariants:
- Reads KeePass master password ONLY from `PATCHHUB_KDBX_PASSWORD` env var or
  interactive `getpass.getpass(...)` prompt.
- NEVER logs, stores, or prints plaintext passwords or TOTP secrets.
- NEVER attempts to bypass Google login, 2FA, or CAPTCHA; suspends cleanly in
  `paused_human_action` with visible-browser instructions.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from patch_hub.bootstrap import PATCHHUB_ROOT, bootstrap  # noqa: E402
from patch_hub.config import load_settings  # noqa: E402
from patch_hub.integrations.kdbx_vault import (  # noqa: E402
    inspect_kdbx,
    reconcile_kdbx_accounts,
)
from patch_hub.models import JobStatus  # noqa: E402
from patch_hub.pipeline import PatchPipeline  # noqa: E402

TARGET_PROMPT = "把人脸补清晰，人物的情绪是中性，2分微笑"


def _discover_test_videos(assets_dir: Path) -> list[Path]:
    videos = sorted(
        p for p in assets_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    return videos


def _read_kdbx_password_secure() -> str:
    pw = os.environ.get("PATCHHUB_KDBX_PASSWORD", "")
    if pw:
        return pw
    return getpass.getpass("请输入测试账号.kdbx 主密码 (输入不可见): ")


def main(argv: list[str] | None = None) -> int:
    bootstrap()
    parser = argparse.ArgumentParser(
        description="Run R5 E2E pipeline on the test MP4 videos in the workspace root."
    )
    parser.add_argument(
        "--assets-dir",
        default=str(PATCHHUB_ROOT.parent),
        help="Directory containing test .mp4 files and 测试账号.kdbx",
    )
    parser.add_argument("--platform", default="flow", help="Target Huohu platform")
    parser.add_argument("--dry-run", action="store_true", help="Validate payload without submitting")
    parser.add_argument("--skip-kdbx", action="store_true", help="Skip KDBX unlock/reconciliation")
    args = parser.parse_args(argv)

    assets_dir = Path(args.assets_dir).expanduser().resolve()
    settings = load_settings()
    pipeline = PatchPipeline(settings=settings)

    summary: dict[str, Any] = {
        "assets_dir": str(assets_dir),
        "prompt": TARGET_PROMPT,
        "doctor": pipeline.doctor(),
        "kdbx": None,
        "jobs": [],
    }

    kdbx_path = assets_dir / "测试账号.kdbx"
    if not args.skip_kdbx and kdbx_path.is_file():
        master_pw = _read_kdbx_password_secure()
        inspected = inspect_kdbx(kdbx_path, master_pw)
        kdbx_summary: dict[str, Any] = inspected.model_dump(mode="json")

        containers: list[dict[str, Any]] = []
        if summary["doctor"].get("huohu", {}).get("browser_online"):
            try:
                acct_resp = pipeline.huohu.list_accounts(platform=args.platform)
                raw = (
                    acct_resp.get("accounts")
                    or acct_resp.get(args.platform)
                    or (acct_resp.get("flow") if args.platform == "nanobanana" else None)
                    or acct_resp.get("items")
                    or []
                )
                if isinstance(raw, dict):
                    raw = raw.get(args.platform) or []
                if isinstance(raw, list):
                    containers = [c for c in raw if isinstance(c, dict)]
            except Exception as exc:
                kdbx_summary["huohu_accounts_error"] = str(exc)
        else:
            kdbx_summary["huohu_accounts_note"] = "Huohu browser offline; matched against 0 live containers"

        reconciled = reconcile_kdbx_accounts(kdbx_path, master_pw, containers)
        kdbx_summary["reconciliation"] = [r.model_dump(mode="json") for r in reconciled]
        del master_pw
        summary["kdbx"] = kdbx_summary

    videos = _discover_test_videos(assets_dir)
    if not videos:
        print(json.dumps({"error": f"No .mp4 files found in {assets_dir}", **summary}, ensure_ascii=False, indent=2))
        return 1

    for video_path in videos:
        job = pipeline.create_job(
            master_path=str(video_path),
            patch_mode="green_face",
            compose_engine="auto",
            target_platform=args.platform,
            delivery_mode=settings.delivery_mode,
            prompt=TARGET_PROMPT,
            confirm_before_generate=True,
            confirm_before_master=True,
        )
        job = pipeline.prepare(job.job_id)
        job = pipeline.generate(
            job.job_id,
            platform=args.platform,
            prompt=TARGET_PROMPT,
            auto_confirm=True,
            dry_run=args.dry_run,
        )
        if job.status == JobStatus.DOWNLOADED and not args.dry_run:
            job = pipeline.compose(job.job_id, preview_only=False, auto_confirm=True)
            if job.status == JobStatus.DONE:
                job = pipeline.verify(job.job_id)

        summary["jobs"].append(
            {
                "job_id": job.job_id,
                "master_path": job.master_path,
                "status": job.status.value,
                "resolved_engine": job.resolved_engine.value if job.resolved_engine else None,
                "route_reason": job.route_reason,
                "segment_count": job.segment_count,
                "keyframes": job.prep_result.keyframes if job.prep_result else [],
                "segments": [s.video_path for s in job.prep_result.segments] if job.prep_result else [],
                "human_action_reason": job.human_action_reason,
                "human_action_instructions": job.human_action_instructions,
                "drive_view_url": job.drive_view_url,
                "cloud_video_url": job.cloud_video_url,
                "output_path": job.compose_result.output_path if job.compose_result else None,
                "verify_result": job.verify_result.model_dump(mode="json") if job.verify_result else None,
                "error_message": job.error_message,
            }
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
