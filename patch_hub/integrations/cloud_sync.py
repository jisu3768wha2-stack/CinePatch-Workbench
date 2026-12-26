"""Cloudflare quick-tunnel / bridge & Google Drive / R2 asset sync helpers."""

from __future__ import annotations

import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Any

from patch_hub.bootstrap import bootstrap
from patch_hub.integrations.huohu_client import HuohuClient
from patch_hub.models import JobRecord

bootstrap()


def flowbrowser_state_dir() -> Path:
    return Path.home() / ".flowbrowser"


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def read_bridge_state(state_dir: Path | None = None) -> dict[str, Any]:
    """Read Cloudflare bridge and quick-tunnel metadata from `~/.flowbrowser/`."""
    base = state_dir or flowbrowser_state_dir()
    bridge_file = base / "mcp-bridge.json"
    tunnel_file = base / "muse-quick-tunnel.json"

    bridge_raw = _read_json_safe(bridge_file) or {}
    tunnel_raw = _read_json_safe(tunnel_file) or {}

    return {
        "flowbrowser_dir": str(base),
        "bridge_configured": bool(bridge_raw.get("workerUrl")),
        "bridge_worker_url": bridge_raw.get("workerUrl") or "",
        "bridge_delivery_mode": bridge_raw.get("defaultDeliveryMode") or "",
        "quick_tunnel_active": bool(tunnel_raw.get("ok") and tunnel_raw.get("publicUrl")),
        "quick_tunnel_public_url": tunnel_raw.get("publicUrl") or "",
        "quick_tunnel_mcp_url": tunnel_raw.get("mcpUrl") or "",
    }


def get_cloud_status(
    huohu_client: HuohuClient | None = None,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    """Return combined Cloudflare tunnel/bridge + Google Drive readiness."""
    local_state = read_bridge_state(state_dir=state_dir)
    drive_configured = False
    live_status: dict[str, Any] = {}
    if huohu_client is not None:
        try:
            live_status = huohu_client.get_status()
            gd = live_status.get("googleDrive") or {}
            drive_configured = bool(gd.get("configured") or gd.get("ready"))
        except Exception:
            pass
    return {
        **local_state,
        "google_drive_configured": drive_configured,
        "cloud_ready": bool(
            local_state["bridge_configured"]
            or local_state["quick_tunnel_active"]
            or drive_configured
        ),
        "live_status": live_status,
    }


def _extract_task_local_files(task: dict[str, Any]) -> list[str]:
    files: list[str] = []
    for key in ("localFile", "file", "resultFile", "outputFile"):
        val = str(task.get(key) or "").strip()
        if val and val not in files:
            files.append(val)
    for list_key in ("localFiles", "files", "outputs", "resultFiles"):
        raw = task.get(list_key)
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, str):
                    s = entry.strip()
                elif isinstance(entry, dict):
                    s = str(entry.get("localFile") or entry.get("file") or entry.get("path") or "").strip()
                else:
                    s = ""
                if s and s not in files:
                    files.append(s)
    return files


def sync_job_cloud_fields(job: JobRecord, tasks: list[dict[str, Any]]) -> JobRecord:
    """Sync `driveStatus`, `driveViewUrl`, `driveDownloadUrl`, `driveFolderUrl`, `cloudVideoUrl`."""
    deliverables: list[dict[str, Any]] = []
    local_files: list[str] = list(job.patch_files)

    ordered_tasks = sorted(
        (t for t in tasks if isinstance(t, dict)),
        key=lambda t: (
            int(t["segmentIndex"]) if isinstance(t.get("segmentIndex"), int) else 10**9,
            str(t.get("name") or ""),
        ),
    )

    for task in ordered_tasks:
        status_val = str(task.get("status") or "").lower()
        if status_val not in {"done", "completed", ""}:
            continue

        task_files = _extract_task_local_files(task)
        for lf in task_files:
            if lf not in local_files:
                local_files.append(lf)

        item = {
            "id": task.get("id"),
            "name": task.get("name") or task.get("productName") or "",
            "segmentIndex": task.get("segmentIndex"),
            "batchId": task.get("batchId") or task.get("productId") or "",
            "platform": task.get("platform") or "",
            "localFile": task_files[0] if task_files else "",
            "localFiles": task_files,
            "driveStatus": task.get("driveStatus") or "",
            "driveViewUrl": task.get("driveViewUrl") or "",
            "driveDownloadUrl": task.get("driveDownloadUrl") or "",
            "driveFolderUrl": task.get("driveFolderUrl") or "",
            "cloudVideoUrl": task.get("cloudVideoUrl") or "",
        }
        deliverables.append(item)

        if item["driveStatus"] and not job.drive_status:
            job.drive_status = item["driveStatus"]
        if item["driveViewUrl"] and not job.drive_view_url:
            job.drive_view_url = item["driveViewUrl"]
        if item["driveDownloadUrl"] and not job.drive_download_url:
            job.drive_download_url = item["driveDownloadUrl"]
        if item["driveFolderUrl"] and not job.drive_folder_url:
            job.drive_folder_url = item["driveFolderUrl"]
        if item["cloudVideoUrl"] and not job.cloud_video_url:
            job.cloud_video_url = item["cloudVideoUrl"]

    job.patch_files = local_files
    job.cloud_sync = {
        **(job.cloud_sync or {}),
        "deliverables": deliverables,
        "segment_outputs": [
            {"name": d["name"], "localFiles": d["localFiles"]}
            for d in deliverables
            if d["localFiles"]
        ],
        "bridge": read_bridge_state(),
    }
    return job


def trigger_drive_upload(
    huohu_client: HuohuClient,
    *,
    batch_id: str | None = None,
    task_id: str | None = None,
    drive_folder: str | None = None,
) -> dict[str, Any]:
    """Trigger or retry Google Drive upload via `bam_manage_tasks(action="uploadDrive")`."""
    if not batch_id and not task_id:
        raise ValueError("Either batch_id or task_id must be provided for uploadDrive")
    return huohu_client.manage_tasks(
        "uploadDrive",
        batchId=batch_id,
        id=task_id,
        driveFolder=drive_folder,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def transfer_assets_r2(
    huohu_client: HuohuClient,
    file_paths: list[str | Path],
) -> dict[str, Any]:
    """Request Huohu R2 fast cloud transfer URLs (`bam_transfer_files`) for local assets."""
    specs: list[dict[str, Any]] = []
    for fp in file_paths:
        p = Path(fp)
        if not p.is_file():
            raise FileNotFoundError(f"Asset file not found for transfer: {p}")
        mime, _ = mimetypes.guess_type(str(p))
        specs.append(
            {
                "name": p.name,
                "mimeType": mime or "application/octet-stream",
                "sha256": _sha256_file(p),
            }
        )
    return huohu_client.transfer_files(specs)
