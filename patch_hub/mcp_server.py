"""Unified `patch-hub` MCP stdio server exposing 7 core tools."""

from __future__ import annotations

import logging
import sys
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer
except ImportError:  # mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore

from patch_hub.bootstrap import bootstrap
from patch_hub.config import Settings, load_settings
from patch_hub.pipeline import PatchPipeline
from patch_hub.state import JobStore

bootstrap()

# Keep all logging strictly on stderr so stdio JSON-RPC framing is never corrupted.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

mcp = _BaseMCPServer("patch-hub")

_PIPELINE: PatchPipeline | None = None


def get_pipeline(settings: Settings | None = None) -> PatchPipeline:
    global _PIPELINE
    if _PIPELINE is None or settings is not None:
        cfg = settings or load_settings()
        _PIPELINE = PatchPipeline(settings=cfg, store=JobStore(settings=cfg))
    return _PIPELINE


@mcp.tool()
def hub_doctor() -> dict[str, Any]:
    """Check runtime, GPU/MPS/CPU, SAM 2.1 models, FlowPatch V9.1, xiufu, Huohu & Cloud readiness."""
    return get_pipeline().doctor()


@mcp.tool()
def hub_create_and_prepare(
    master_path: str,
    patch_mode: str = "green_face",
    target_platform: str = "flow",
    roi: dict[str, Any] | None = None,
    smart_seg: dict[str, Any] | None = None,
    box_color: list[int] | None = None,
    blur_sigma: float = 7.0,
    enable_depth: bool = False,
    compose_engine: str = "auto",
    effect_type: str | None = None,
    donor_path: str | None = None,
    delivery_mode: str = "both",
    prompt: str = "",
    colocate_output: bool = True,
    auto_interpolate_patches: bool = True,
    patch_subdir_name: str = "补丁",
    confirm_before_generate: bool = True,
    confirm_before_master: bool = True,
) -> dict[str, Any]:
    """Create a PatchHub job and run dual-channel prep (keyframes + segmented MP4)."""
    pipe = get_pipeline()
    job = pipe.create_job(
        master_path=master_path,
        donor_path=donor_path,
        patch_mode=patch_mode,
        compose_engine=compose_engine,
        effect_type=effect_type,
        roi=roi,
        smart_seg=smart_seg,
        box_color=box_color,
        blur_sigma=blur_sigma,
        enable_depth=enable_depth,
        target_platform=target_platform,
        delivery_mode=delivery_mode,
        prompt=prompt,
        colocate_output=colocate_output,
        auto_interpolate_patches=auto_interpolate_patches,
        patch_subdir_name=patch_subdir_name,
        confirm_before_generate=confirm_before_generate,
        confirm_before_master=confirm_before_master,
    )
    prepared = pipe.prepare(job.job_id)
    return prepared.model_dump(mode="json")


@mcp.tool()
def hub_generate(
    job_id: str,
    platform: str = "flow",
    model: str | None = None,
    aspect: str | None = None,
    resolution: str | None = None,
    duration: int | str | None = None,
    footage: str | None = None,
    copies: int = 1,
    prompt: str | None = None,
    delivery_mode: str = "both",
    upload_to_drive: bool | None = None,
    drive_folder: str | None = None,
    auto_confirm: bool = False,
    auto_send_to_review: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate and submit AI generation tasks via huohu-account-ai (respecting confirmation & 2FA gates)."""
    job = get_pipeline().generate(
        job_id,
        platform=platform,
        model=model,
        aspect=aspect,
        resolution=resolution,
        duration=duration,
        footage=footage,
        copies=copies,
        prompt=prompt,
        delivery_mode=delivery_mode,
        upload_to_drive=upload_to_drive,
        drive_folder=drive_folder,
        auto_confirm=auto_confirm,
        auto_send_to_review=auto_send_to_review,
        dry_run=dry_run,
    )
    return job.model_dump(mode="json")


@mcp.tool()
def hub_compose(
    job_id: str,
    compose_engine: str | None = None,
    face_mode: Literal["auto", "jaw", "mouth"] = "auto",
    sam_model: Literal["tiny", "base-plus"] = "tiny",
    defringe: bool = True,
    target_res: Literal["4k", "native", "1080p", "8k"] = "native",
    codec: Literal["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"] = "lossless",
    preview_only: bool = False,
) -> dict[str, Any]:
    """Smart-route or manually run FlowPatch V9.1 / xiufu / pure-effect compositing."""
    job = get_pipeline().compose(
        job_id,
        compose_engine=compose_engine,
        face_mode=face_mode,
        sam_model=sam_model,
        defringe=defringe,
        target_res=target_res,
        codec=codec,
        preview_only=preview_only,
    )
    return job.model_dump(mode="json")


@mcp.tool()
def hub_confirm(
    job_id: str,
    stage: Literal["generate", "master"],
    approved: bool = True,
    note: str = "",
) -> dict[str, Any]:
    """Approve or reject a paused confirmation gate (`generate` or `master`)."""
    job = get_pipeline().confirm(
        job_id,
        stage,
        approved=approved,
        note=note,
        auto_continue=True,
    )
    return job.model_dump(mode="json")


@mcp.tool()
def hub_verify(job_id: str) -> dict[str, Any]:
    """Run `verify-v9` lossless audit or `xiufu` QC seam/flicker verification."""
    job = get_pipeline().verify(job_id)
    return job.model_dump(mode="json")


@mcp.tool()
def hub_jobs(job_id: str | None = None) -> dict[str, Any]:
    """List all jobs or inspect a single job's status, paths, cloud links, and human action prompts."""
    pipe = get_pipeline()
    if job_id:
        return pipe.store.get_job(job_id).model_dump(mode="json")
    jobs = pipe.store.list_jobs()
    return {"jobs": [j.model_dump(mode="json") for j in jobs]}


def run_stdio() -> None:
    """Start the `patch-hub` MCP server over stdio without touching stdout."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    run_stdio()
