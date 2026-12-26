"""Unified PatchHub workflow orchestrator (`PatchPipeline`)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import importlib.util
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Literal

from patch_hub.bootstrap import (
    PATCHHUB_ROOT,
    bootstrap,
    detect_os,
    detect_torch_device,
    find_ffmpeg_binary,
    find_node_binary,
    find_python_executable,
)
from patch_hub.config import Settings, load_settings
from patch_hub.security import validate_safe_media_path
from patch_hub.integrations.cloud_sync import (
    get_cloud_status,
    sync_job_cloud_fields,
    trigger_drive_upload,
)
from patch_hub.integrations.huohu_client import (
    DEFAULT_SUBMISSION_JITTER_SEC,
    HumanActionRequired,
    HuohuClient,
    build_huohu_payload,
    human_submission_delay,
)
from patch_hub.models import (
    ComposeEngine,
    ComposeResult,
    DeliveryMode,
    EffectType,
    JobRecord,
    JobStatus,
    PatchFrameAuditReport,
    PatchMode,
    PrepResult,
    RoiKeyframe,
    RoiRect,
    ShotDiagnosis,
    SmartSegOptions,
    VerifyResult,
)
from patch_hub.state import JobStore

bootstrap()

SAM21_SHA256 = {
    "tiny": "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
    "base-plus": "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780",
}

HAAR_SHA256 = "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0"


def _next_zb_path(parent: Path, label: str, ext: str = ".mp4") -> Path:
    safe_label = re.sub(r'[<>:"/\\|?*]+', "_", (label or "成品").strip()).strip("_") or "成品"
    date_tag = datetime.now().strftime("%Y%m%d")
    ver = 1
    while True:
        cand = parent / f"ZB_{date_tag}_{safe_label}_V{ver:02d}{ext}"
        if not cand.exists():
            return cand
        ver += 1


def _sanitize_subdir_name(name: str | None, default: str = "补丁") -> str:
    """Keep subdir strictly a single safe folder name under master's parent."""
    raw = (name or default).strip()
    raw = raw.replace("\\", "/").split("/")[-1].strip()
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", raw).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return default
    return cleaned


def _sanitize_patch_subdir_name(name: str | None) -> str:
    return _sanitize_subdir_name(name, default="补丁")


def _colocate_prep_assets(job: JobRecord, prep_res: PrepResult) -> dict[str, Any]:
    """Sync reference images, prep videos, and QC contact sheets into `<master_dir>/<备料>/` (SHA-256 deduped)."""
    master_p = Path(job.master_path)
    if not master_p.parent.is_dir():
        return {"prep_dir": None, "colocated_prep_files": []}

    subdir = _sanitize_subdir_name(getattr(job, "prep_subdir_name", "备料"), default="备料")
    prep_dir = master_p.parent / subdir
    label = job.shot_label or master_p.stem
    seen_hashes = _existing_sha256_map(prep_dir)
    copied: list[str] = []

    candidates: list[tuple[str, Path]] = []
    for i, kf in enumerate(prep_res.keyframes or [], 1):
        candidates.append((f"{label}_参考图{i:02d}", Path(kf)))
    for i, seg in enumerate(prep_res.segments or [], 1):
        if seg.video_path:
            candidates.append((f"{label}_备料视频{i:02d}", Path(seg.video_path)))
        for j, skf in enumerate(seg.keyframes or [], 1):
            candidates.append((f"{label}_分段{i:02d}_参考图{j:02d}", Path(skf)))
    if prep_res.prep_manifest_path:
        mp = Path(prep_res.prep_manifest_path)
        if mp.parent.is_dir():
            for img_p in sorted(mp.parent.glob("*qc*.jpg")) + sorted(mp.parent.glob("*check*.jpg")):
                candidates.append((f"{label}_备料质检_{img_p.stem}", img_p))

    for stem, src_p in candidates:
        if not src_p.is_file():
            continue
        prep_dir.mkdir(parents=True, exist_ok=True)
        h = _file_sha256(src_p)
        if h in seen_hashes:
            path_str = str(seen_hashes[h])
            if path_str not in copied:
                copied.append(path_str)
            continue
        safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", stem).strip(" .") or "prep"
        dst_p = prep_dir / f"{safe_stem}{src_p.suffix or '.bin'}"
        idx = 2
        while dst_p.exists():
            dst_p = prep_dir / f"{safe_stem}_{idx:02d}{src_p.suffix or '.bin'}"
            idx += 1
        shutil.copy2(src_p, dst_p)
        seen_hashes[h] = dst_p
        copied.append(str(dst_p))

    return {"prep_dir": str(prep_dir) if prep_dir.is_dir() else None, "colocated_prep_files": copied}


def _existing_sha256_map(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not directory.is_dir():
        return out
    for p in directory.iterdir():
        if p.is_file():
            try:
                out[_file_sha256(p)] = p
            except Exception:
                continue
    return out


def _colocate_zb_patches(
    job: JobRecord,
    repaired_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Archive generated patches (and distinct DIS-repaired copies) strictly into `<master_dir>/<补丁>/`."""
    master_p = Path(job.master_path)
    if not master_p.parent.is_dir():
        return {"patch_dir": None, "colocated_patches": [], "colocated_repaired_patches": []}

    subdir = _sanitize_patch_subdir_name(getattr(job, "patch_subdir_name", "补丁"))
    patch_dir = master_p.parent / subdir
    label = job.shot_label or master_p.stem
    rep_map = repaired_map or {}

    copied_patches: list[str] = []
    copied_repaired: list[str] = []
    seen_hashes: dict[str, Path] = _existing_sha256_map(patch_dir)

    for i, pf in enumerate(job.patch_files, 1):
        pp = Path(pf)
        if not pp.is_file():
            continue
        patch_dir.mkdir(parents=True, exist_ok=True)
        h_orig = _file_sha256(pp)
        if h_orig in seen_hashes:
            copied_patches.append(str(seen_hashes[h_orig]))
        else:
            pdst = _next_zb_path(patch_dir, f"{label}_补丁{i:02d}", ext=pp.suffix or ".mp4")
            shutil.copy2(pp, pdst)
            seen_hashes[h_orig] = pdst
            copied_patches.append(str(pdst))

        rep_src_str = rep_map.get(str(pp))
        if rep_src_str:
            rp = Path(rep_src_str)
            if rp.is_file():
                h_rep = _file_sha256(rp)
                if h_rep in seen_hashes:
                    if str(seen_hashes[h_rep]) not in copied_repaired:
                        copied_repaired.append(str(seen_hashes[h_rep]))
                else:
                    rdst = _next_zb_path(
                        patch_dir, f"{label}_补丁{i:02d}_补帧修复", ext=rp.suffix or ".mp4"
                    )
                    shutil.copy2(rp, rdst)
                    seen_hashes[h_rep] = rdst
                    copied_repaired.append(str(rdst))

    return {
        "patch_dir": str(patch_dir) if patch_dir.is_dir() else None,
        "colocated_patches": copied_patches,
        "colocated_repaired_patches": copied_repaired,
    }


def _repaired_map_from_metrics(metrics: dict[str, Any] | None) -> dict[str, str]:
    rep_map: dict[str, str] = {}
    if not isinstance(metrics, dict):
        return rep_map
    audit = metrics.get("patch_frame_audit")
    if not isinstance(audit, dict):
        return rep_map
    for it in audit.get("items") or []:
        if isinstance(it, dict) and it.get("repaired") and it.get("patch_path") and it.get("repaired_path"):
            rep_map[str(it["patch_path"])] = str(it["repaired_path"])
    return rep_map


def _colocate_zb_deliverable(
    job: JobRecord,
    source_output: str | Path,
    target_res: str = "4k",
    repaired_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export/copy ONE high-bitrate 10-bit MP4 (`>=4K`, `>4K` keep native) in `<master_dir>/`, patches in `<master_dir>/<补丁>/`."""
    from core.media_probe import probe_media, require_ffmpeg_bin
    from patch_hub.core.mv_compositor import detect_fast_hevc10_encoder, resolve_target_wh

    src_p = Path(source_output)
    master_p = Path(job.master_path)
    if not src_p.is_file() or not master_p.parent.is_dir():
        return {}

    label = job.shot_label or master_p.stem
    dst_p = _next_zb_path(master_p.parent, label, ext=".mp4")
    audio_src = (
        job.audio_source_path
        if (job.audio_source_path and Path(job.audio_source_path).is_file())
        else str(master_p)
    )
    meta = probe_media(src_p)
    src_w, src_h = int(meta["width"]), int(meta["height"])
    dst_w, dst_h = resolve_target_wh(src_w, src_h, target_res=target_res if target_res != "native" else "4k")

    # Fast copy only when already 10-bit HEVC MP4 at target size with hvc1 and no external audio override
    is_10bit_hevc = (
        src_p.suffix.lower() == ".mp4"
        and "hevc" in str(meta.get("codec") or "").lower()
        and ("10" in str(meta.get("pix_fmt") or "") or "p010" in str(meta.get("pix_fmt") or ""))
        and src_w == dst_w
        and src_h == dst_h
        and audio_src == str(master_p)
    )
    if is_10bit_hevc:
        shutil.copy2(src_p, dst_p)
    else:
        ffmpeg = require_ffmpeg_bin()
        enc = detect_fast_hevc10_encoder(ffmpeg)
        has_audio = bool(meta.get("has_audio")) or bool(job.audio_source_path and Path(job.audio_source_path).is_file())
        vf_parts: list[str] = []
        if src_w != dst_w or src_h != dst_h:
            vf_parts.append(f"scale={dst_w}:{dst_h}:flags=lanczos")
        pix = "p010le" if enc in ("hevc_nvenc", "hevc_videotoolbox") else "yuv420p10le"
        vf_parts.append(f"format={pix}")
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(src_p)]
        if has_audio:
            cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
        else:
            cmd += ["-map", "0:v:0"]
        cmd += ["-vf", ",".join(vf_parts)]
        if enc == "hevc_nvenc":
            cmd += ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "constqp", "-qp", "11", "-tag:v", "hvc1"]
        elif enc == "hevc_videotoolbox":
            cmd += ["-c:v", "hevc_videotoolbox", "-q:v", "82", "-tag:v", "hvc1"]
        else:
            cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", "12", "-tag:v", "hvc1", "-x265-params", "log-level=error"]
        cmd += ["-movflags", "+faststart", str(dst_p)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        proc = subprocess.run(cmd, capture_output=True, creationflags=flags)
        if proc.returncode != 0:
            raise RuntimeError(f"ZB deliverable encode failed: {proc.stderr.decode('utf-8', 'replace')}")

    patch_info = _colocate_zb_patches(job, repaired_map=repaired_map)
    return {"colocated_output": str(dst_p), **patch_info}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PatchPipeline:
    """High-level orchestrator spanning prep, generation, compositing, and verification."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: JobStore | None = None,
        huohu_client: HuohuClient | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.store = store or JobStore(settings=self.settings)
        self.huohu = huohu_client or HuohuClient(settings=self.settings)

    # ------------------------------------------------------------------
    # Environment Diagnostics (`doctor`)
    # ------------------------------------------------------------------

    def doctor(self) -> dict[str, Any]:
        """Inspect runtime, GPU/MPS/CPU, FlowPatch V9.1, SAM 2.1, xiufu, Huohu & Cloud."""
        fp_home = self.settings.resolved_flowpatch_home
        device = detect_torch_device()

        cuda_info: dict[str, Any] = {"available": False, "device_name": None}
        mps_info: dict[str, Any] = {"available": False}
        torch_version: str | None = None
        try:
            import torch

            torch_version = getattr(torch, "__version__", None)
            if torch.cuda.is_available():
                cuda_info = {
                    "available": True,
                    "device_name": torch.cuda.get_device_name(0),
                    "device_count": torch.cuda.device_count(),
                }
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                mps_info = {"available": True}
        except Exception as exc:
            cuda_info["error"] = str(exc)

        sam_status: dict[str, Any] = {}
        canonical_models = PATCHHUB_ROOT / "models"
        for variant, expected_hash in SAM21_SHA256.items():
            weight_path = canonical_models / f"sam2.1-hiera-{variant}" / "model.safetensors"
            if not weight_path.is_file():
                weight_path = fp_home / "models" / f"sam2.1-hiera-{variant}" / "model.safetensors"
            if not weight_path.is_file():
                sam_status[variant] = {"status": "missing", "path": str(weight_path)}
            else:
                actual = _file_sha256(weight_path)
                sam_status[variant] = {
                    "status": "ok" if actual == expected_hash else "hash_mismatch",
                    "path": str(weight_path),
                    "sha256_match": actual == expected_hash,
                }

        from patch_hub.core.face_tracker import get_face_tracker, resolve_yunet_model_path

        yunet_path = resolve_yunet_model_path(extra_home=fp_home)
        yunet_tracker = get_face_tracker(extra_home=fp_home)
        yunet_expected = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
        if yunet_path is not None and yunet_path.is_file():
            yunet_sha = _file_sha256(yunet_path)
            yunet_status = {
                "status": "ok" if (yunet_tracker.has_yunet and yunet_sha == yunet_expected) else ("loaded" if yunet_tracker.has_yunet else "fallback"),
                "path": str(yunet_path),
                "sha256_match": yunet_sha == yunet_expected,
                "backend": yunet_tracker.backend,
                "inprocess": True,
            }
        else:
            yunet_status = {
                "status": "missing",
                "path": str(canonical_models / "face_detection_yunet_2023mar.onnx"),
                "sha256_match": False,
                "backend": yunet_tracker.backend,
                "inprocess": True,
            }

        depth_weight = self.settings.depth_model_dir / "model.safetensors"
        if not depth_weight.is_file():
            depth_status = {
                "status": "not_downloaded",
                "path": str(depth_weight),
                "model_id": self.settings.depth_model_id,
                "revision": self.settings.depth_model_revision,
            }
        else:
            actual_depth = _file_sha256(depth_weight)
            depth_status = {
                "status": "ready" if actual_depth == self.settings.depth_model_sha256 else "hash_mismatch",
                "path": str(depth_weight),
                "sha256_match": actual_depth == self.settings.depth_model_sha256,
                "model_id": self.settings.depth_model_id,
                "revision": self.settings.depth_model_revision,
            }

        fp_modules_ok = (fp_home / "compositor_v8.py").is_file() and (fp_home / "v9_matting.py").is_file()
        xiufu_ok = (PATCHHUB_ROOT / "core" / "xiufu_modules" / "__init__.py").is_file()

        face_backend = yunet_tracker.backend

        huohu_diag = self.huohu.doctor()
        cloud_diag = get_cloud_status(huohu_client=self.huohu if huohu_diag.get("browser_online") else None)

        kdbx_default = PATCHHUB_ROOT.parent / "测试账号.kdbx"
        kdbx_info = {
            "default_path_exists": kdbx_default.is_file(),
            "default_path": str(kdbx_default),
        }

        from patch_hub.integrations.browser_launcher import resolve_browser_info

        browser_info = resolve_browser_info(self.settings)
        return {
            "ok": bool(fp_modules_ok and xiufu_ok and sam_status.get("tiny", {}).get("status") == "ok"),
            "platform": {
                "os": detect_os(),
                "sys_platform": sys.platform,
                "arch": platform.machine(),
                "python_version": platform.python_version(),
                "python_executable": find_python_executable(fp_home),
            },
            "compute": {
                "device": device,
                "torch_version": torch_version,
                "cuda": cuda_info,
                "mps": mps_info,
            },
            "binaries": {
                "ffmpeg_bin": find_ffmpeg_binary(),
                "node_bin": find_node_binary(),
            },
            "flowpatch": {
                "home": str(fp_home),
                "modules_ok": fp_modules_ok,
                "sam2_1": sam_status,
            },
            "xiufu": {
                "modules_ok": xiufu_ok,
                "face_detector_backend": face_backend,
            },
            "face_tracker": yunet_status,
            "engine_version": "1.0.0",
            "unified_engine": True,
            "depth_anything_v2_small": depth_status,
            "huohu": huohu_diag,
            "browser": browser_info,
            "cloud": cloud_diag,
            "kdbx": kdbx_info,
        }

    # ------------------------------------------------------------------
    # Smart Shot Diagnosis (`diagnose_shot`)
    # ------------------------------------------------------------------

    def diagnose_shot(
        self,
        master_path: str | Path,
        roi: RoiRect | dict[str, Any] | None = None,
        prompt: str = "",
        audio_source_path: str | Path | None = None,
        reference_image_path: str | Path | None = None,
    ) -> ShotDiagnosis:
        """Analyze a shot and recommend optimal v2.0 prep/generation/compose parameters."""
        from patch_hub.core.patch_advisor import diagnose_shot as _diagnose_shot

        safe_master = str(validate_safe_media_path(str(master_path)))
        safe_audio = (
            str(validate_safe_media_path(str(audio_source_path)))
            if audio_source_path
            else None
        )
        safe_ref = (
            str(validate_safe_media_path(str(reference_image_path)))
            if reference_image_path
            else None
        )
        return _diagnose_shot(
            master_path=safe_master,
            roi=roi,
            prompt=prompt,
            audio_source_path=safe_audio,
            reference_image_path=safe_ref,
        )

    def check_and_repair_patches(self, job_id: str) -> PatchFrameAuditReport:
        """Audit all patch files of a job for missing/dropped/frozen frames and repair via DIS flow."""
        from patch_hub.core.patch_frame_guard import ensure_job_patches_integrity

        job = self.store.get_job(job_id)
        safe_patches = [str(validate_safe_media_path(str(p))) for p in job.patch_files]
        checked_job = job.model_copy(update={"patch_files": safe_patches})
        _, report = ensure_job_patches_integrity(checked_job, self.settings)
        self.store.append_log(
            job_id,
            f"Patch frame audit: ok={report.ok} repaired={report.repaired_any} "
            f"missing={report.total_missing_frames} gaps={report.total_pts_gaps} "
            f"frozen={report.total_frozen_jumps} interpolated={report.total_interpolated_frames}",
        )
        return report

    # ------------------------------------------------------------------
    # Job Lifecycle
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        master_path: str,
        donor_path: str | None = None,
        backdrop_ref: str | None = None,
        reference_image_path: str | None = None,
        audio_source_path: str | None = None,
        shot_label: str | None = None,
        colocate_output: bool = False,
        auto_interpolate_patches: bool = True,
        patch_subdir_name: str = "补丁",
        prep_subdir_name: str = "备料",
        fps_24_decimate: bool = False,
        keep_agent: bool = False,
        patch_mode: PatchMode | str = PatchMode.GREEN_FACE,
        compose_engine: ComposeEngine | str = ComposeEngine.AUTO,
        effect_type: EffectType | str | None = None,
        roi: RoiRect | dict[str, Any] | None = None,
        roi_keyframes: list[RoiKeyframe | dict[str, Any]] | None = None,
        smart_seg: SmartSegOptions | dict[str, Any] | None = None,
        box_color: list[int] | None = None,
        blur_sigma: float = 7.0,
        feather_px: float = 18.0,
        enable_depth: bool | None = None,
        face_mode: Literal["auto", "jaw", "mouth"] = "auto",
        sam_model: Literal["tiny", "base-plus"] = "tiny",
        target_platform: str | None = None,
        delivery_mode: DeliveryMode | str | None = None,
        upload_to_drive: bool | None = None,
        drive_folder: str | None = None,
        prompt: str = "",
        confirm_before_generate: bool | None = None,
        confirm_before_master: bool | None = None,
        need_lossless_verify: bool = True,
        need_defringe: bool = True,
        need_complex_color_or_seam_solve: bool = False,
        has_backdrop_or_bright_wall: bool = False,
        job_id: str | None = None,
    ) -> JobRecord:
        pm = PatchMode(patch_mode)
        ce = ComposeEngine(compose_engine)
        eff = EffectType(effect_type) if effect_type is not None else None
        dm = DeliveryMode(delivery_mode) if delivery_mode is not None else DeliveryMode(self.settings.delivery_mode)

        parsed_roi = (
            roi
            if isinstance(roi, RoiRect) or roi is None
            else RoiRect.model_validate(roi)
        )
        parsed_kfs = [
            kf if isinstance(kf, RoiKeyframe) else RoiKeyframe.model_validate(kf)
            for kf in (roi_keyframes or [])
        ]
        parsed_seg = (
            smart_seg
            if isinstance(smart_seg, SmartSegOptions) or smart_seg is None
            else SmartSegOptions.model_validate(smart_seg)
        )

        safe_master = str(validate_safe_media_path(str(master_path)))
        safe_donor = str(validate_safe_media_path(str(donor_path))) if donor_path else None
        safe_backdrop = str(validate_safe_media_path(str(backdrop_ref))) if backdrop_ref else None
        safe_ref_img = (
            str(validate_safe_media_path(str(reference_image_path)))
            if reference_image_path
            else None
        )
        safe_audio_src = (
            str(validate_safe_media_path(str(audio_source_path)))
            if audio_source_path
            else None
        )

        job = self.store.create_job(
            job_id=job_id,
            master_path=safe_master,
            donor_path=safe_donor,
            backdrop_ref=safe_backdrop,
            reference_image_path=safe_ref_img,
            audio_source_path=safe_audio_src,
            shot_label=shot_label,
            colocate_output=colocate_output,
            auto_interpolate_patches=bool(auto_interpolate_patches),
            patch_subdir_name=_sanitize_patch_subdir_name(patch_subdir_name),
            prep_subdir_name=_sanitize_subdir_name(prep_subdir_name, default="备料"),
            fps_24_decimate=fps_24_decimate,
            keep_agent=keep_agent,
            patch_mode=pm,
            compose_engine=ce,
            effect_type=eff,
            roi=parsed_roi,
            roi_keyframes=parsed_kfs,
            smart_seg=parsed_seg,
            box_color=box_color,
            blur_sigma=blur_sigma,
            feather_px=feather_px,
            enable_depth=self.settings.enable_depth_default if enable_depth is None else enable_depth,
            face_mode=face_mode,
            sam_model=sam_model,
            target_platform=target_platform or self.settings.default_platform,
            delivery_mode=dm,
            upload_to_drive=upload_to_drive,
            drive_folder=drive_folder,
            prompt=prompt,
            confirm_before_generate=(
                self.settings.confirm_before_generate
                if confirm_before_generate is None
                else confirm_before_generate
            ),
            confirm_before_master=(
                self.settings.confirm_before_master
                if confirm_before_master is None
                else confirm_before_master
            ),
            need_lossless_verify=need_lossless_verify,
            need_defringe=need_defringe,
            need_complex_color_or_seam_solve=need_complex_color_or_seam_solve,
            has_backdrop_or_bright_wall=has_backdrop_or_bright_wall,
        )
        self.store.append_log(job.job_id, f"Created job patch_mode={pm.value} engine={ce.value}")
        return job

    def prepare(self, job_id: str) -> JobRecord:
        from patch_hub.core.prep_engine import PrepEngine
        from patch_hub.core.router import SmartRouter

        job = self.store.get_job(job_id)
        try:
            prep_res: PrepResult = PrepEngine.prepare(job, self.settings)
            seg_count = max(1, len(prep_res.segments)) if prep_res.segments else 1
            has_overlap = any(s.overlap_prev_sec > 0 for s in prep_res.segments)

            # Evaluate route preview with updated segment signals
            preview_job = job.model_copy(
                update={
                    "prep_result": prep_res,
                    "media_info": prep_res.media_info,
                    "segment_count": seg_count,
                    "has_overlapping_segments": has_overlap,
                }
            )
            route_dec = SmartRouter.route(preview_job)

            colocated_prep = _colocate_prep_assets(job, prep_res) if job.colocate_output else {}
            if colocated_prep.get("colocated_prep_files"):
                self.store.append_log(
                    job_id,
                    f"Archived {len(colocated_prep['colocated_prep_files'])} prep assets to {colocated_prep['prep_dir']}",
                )
            updated = self.store.transition(
                job_id,
                JobStatus.PREPARED,
                note=f"Prepared {len(prep_res.keyframes)} keyframes, {len(prep_res.segments)} segments; route={route_dec.engine.value}",
                prep_result=prep_res.model_dump(mode="json"),
                media_info=prep_res.media_info,
                segment_count=seg_count,
                has_overlapping_segments=has_overlap,
                resolved_engine=route_dec.engine.value,
                route_reason=route_dec.reason,
            )
            self.store.append_log(job_id, f"Prepared job: {route_dec.reason}")
            return updated
        except Exception as exc:
            self.store.transition(
                job_id,
                JobStatus.FAILED,
                note=f"prepare failed: {exc}",
                error_message=str(exc),
            )
            raise

    def generate(
        self,
        job_id: str,
        *,
        platform: str | None = None,
        model: str | None = None,
        aspect: str | None = None,
        resolution: str | None = None,
        duration: int | str | None = None,
        footage: str | None = None,
        copies: int = 1,
        prompt: str | None = None,
        delivery_mode: DeliveryMode | str | None = None,
        upload_to_drive: bool | None = None,
        drive_folder: str | None = None,
        auto_confirm: bool = False,
        auto_send_to_review: bool = False,
        dry_run: bool = False,
        poll: bool = True,
        timeout_s: float = 900.0,
        module: str | None = None,
        opt: bool | None = None,
        res: float | None = None,
        unlimited: bool | None = None,
        allow_escalation: bool = True,
    ) -> JobRecord:
        job = self.store.get_job(job_id)
        if job.patch_mode == PatchMode.EFFECT_ONLY or job.compose_engine == ComposeEngine.EFFECT_ONLY:
            self.store.append_log(job_id, "Skipping AI generation for effect_only job")
            return job

        if job.status == JobStatus.CREATED:
            job = self.prepare(job_id)

        from patch_hub.core.mv_prompt_spec import ensure_clarity_and_audio_prompt

        eff_platform = (platform or job.target_platform or self.settings.default_platform).strip().lower()
        raw_prompt = prompt if prompt is not None else job.prompt
        eff_prompt = (
            ensure_clarity_and_audio_prompt(raw_prompt)
            if eff_platform in {"flow", "dreamina", "colab", "runninghub", "muses"}
            else raw_prompt
        )
        eff_delivery = (
            DeliveryMode(delivery_mode).value
            if delivery_mode is not None
            else job.delivery_mode.value
        )
        eff_upload = upload_to_drive if upload_to_drive is not None else job.upload_to_drive
        eff_folder = drive_folder if drive_folder is not None else job.drive_folder

        keyframes: list[str] = []
        clean_keyframes: list[str] = []
        seg_videos: list[str] = []
        prep_segments: list[Any] = []
        if job.prep_result is not None:
            keyframes = list(job.prep_result.keyframes or job.prep_result.clean_keyframes or [])
            clean_keyframes = list(job.prep_result.clean_keyframes or [])
            prep_segments = list(job.prep_result.segments or [])
            seg_videos = [s.video_path for s in prep_segments if s.video_path]

        inferred_aspect = aspect
        if not inferred_aspect and job.media_info:
            w = float(job.media_info.get("width") or 0)
            h = float(job.media_info.get("height") or 0)
            if w > 0 and h > 0:
                inferred_aspect = "16:9" if w >= h else "9:16"

        payload = build_huohu_payload(
            platform=eff_platform,
            prompt=eff_prompt,
            keyframes=keyframes,
            clean_keyframes=clean_keyframes,
            segments_videos=seg_videos,
            prep_segments=prep_segments,
            batch_name=f"patchhub_{job.job_id}",
            model=model,
            aspect=inferred_aspect,
            resolution=resolution,
            duration=duration,
            footage=footage,
            copies=copies,
            delivery_mode=eff_delivery,
            upload_to_drive=eff_upload,
            auto_send_to_review=auto_send_to_review,
            drive_folder=eff_folder,
            unlimited=unlimited,
            module=module,
            opt=opt,
            res=res,
            keep_agent=True if job.keep_agent else None,
        )

        job = self.store.update_job(
            job_id,
            target_platform=eff_platform,
            prompt=eff_prompt,
            delivery_mode=eff_delivery,
            upload_to_drive=eff_upload,
            drive_folder=eff_folder,
            huohu_payload=payload,
        )

        if dry_run:
            self.store.append_log(job_id, f"Dry-run validated huohu payload for platform={eff_platform}")
            return job

        cleared, job = self.store.enforce_confirmation_gate(
            job_id,
            "generate",
            auto_confirm=auto_confirm,
        )
        if not cleared:
            self.store.append_log(job_id, "Paused at awaiting_generate_confirm gate")
            return job

        try:
            http_probe = self.huohu.probe_local_http()
            if not http_probe["has_token"] or not http_probe["browser_online"]:
                raise HumanActionRequired(
                    str(http_probe.get("error") or "火狐多账号管理器浏览器离线 (127.0.0.1:19774)"),
                    instructions=(
                        "请先启动本机「火狐多账号管理器」浏览器并登录对应平台账号，"
                        "如出现 Google 登录/2FA/CAPTCHA 请在可见浏览器中完成，完成后点击继续/resume。"
                    ),
                    category="browser_offline",
                    failure_code="browser_offline",
                    raw=http_probe,
                )

            ready_accts = self.huohu.ensure_ready_accounts(eff_platform)
            if eff_platform == "flow" and ready_accts:
                min_need = HuohuClient.estimate_flow_credits(payload)
                numeric_credits = [
                    int(a["credits"])
                    for a in ready_accts
                    if isinstance(a, dict) and isinstance(a.get("credits"), (int, float))
                ]
                if min_need > 0 and numeric_credits and max(numeric_credits) < min_need:
                    raise HumanActionRequired(
                        f"平台 {eff_platform!r} 就绪账号单号最高积分仅 {max(numeric_credits)}，不足以提交单段所需 {min_need} 点任务",
                        instructions="请在火狐浏览器中切换到积分充足的账号，或缩短分段时长（如 720p 3点/秒，免费号最长 10 秒）后重试。",
                        category="insufficient_credits",
                        failure_code="insufficient_credits",
                        raw={"platform": eff_platform, "max_credits": max(numeric_credits), "required_credits": min_need},
                    )
            has_video_ref = job.patch_mode == PatchMode.MV_REFACE or any(
                bool(s.get("videos")) for s in (payload.get("segments") or [])
            )
            if (
                has_video_ref
                and type(self.huohu).__name__ == "HuohuClient"
                and hasattr(self.huohu, "submit_batch_http")
                and http_probe.get("browser_online")
            ):
                submit_resp = self.huohu.submit_batch_http(payload)
            else:
                submit_resp = self.huohu.submit_tasks(payload)
            batch_id = submit_resp.get("batchId")
            task_ids = [str(t) for t in (submit_resp.get("taskIds") or [])]

            job = self.store.update_job(
                job_id,
                huohu_batch_id=str(batch_id) if batch_id else None,
                huohu_task_ids=task_ids,
            )
            self.store.append_log(
                job_id,
                f"Submitted Huohu batch={batch_id} tasks={task_ids}",
            )

            if not (http_probe.get("status_payload") or {}).get("running", True):
                try:
                    self.huohu.manage_tasks("setRunning", running=True)
                    self.store.append_log(
                        job_id,
                        "Huohu queue was not running; triggered manage_tasks(setRunning, running=True)",
                    )
                except Exception as exc:
                    self.store.append_log(
                        job_id,
                        f"Non-fatal note: manage_tasks(setRunning, running=True) failed: {exc}",
                    )

            if not poll:
                return job

            poll_resp = self.huohu.poll_until_complete(
                batch_id=str(batch_id) if batch_id else None,
                task_ids=task_ids or None,
                timeout_s=timeout_s,
            )
            tasks = [t for t in (poll_resp.get("tasks") or []) if isinstance(t, dict)]
            finalized = self._finalize_generation_tasks(job_id, tasks)
            if (
                allow_escalation
                and eff_platform == "flow"
                and finalized.status == JobStatus.FAILED
                and finalized.error_message
            ):
                from patch_hub.core.patch_advisor import expand_roi_rect, is_retryable_rejection

                if is_retryable_rejection(finalized.error_message):
                    lo_s, hi_s = DEFAULT_SUBMISSION_JITTER_SEC
                    planned_s = round(random.uniform(lo_s, hi_s), 2)
                    meta = finalized.media_info or {}
                    mw = int(meta.get("width") or 1920)
                    mh = int(meta.get("height") or 1080)
                    expanded_roi = expand_roi_rect(finalized.roi, 1.18, mw, mh)
                    notes = list(finalized.notes or [])
                    notes.append(
                        f"Tier 2 auto-escalation triggered (err={finalized.error_message[:80]}): "
                        f"keepAgent=True, roi_expand=1.18, backoff={planned_s}s, copies=1"
                    )
                    self.store.append_log(job_id, notes[-1])
                    self.store.transition(
                        job_id,
                        JobStatus.PREPARED,
                        note="Reset to PREPARED for single Tier 2 escalated retry",
                        keep_agent=True,
                        roi=expanded_roi.model_dump(mode="json") if expanded_roi is not None else None,
                        error_message=None,
                        notes=notes,
                    )
                    human_submission_delay(planned_s, planned_s, sleep_fn=time.sleep)
                    return self.generate(
                        job_id,
                        platform=eff_platform,
                        model=model,
                        aspect=aspect,
                        resolution=resolution,
                        duration=duration,
                        footage=footage,
                        copies=1,
                        prompt=eff_prompt,
                        delivery_mode=eff_delivery,
                        upload_to_drive=eff_upload,
                        drive_folder=eff_folder,
                        auto_confirm=True,
                        auto_send_to_review=auto_send_to_review,
                        dry_run=False,
                        poll=poll,
                        timeout_s=timeout_s,
                        module=module,
                        opt=opt,
                        res=res,
                        unlimited=unlimited,
                        allow_escalation=False,
                    )
            return finalized

        except HumanActionRequired as exc:
            self.store.append_log(job_id, f"paused_human_action: {exc.reason}")
            return self.store.pause_for_human_action(
                job_id,
                reason=exc.reason,
                instructions=exc.instructions,
            )
        except Exception as exc:
            self.store.append_log(job_id, f"generate failed: {exc}")
            self.store.transition(
                job_id,
                JobStatus.FAILED,
                note=f"generate failed: {exc}",
                error_message=str(exc),
            )
            raise

    def _finalize_generation_tasks(self, job_id: str, tasks: list[dict[str, Any]]) -> JobRecord:
        job = self.store.get_job(job_id)
        failed = [
            t
            for t in tasks
            if str(t.get("status") or "").lower() == "failed"
        ]
        done = [
            t
            for t in tasks
            if str(t.get("status") or "").lower() in {"done", "completed"}
        ]
        if failed and not done:
            err_msg = "; ".join(
                str(t.get("error") or t.get("failReason") or "Task failed")
                for t in failed
            )
            return self.store.transition(
                job_id,
                JobStatus.FAILED,
                note=f"Huohu generation failed: {err_msg}",
                error_message=err_msg,
            )

        synced = sync_job_cloud_fields(job, tasks)
        if (
            synced.delivery_mode in {DeliveryMode.CLOUD, DeliveryMode.BOTH}
            and synced.huohu_batch_id
            and not synced.drive_view_url
        ):
            try:
                trigger_drive_upload(
                    self.huohu,
                    batch_id=synced.huohu_batch_id,
                    drive_folder=synced.drive_folder,
                )
            except Exception as exc:
                synced.notes.append(f"uploadDrive trigger note: {exc}")

        if synced.colocate_output and synced.patch_files:
            try:
                _colocate_zb_patches(synced)
            except Exception as exc:
                synced.notes.append(f"colocate patches note: {exc}")

        return self.store.transition(
            job_id,
            JobStatus.DOWNLOADED,
            note=f"Huohu completed {len(done)}/{len(tasks)} task(s)",
            human_action_reason=None,
            human_action_instructions=None,
            patch_files=synced.patch_files,
            cloud_sync=synced.cloud_sync,
            drive_status=synced.drive_status,
            drive_view_url=synced.drive_view_url,
            drive_download_url=synced.drive_download_url,
            drive_folder_url=synced.drive_folder_url,
            cloud_video_url=synced.cloud_video_url,
        )

    def compose(
        self,
        job_id: str,
        *,
        compose_engine: ComposeEngine | str | None = None,
        face_mode: Literal["auto", "jaw", "mouth"] | None = None,
        sam_model: Literal["tiny", "base-plus"] | None = None,
        defringe: bool | None = None,
        target_res: Literal["4k", "native", "1080p", "8k"] = "native",
        codec: Literal["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"] = "lossless",
        preview_only: bool = False,
        auto_confirm: bool = False,
    ) -> JobRecord:
        from patch_hub.core.compose_engine import ComposeEngineRunner
        from patch_hub.core.effect_engine import EffectEngine
        from patch_hub.core.router import SmartRouter

        job = self.store.get_job(job_id)
        if job.status == JobStatus.CREATED:
            job = self.prepare(job_id)

        updates: dict[str, Any] = {}
        if compose_engine is not None:
            updates["compose_engine"] = ComposeEngine(compose_engine).value
        if face_mode is not None:
            updates["face_mode"] = face_mode
        if sam_model is not None:
            updates["sam_model"] = sam_model
        if defringe is not None:
            updates["need_defringe"] = defringe
        if updates:
            job = self.store.update_job(job_id, **updates)

        route_dec = SmartRouter.route(job)
        job = self.store.update_job(
            job_id,
            resolved_engine=route_dec.engine.value,
            route_reason=route_dec.reason,
        )

        eff_face = face_mode or job.face_mode
        eff_sam = sam_model or job.sam_model
        eff_defringe = job.need_defringe if defringe is None else defringe

        def _run_engine(current_job: JobRecord, *, is_preview: bool) -> ComposeResult:
            if route_dec.engine == ComposeEngine.EFFECT_ONLY:
                return EffectEngine.run(current_job, self.settings, preview_only=is_preview)
            return ComposeEngineRunner.compose(
                current_job,
                self.settings,
                preview_only=is_preview,
                face_mode=eff_face,
                sam_model=eff_sam,
                defringe=eff_defringe,
                target_res=target_res,
                codec=codec,
            )

        try:
            if preview_only:
                if job.status not in {
                    JobStatus.COMPOSING,
                    JobStatus.AWAITING_PREVIEW_CONFIRM,
                    JobStatus.MASTERING,
                }:
                    job = self.store.transition(
                        job_id,
                        JobStatus.COMPOSING,
                        note=f"Preview composing via {route_dec.engine.value} ({route_dec.reason})",
                    )
                preview_res = _run_engine(job, is_preview=True)
                job = self.store.update_job(
                    job_id,
                    compose_result=preview_res.model_dump(mode="json"),
                )
                if (
                    job.status == JobStatus.COMPOSING
                    and job.confirm_before_master
                    and not job.master_confirmed
                ):
                    cleared, gated_job = self.store.enforce_confirmation_gate(
                        job_id,
                        "master",
                        auto_confirm=False,
                    )
                    if not cleared:
                        self.store.append_log(job_id, "Paused at awaiting_preview_confirm gate")
                        return gated_job
                    job = gated_job
                self.store.append_log(job_id, f"Preview rendered via {preview_res.engine_used}")
                return job

            # If already confirmed and sitting in MASTERING (e.g., resumed from confirm()), run master directly.
            if job.status == JobStatus.MASTERING:
                res = _run_engine(job, is_preview=False)
                if job.colocate_output and res.output_path:
                    co = _colocate_zb_deliverable(
                        job,
                        res.output_path,
                        target_res=target_res,
                        repaired_map=_repaired_map_from_metrics(res.metrics),
                    )
                    res.metrics.update(co)
                return self.store.transition(
                    job_id,
                    JobStatus.DONE,
                    note=f"Master composed via {res.engine_used}",
                    compose_result=res.model_dump(mode="json"),
                )

            if job.status == JobStatus.AWAITING_PREVIEW_CONFIRM:
                cleared, job = self.store.enforce_confirmation_gate(
                    job_id,
                    "master",
                    auto_confirm=auto_confirm or (not job.confirm_before_master) or job.master_confirmed,
                )
                if not cleared:
                    return job
            else:
                if job.status != JobStatus.COMPOSING:
                    job = self.store.transition(
                        job_id,
                        JobStatus.COMPOSING,
                        note=f"Composing via {route_dec.engine.value} ({route_dec.reason})",
                    )

                if job.confirm_before_master and not job.master_confirmed and not auto_confirm:
                    preview_res = _run_engine(job, is_preview=True)
                    self.store.update_job(
                        job_id,
                        compose_result=preview_res.model_dump(mode="json"),
                    )
                    cleared, gated_job = self.store.enforce_confirmation_gate(
                        job_id,
                        "master",
                        auto_confirm=False,
                    )
                    if not cleared:
                        self.store.append_log(job_id, "Paused at awaiting_preview_confirm gate")
                        return gated_job
                    job = gated_job
                else:
                    cleared, job = self.store.enforce_confirmation_gate(
                        job_id,
                        "master",
                        auto_confirm=auto_confirm or (not job.confirm_before_master) or job.master_confirmed,
                    )
                    if not cleared:
                        return job

            final_res = _run_engine(job, is_preview=False)
            if job.colocate_output and final_res.output_path:
                co = _colocate_zb_deliverable(
                    job,
                    final_res.output_path,
                    target_res=target_res,
                    repaired_map=_repaired_map_from_metrics(final_res.metrics),
                )
                final_res.metrics.update(co)
            return self.store.transition(
                job_id,
                JobStatus.DONE,
                note=f"Master composed via {final_res.engine_used}",
                compose_result=final_res.model_dump(mode="json"),
            )
        except Exception as exc:
            self.store.append_log(job_id, f"compose failed: {exc}")
            self.store.transition(
                job_id,
                JobStatus.FAILED,
                note=f"compose failed: {exc}",
                error_message=str(exc),
            )
            raise

    def confirm(
        self,
        job_id: str,
        stage: Literal["generate", "master"],
        *,
        approved: bool = True,
        note: str = "",
        auto_continue: bool = True,
    ) -> JobRecord:
        job = self.store.confirm_stage(job_id, stage, approved=approved, note=note)
        if not approved or not auto_continue:
            return job
        if stage == "generate":
            return self.generate(job_id, auto_confirm=True)
        if stage == "master":
            return self.compose(job_id, preview_only=False, auto_confirm=True)
        return job

    def resume(
        self,
        job_id: str,
        *,
        action: Literal["retry", "poll"] = "retry",
        note: str = "",
    ) -> JobRecord:
        job = self.store.resume_from_human_action(job_id, note=note)
        if action == "poll" and job.huohu_batch_id:
            try:
                poll_resp = self.huohu.poll_until_complete(
                    batch_id=job.huohu_batch_id,
                    task_ids=job.huohu_task_ids or None,
                )
                tasks = [t for t in (poll_resp.get("tasks") or []) if isinstance(t, dict)]
                return self._finalize_generation_tasks(job_id, tasks)
            except HumanActionRequired as exc:
                return self.store.pause_for_human_action(
                    job_id,
                    reason=exc.reason,
                    instructions=exc.instructions,
                )
        if job.status in {JobStatus.PREPARED, JobStatus.GENERATING}:
            return self.generate(job_id, auto_confirm=True)
        return job

    def verify(self, job_id: str) -> JobRecord:
        from patch_hub.core.compose_engine import ComposeEngineRunner

        job = self.store.get_job(job_id)
        res: VerifyResult = ComposeEngineRunner.verify(job, self.settings)
        updated = self.store.update_job(
            job_id,
            verify_result=res.model_dump(mode="json"),
        )
        self.store.append_log(
            job_id,
            f"Verified ({res.verifier}): ok={res.ok} report={res.report_path}",
        )
        return updated
