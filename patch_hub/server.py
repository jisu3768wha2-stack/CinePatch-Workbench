"""FastAPI backend server and static Web UI host for PatchHub."""

from __future__ import annotations

import asyncio
import base64
import hmac
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from patch_hub import __version__
from patch_hub.bootstrap import PATCHHUB_ROOT, bootstrap
from patch_hub.config import Settings, load_settings
from patch_hub.integrations.cloud_sync import (
    get_cloud_status,
    transfer_assets_r2,
    trigger_drive_upload,
)
from patch_hub.integrations.kdbx_vault import inspect_kdbx, reconcile_kdbx_accounts
from patch_hub.models import (
    ComposeEngine,
    DeliveryMode,
    EffectType,
    JobStatus,
    PatchMode,
    RoiKeyframe,
    RoiRect,
    SmartSegOptions,
)
from patch_hub.pipeline import PatchPipeline
from patch_hub.security import KdbxRateLimiter, redact_secrets, validate_safe_kdbx_path, validate_safe_media_path
from patch_hub.state import InvalidTransitionError, JobStore
from patch_hub.updater import UpdateManager

bootstrap()


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_path: str
    donor_path: str | None = None
    backdrop_ref: str | None = None
    reference_image_path: str | None = None
    audio_source_path: str | None = None
    shot_label: str | None = None
    colocate_output: bool = True
    auto_interpolate_patches: bool = True
    patch_subdir_name: str = "补丁"
    fps_24_decimate: bool = False
    keep_agent: bool = False
    patch_mode: PatchMode = PatchMode.GREEN_FACE
    compose_engine: ComposeEngine = ComposeEngine.AUTO
    effect_type: EffectType | None = None
    roi: RoiRect | None = None
    roi_keyframes: list[RoiKeyframe] = Field(default_factory=list)
    smart_seg: SmartSegOptions | None = None
    box_color: list[int] | None = None
    blur_sigma: float = Field(default=7.0, ge=0.0)
    feather_px: float = Field(default=18.0, ge=0.0)
    enable_depth: bool | None = None
    face_mode: Literal["auto", "jaw", "mouth"] = "auto"
    sam_model: Literal["tiny", "base-plus"] = "tiny"
    target_platform: str = "flow"
    delivery_mode: DeliveryMode = DeliveryMode.BOTH
    upload_to_drive: bool | None = None
    drive_folder: str | None = None
    prompt: str = ""
    confirm_before_generate: bool = True
    confirm_before_master: bool = True
    need_lossless_verify: bool = True
    need_defringe: bool = True
    need_complex_color_or_seam_solve: bool = False
    has_backdrop_or_bright_wall: bool = False


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: str | None = None
    model: str | None = None
    aspect: str | None = None
    resolution: str | None = None
    duration: int | str | None = None
    footage: str | None = None
    copies: int = Field(default=1, ge=1, le=5)
    prompt: str | None = None
    delivery_mode: DeliveryMode | None = None
    upload_to_drive: bool | None = None
    drive_folder: str | None = None
    auto_confirm: bool = False
    auto_send_to_review: bool = False
    dry_run: bool = False
    poll: bool = True
    module: str | None = None
    opt: bool | None = None
    res: float | None = None
    unlimited: bool | None = None


class ComposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compose_engine: ComposeEngine | None = None
    face_mode: Literal["auto", "jaw", "mouth"] | None = None
    sam_model: Literal["tiny", "base-plus"] | None = None
    defringe: bool | None = None
    target_res: Literal["4k", "native", "1080p", "8k"] = "4k"
    codec: Literal["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"] = "main10-hq"
    preview_only: bool = False
    auto_confirm: bool = False


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Literal["generate", "master"]
    approved: bool = True
    note: str = ""
    auto_continue: bool = True


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["retry", "poll"] = "retry"
    note: str = ""


class KdbxInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kdbx_path: str | None = None
    master_password: str
    reconcile_platform: str | None = None


class ProbeFrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


class DiagnoseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_path: str
    roi: RoiRect | None = None
    prompt: str = ""
    audio_source_path: str | None = None
    reference_image_path: str | None = None


class PickFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["video", "image", "kdbx"] = "video"


class RunAllRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_res: Literal["4k", "native", "1080p", "8k"] = "4k"
    codec: Literal["auto", "main10-hq", "main10-cq", "prores-hq", "lossless"] = "main10-hq"
    auto_confirm: bool = False


class DriveUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drive_folder: str | None = None


class UpdateConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    update_repo: str | None = None
    update_manifest_url: str | None = None
    update_check_enabled: bool | None = None


class UpdateSkipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str


def _safe_detail(exc: Exception) -> str:
    return redact_secrets(str(exc))


def _extract_host_name(raw_host: str) -> str:
    """Extract normalized lowercase hostname from an HTTP Host header, rejecting malformed values."""
    host = (raw_host or "").strip().lower()
    if not host or any(ch in host for ch in " \t/@\\?"):
        return ""
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return ""
        rest = host[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return ""
        return host[: end + 1]
    if ":" in host:
        name, port = host.rsplit(":", 1)
        if not port.isdigit() or ":" in name:
            return ""
        return name
    return host


def _mask_email(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or "@" not in s:
        return s
    local, dom = s.split("@", 1)
    if len(local) <= 2:
        return f"{local[:1]}***@{dom}"
    return f"{local[:2]}***@{dom}"


def _decode_b64_utf8(raw_b64: str) -> str | None:
    cleaned = (raw_b64 or "").strip()
    if not cleaned:
        return None
    try:
        return base64.b64decode(cleaned).decode("utf-8").strip() or None
    except Exception:
        return None


def _open_native_file_dialog(kind: str) -> str | None:
    """Open OS-native file picker dialog on Windows (PowerShell STA) or macOS (osascript)."""
    if sys.platform == "win32":
        filters = {
            "video": "Video Files (*.mp4;*.mov;*.mkv;*.avi;*.webm;*.mxf)|*.mp4;*.mov;*.mkv;*.avi;*.webm;*.mxf|All Files (*.*)|*.*",
            "image": "Image Files (*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff)|*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff|All Files (*.*)|*.*",
            "kdbx": "KeePass Vault (*.kdbx)|*.kdbx|All Files (*.*)|*.*",
        }
        flt = filters.get(kind, filters["video"])
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            f"$d.Filter = '{flt}'; "
            "$d.RestoreDirectory = $true; "
            "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
            "[Console]::Out.Write([Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($d.FileName))) "
            "}"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Sta", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="replace",
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return _decode_b64_utf8(proc.stdout)
    if sys.platform == "darwin":
        types_map = {
            "video": '{"public.movie", "mp4", "mov", "mkv", "webm"}',
            "image": '{"public.image", "png", "jpg", "jpeg", "webp"}',
            "kdbx": '{"kdbx"}',
        }
        osa = f'POSIX path of (choose file of type {types_map.get(kind, types_map["video"])})'
        proc = subprocess.run(
            ["osascript", "-e", osa],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return None
        return (proc.stdout or "").strip() or None
    return None


def _probe_first_frame(video_path: str) -> dict[str, Any]:
    p = Path(video_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")

    info: dict[str, Any] = {}
    png_bytes: bytes | None = None

    try:
        from core.media_probe import probe_media  # type: ignore

        info = probe_media(p)
    except Exception:
        info = {}

    import av
    import cv2
    import numpy as np

    with av.open(str(p)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {p}")
        vstream = container.streams.video[0]
        if not info:
            rate = float(vstream.average_rate or vstream.guessed_rate or 24.0)
            info = {
                "width": int(vstream.width or 0),
                "height": int(vstream.height or 0),
                "fps": rate,
                "frames": int(vstream.frames or 0),
                "duration_s": float(container.duration / 1_000_000.0) if container.duration else 0.0,
            }
        for frame in container.decode(vstream):
            bgr = frame.to_ndarray(format="bgr24")
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                png_bytes = np.asarray(buf).tobytes()
            break

    if png_bytes is None:
        raise ValueError(f"Could not decode first frame of {p}")

    return {
        "media_info": info,
        "image_data_url": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
    }


def _load_or_create_session_token(cfg: Settings) -> str:
    """Persist web session token inside cache_dir so browser tabs survive hot restarts."""
    token_file = cfg.resolved_cache_dir / ".web_session_token"
    try:
        if token_file.is_file():
            existing = token_file.read_text(encoding="utf-8").strip()
            if len(existing) >= 32:
                return existing
    except OSError:
        pass
    tok = secrets.token_urlsafe(32)
    try:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(tok, encoding="utf-8")
        try:
            os.chmod(token_file, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    return tok


def create_app(
    settings: Settings | None = None,
    pipeline: PatchPipeline | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    store = JobStore(settings=cfg)
    pipe = pipeline or PatchPipeline(settings=cfg, store=store)

    app = FastAPI(title="CinePatchWorkbench API", version=__version__)
    app.state.settings = cfg
    app.state.pipeline = pipe
    app.state.session_token = _load_or_create_session_token(cfg)
    app.state.kdbx_limiter = KdbxRateLimiter(max_failures=5, window_sec=60.0)
    app.state.updater = UpdateManager(settings=cfg)

    allowed_origins = list(
        dict.fromkeys(
            [
                f"http://127.0.0.1:{cfg.web_port}",
                f"http://localhost:{cfg.web_port}",
                f"http://{cfg.web_host}:{cfg.web_port}",
            ]
        )
    )
    allowed_origin_set = set(allowed_origins) | {"http://testserver"}
    allowed_host_set = {
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
        cfg.web_host.strip().lower(),
        "testserver",
    }

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-PatchHub-Token"],
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        host_name = _extract_host_name(request.headers.get("host") or "")
        if not host_name or host_name not in allowed_host_set:
            return JSONResponse({"detail": "Disallowed Host header"}, status_code=403)

        sfs = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sfs == "cross-site" and (
            request.url.path.startswith("/api/") or request.method in {"POST", "PUT", "PATCH", "DELETE"}
        ):
            return JSONResponse({"detail": "Cross-site request blocked"}, status_code=403)

        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = (request.headers.get("origin") or "").strip()
            referer = (request.headers.get("referer") or "").strip()
            tok = (request.headers.get("x-patchhub-token") or "").strip()
            has_sec_fetch = any(k.lower().startswith("sec-fetch-") for k in request.headers.keys())
            disable_auth = os.environ.get("PATCHHUB_DISABLE_AUTH") == "1"
            require_token_env = os.environ.get("PATCHHUB_REQUIRE_TOKEN") == "1"
            is_api_path = request.url.path.startswith("/api/")

            if origin:
                if origin.lower() == "null" or origin not in allowed_origin_set:
                    return JSONResponse({"detail": f"Disallowed Origin: {origin}"}, status_code=403)
                if not disable_auth and not hmac.compare_digest(tok, app.state.session_token):
                    return JSONResponse({"detail": "Missing or invalid X-PatchHub-Token"}, status_code=403)
            elif not disable_auth and (
                referer
                or has_sec_fetch
                or (is_api_path and (host_name != "testserver" or require_token_env))
            ):
                if not hmac.compare_digest(tok, app.state.session_token):
                    return JSONResponse({"detail": "Missing or invalid X-PatchHub-Token"}, status_code=403)

        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store, max-age=0")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'",
        )
        return response

    web_dir = PATCHHUB_ROOT / "web"
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        idx = web_dir / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>CinePatchWorkbench</h1><p>Web UI not found.</p>", status_code=404)
        html = idx.read_text(encoding="utf-8")
        meta_tag = f'<meta name="patchhub-token" content="{app.state.session_token}" />'
        if "</head>" in html:
            html = html.replace("</head>", f"  {meta_tag}\n</head>", 1)
        else:
            html = meta_tag + html
        return HTMLResponse(html)

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "service": "CinePatchWorkbench",
            "architecture": "unified-single-engine",
        }

    @app.get("/api/update/status")
    async def api_update_status() -> dict[str, Any]:
        return app.state.updater.get_status()

    @app.get("/api/update/check")
    async def api_update_check(force: bool = False) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(app.state.updater.check_for_updates, force=bool(force))
        except Exception as exc:
            return {
                "ok": False,
                "current_version": __version__,
                "has_update": False,
                "error": _safe_detail(exc),
            }

    @app.post("/api/update/config")
    async def api_update_config(body: UpdateConfigRequest) -> dict[str, Any]:
        try:
            saved = await asyncio.to_thread(
                app.state.updater.save_source_config,
                update_repo=body.update_repo,
                update_manifest_url=body.update_manifest_url,
                update_check_enabled=body.update_check_enabled,
            )
            return {"ok": True, "config": saved}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/update/skip")
    async def api_update_skip(body: UpdateSkipRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(app.state.updater.skip_version, body.version)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/update/download")
    async def api_update_download() -> dict[str, Any]:
        try:
            st = await asyncio.to_thread(app.state.updater.start_download)
            return {"ok": True, "download": st}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/update/apply")
    async def api_update_apply() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(app.state.updater.apply_downloaded_update)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=_safe_detail(exc)) from exc

    @app.get("/api/compliance")
    async def api_compliance() -> dict[str, Any]:
        from scripts.audit_compliance import run_compliance_audit

        # Strictly read-only on HTTP GET (prevents cross-site/CSRF disk mutation)
        return await asyncio.to_thread(
            run_compliance_audit,
            PATCHHUB_ROOT,
            write_sbom=False,
        )

    @app.get("/api/doctor")
    async def api_doctor() -> dict[str, Any]:
        raw = await asyncio.to_thread(pipe.doctor)
        data = dict(raw) if isinstance(raw, dict) else {"ok": False}
        data.setdefault("version", __version__)
        data.setdefault("architecture", "unified-single-engine")
        huo = data.get("huohu") if isinstance(data.get("huohu"), dict) else {}
        fp = data.get("flowpatch") if isinstance(data.get("flowpatch"), dict) else {}
        deps_present = (PATCHHUB_ROOT / ".deps").is_dir()
        yunet_path = PATCHHUB_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
        yunet_status = fp.get("yunet") or data.get("yunet") or {}
        yunet_ready = bool(
            (isinstance(yunet_status, dict) and yunet_status.get("ok"))
            or (isinstance(yunet_status, dict) and yunet_status.get("status") == "ok")
            or yunet_path.is_file()
        )
        huo_status = huo.get("status") if isinstance(huo.get("status"), dict) else {}
        transport = str(
            huo.get("transport")
            or (
                "direct_http"
                if (
                    huo.get("direct_http_ready")
                    or huo.get("http_direct")
                    or (huo.get("browser_online") and huo.get("has_token"))
                )
                else ("mcp_fallback" if huo.get("browser_online") else "offline")
            )
        )
        ext_ver = (
            huo.get("extension_version")
            or huo_status.get("version")
            or data.get("extension_version")
            or "2.0.0"
        )
        data["engine_summary"] = {
            "single_runtime": not deps_present,
            "models_unified": (PATCHHUB_ROOT / "models").is_dir(),
            "yunet_ready": yunet_ready,
            "sam2_ready": (
                (fp.get("sam2_1") or {}).get("tiny", {}).get("status") == "ok"
                if isinstance(fp.get("sam2_1"), dict)
                else False
            ),
            "huohu_online": bool(huo.get("browser_online")),
            "huohu_transport": transport,
            "extension_version": str(ext_ver),
        }
        return data

    @app.post("/api/jobs/diagnose")
    async def api_diagnose_job(body: DiagnoseRequest) -> dict[str, Any]:
        try:
            safe_master = validate_safe_media_path(body.master_path)
            safe_audio = validate_safe_media_path(body.audio_source_path) if body.audio_source_path else None
            safe_ref = validate_safe_media_path(body.reference_image_path) if body.reference_image_path else None
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

        diagnose_fn = getattr(pipe, "diagnose_shot", None)
        if not callable(diagnose_fn):
            raise HTTPException(
                status_code=503,
                detail="Unified engine diagnose_shot is not available in this build.",
            )
        try:
            res = await asyncio.to_thread(
                diagnose_fn,
                str(safe_master),
                roi=body.roi,
                prompt=body.prompt,
                audio_source_path=str(safe_audio) if safe_audio else None,
                reference_image_path=str(safe_ref) if safe_ref else None,
            )
            if hasattr(res, "model_dump"):
                return res.model_dump(mode="json")
            if isinstance(res, dict):
                return res
            return {"ok": True, "diagnosis": str(res)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.get("/api/browser/info")
    async def api_browser_info() -> dict[str, Any]:
        from patch_hub.integrations.browser_launcher import resolve_browser_info

        return await asyncio.to_thread(resolve_browser_info, cfg)

    @app.post("/api/browser/open")
    async def api_browser_open() -> dict[str, Any]:
        from patch_hub.integrations.browser_launcher import launch_bundled_browser

        try:
            return await asyncio.to_thread(launch_bundled_browser, cfg)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=_safe_detail(exc)) from exc

    @app.post("/api/probe-frame")
    async def api_probe_frame(body: ProbeFrameRequest) -> dict[str, Any]:
        try:
            safe_path = validate_safe_media_path(body.path)
            return await asyncio.to_thread(_probe_first_frame, str(safe_path))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/pick-file")
    async def api_pick_file(body: PickFileRequest) -> dict[str, Any]:
        try:
            selected = await asyncio.to_thread(_open_native_file_dialog, body.kind)
            if not selected:
                return {"ok": False, "cancelled": True, "path": None}
            return {"ok": True, "cancelled": False, "path": selected}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=_safe_detail(exc)) from exc

    @app.get("/api/cloud/status")
    async def api_cloud_status() -> dict[str, Any]:
        return await asyncio.to_thread(get_cloud_status, pipe.huohu)

    @app.get("/api/accounts")
    async def api_accounts(platform: str = "flow") -> dict[str, Any]:
        try:
            raw = await asyncio.to_thread(pipe.huohu.list_accounts, platform, False)
            items = raw.get(platform) or raw.get("accounts") or raw.get("items") or []
            if isinstance(items, dict):
                items = items.get(platform) or []
            safe_list: list[dict[str, Any]] = []
            total_credits = 0
            for acct in items if isinstance(items, list) else []:
                if not isinstance(acct, dict):
                    continue
                credits = acct.get("credits")
                if isinstance(credits, (int, float)):
                    total_credits += int(credits)
                safe_list.append(
                    {
                        "id": acct.get("id"),
                        "name": acct.get("name"),
                        "email_masked": _mask_email(str(acct.get("email") or "")),
                        "enabled": bool(acct.get("enabled", True)),
                        "ready": bool(pipe.huohu._account_is_ready(acct)),
                        "status": acct.get("status") or "",
                        "credits": credits,
                        "busy": bool(acct.get("busy", False)),
                    }
                )
            return {
                "ok": True,
                "online": True,
                "platform": platform,
                "total_credits": total_credits,
                "accounts": safe_list,
            }
        except Exception as exc:
            return {
                "ok": False,
                "online": False,
                "platform": platform,
                "total_credits": 0,
                "accounts": [],
                "error": redact_secrets(str(exc)),
            }

    @app.get("/api/jobs")
    async def api_list_jobs() -> dict[str, Any]:
        jobs = await asyncio.to_thread(pipe.store.list_jobs)
        return {"jobs": [j.model_dump(mode="json") for j in jobs]}

    @app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str) -> dict[str, Any]:
        try:
            job = await asyncio.to_thread(pipe.store.get_job, job_id)
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs")
    async def api_create_job(body: CreateJobRequest) -> dict[str, Any]:
        try:
            validate_safe_media_path(body.master_path)
            for opt_path in (body.donor_path, body.backdrop_ref, body.reference_image_path, body.audio_source_path):
                if opt_path:
                    validate_safe_media_path(opt_path)
            job = await asyncio.to_thread(
                pipe.create_job,
                **body.model_dump(),
            )
            return job.model_dump(mode="json")
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/prepare")
    async def api_prepare_job(job_id: str) -> dict[str, Any]:
        try:
            job = await asyncio.to_thread(pipe.prepare, job_id)
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/generate")
    async def api_generate_job(
        job_id: str,
        body: GenerateRequest | None = None,
    ) -> dict[str, Any]:
        req = body or GenerateRequest()
        try:
            job = await asyncio.to_thread(
                pipe.generate,
                job_id,
                **req.model_dump(),
            )
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/compose")
    async def api_compose_job(
        job_id: str,
        body: ComposeRequest | None = None,
    ) -> dict[str, Any]:
        req = body or ComposeRequest()
        try:
            job = await asyncio.to_thread(
                pipe.compose,
                job_id,
                **req.model_dump(),
            )
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/confirm")
    async def api_confirm_job(job_id: str, body: ConfirmRequest) -> dict[str, Any]:
        try:
            job = await asyncio.to_thread(
                pipe.confirm,
                job_id,
                body.stage,
                approved=body.approved,
                note=body.note,
                auto_continue=body.auto_continue,
            )
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/resume")
    async def api_resume_job(
        job_id: str,
        body: ResumeRequest | None = None,
    ) -> dict[str, Any]:
        req = body or ResumeRequest()
        try:
            job = await asyncio.to_thread(
                pipe.resume,
                job_id,
                action=req.action,
                note=req.note,
            )
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/check-patches")
    async def api_check_patches(job_id: str) -> dict[str, Any]:
        fn = getattr(pipe, "check_and_repair_patches", None)
        if not callable(fn):
            raise HTTPException(
                status_code=503,
                detail="Patch frame guard (check_and_repair_patches) is not available in this build.",
            )
        try:
            report = await asyncio.to_thread(fn, job_id)
            if hasattr(report, "model_dump"):
                return report.model_dump(mode="json")
            if isinstance(report, dict):
                return report
            return {"ok": True, "report": str(report)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=_safe_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.post("/api/jobs/{job_id}/verify")
    async def api_verify_job(job_id: str) -> dict[str, Any]:
        try:
            job = await asyncio.to_thread(pipe.verify, job_id)
            return job.model_dump(mode="json")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

    @app.get("/api/jobs/{job_id}/media/{kind}/{filename}")
    async def api_get_job_media(job_id: str, kind: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        try:
            dirs = pipe.store.job_dirs(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

        allowed_kinds = {"prep", "keyframes", "segments", "generated", "preview", "output"}
        if kind not in allowed_kinds:
            raise HTTPException(status_code=404, detail=f"Unsupported media kind: {kind}")

        raw_root = dirs["root"]
        raw_base = dirs[kind]
        raw_target = raw_base / filename

        if raw_root.is_symlink() or raw_base.is_symlink() or raw_target.is_symlink():
            raise HTTPException(status_code=403, detail="Symlink media access blocked")

        cur = raw_target
        while cur != raw_root:
            if cur.is_symlink():
                raise HTTPException(status_code=403, detail="Symlink media access blocked")
            parent = cur.parent
            if parent == cur:
                break
            cur = parent

        job_root = raw_root.resolve()
        base_dir = raw_base.resolve()
        target = raw_target.resolve()

        if not target.is_relative_to(base_dir) or not target.is_relative_to(job_root):
            raise HTTPException(status_code=403, detail="Path traversal blocked")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")

        return FileResponse(path=str(target))

    @app.post("/api/jobs/{job_id}/run-all")
    async def api_run_all_job(
        job_id: str,
        body: RunAllRequest | None = None,
    ) -> dict[str, Any]:
        req = body or RunAllRequest()
        try:
            job = await asyncio.to_thread(pipe.store.get_job, job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc

        def _worker() -> None:
            try:
                cur = pipe.store.get_job(job_id)
                if cur.status == JobStatus.CREATED:
                    cur = pipe.prepare(job_id)
                is_eff = (
                    cur.patch_mode == PatchMode.EFFECT_ONLY
                    or cur.compose_engine == ComposeEngine.EFFECT_ONLY
                )
                if not is_eff and cur.status == JobStatus.PREPARED:
                    cur = pipe.generate(job_id, auto_confirm=req.auto_confirm)
                    if cur.status in (
                        JobStatus.AWAITING_GENERATE_CONFIRM,
                        JobStatus.PAUSED_HUMAN_ACTION,
                        JobStatus.FAILED,
                    ):
                        return
                cur = pipe.compose(
                    job_id,
                    target_res=req.target_res,
                    codec=req.codec,
                    preview_only=False,
                    auto_confirm=req.auto_confirm,
                )
                if cur.status in (JobStatus.DONE, JobStatus.MASTERING, JobStatus.COMPOSING):
                    pipe.verify(job_id)
            except Exception as exc:
                safe_err = redact_secrets(str(exc))
                try:
                    pipe.store.append_log(job_id, f"run-all failed: {safe_err}")
                    latest = pipe.store.get_job(job_id)
                    if latest.status not in {JobStatus.FAILED, JobStatus.PAUSED_HUMAN_ACTION, JobStatus.DONE}:
                        pipe.store.transition(
                            job_id,
                            JobStatus.FAILED,
                            note=f"run-all failed: {safe_err}",
                            error_message=safe_err,
                        )
                except Exception:
                    pass

        threading.Thread(target=_worker, name=f"patchhub-runall-{job_id}", daemon=True).start()
        return {"ok": True, "started": True, "job": job.model_dump(mode="json")}

    @app.get("/api/jobs/{job_id}/logs")
    async def api_get_job_logs(job_id: str, lines: int = 120) -> dict[str, Any]:
        try:
            dirs = pipe.store.job_dirs(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
        log_path = dirs["logs"] / "job.log"
        if not log_path.is_file():
            return {"ok": True, "job_id": job_id, "lines": []}
        limit = max(1, min(500, int(lines)))
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = [redact_secrets(ln) for ln in raw_lines[-limit:]]
        return {"ok": True, "job_id": job_id, "lines": tail}

    @app.post("/api/jobs/{job_id}/open-folder")
    async def api_open_job_folder(job_id: str) -> dict[str, Any]:
        try:
            dirs = pipe.store.job_dirs(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
        out_dir = dirs["output"]
        target = out_dir if (out_dir.is_dir() and any(out_dir.iterdir())) else dirs["root"]
        if not target.is_dir():
            raise HTTPException(status_code=404, detail="Job folder not found")
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", str(target)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {"ok": True, "opened": str(target)}

    @app.post("/api/jobs/{job_id}/cloud/upload-drive")
    async def api_job_upload_drive(
        job_id: str,
        body: DriveUploadRequest | None = None,
    ) -> dict[str, Any]:
        req = body or DriveUploadRequest()
        try:
            job = await asyncio.to_thread(pipe.store.get_job, job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        if not job.huohu_batch_id:
            raise HTTPException(status_code=400, detail="该任务没有关联的 Huohu 批次 ID，无法触发 Drive 上传")
        try:
            res = await asyncio.to_thread(
                trigger_drive_upload,
                pipe.huohu,
                batch_id=job.huohu_batch_id,
                drive_folder=req.drive_folder or job.drive_folder,
            )
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc

    @app.post("/api/jobs/{job_id}/cloud/transfer-r2")
    async def api_job_transfer_r2(job_id: str) -> dict[str, Any]:
        try:
            job = await asyncio.to_thread(pipe.store.get_job, job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        mp4_cand = None
        if job.compose_result:
            mp4_cand = (job.compose_result.metrics or {}).get("output_mp4") or job.compose_result.output_path
        if not mp4_cand or not Path(str(mp4_cand)).is_file():
            raise HTTPException(status_code=404, detail="未找到可上传的合成成片文件")
        try:
            res = await asyncio.to_thread(transfer_assets_r2, pipe.huohu, [mp4_cand])
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc

    @app.post("/api/kdbx/inspect")
    async def api_kdbx_inspect(body: KdbxInspectRequest) -> dict[str, Any]:
        allowed, retry_after = app.state.kdbx_limiter.check()
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"KDBX 密码错误次数过多，请 {retry_after} 秒后再试",
            )
        try:
            raw_kdbx = (
                body.kdbx_path
                if body.kdbx_path
                else str(PATCHHUB_ROOT.parent / "测试账号.kdbx")
            )
            kdbx_target = validate_safe_kdbx_path(raw_kdbx)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
        try:
            inspected = await asyncio.to_thread(
                inspect_kdbx,
                kdbx_target,
                body.master_password,
            )
            app.state.kdbx_limiter.record_success()
            result = inspected.model_dump(mode="json")
            if body.reconcile_platform:
                try:
                    acct_resp = await asyncio.to_thread(
                        pipe.huohu.list_accounts,
                        body.reconcile_platform,
                    )
                    containers = acct_resp.get("accounts") or acct_resp.get("items") or []
                    if isinstance(containers, dict):
                        containers = containers.get(body.reconcile_platform) or []
                    if isinstance(containers, list):
                        rec = await asyncio.to_thread(
                            reconcile_kdbx_accounts,
                            kdbx_target,
                            body.master_password,
                            containers,
                        )
                        result["reconciliation"] = [r.model_dump(mode="json") for r in rec]
                except Exception as exc:
                    result["reconciliation_error"] = redact_secrets(str(exc))
            return result
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=_safe_detail(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_detail(exc)) from exc
        except Exception as exc:
            app.state.kdbx_limiter.record_failure()
            raise HTTPException(status_code=400, detail=f"Failed to decrypt KDBX: {redact_secrets(str(exc))}") from exc

    return app


app = create_app()
