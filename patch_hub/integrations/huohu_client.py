"""Cross-platform Huohu (`huohu-account-ai` / `bam-mcp-server.cjs`) MCP & HTTP client.

Security & human-in-the-loop invariants:
- Never attempts to bypass Google login, 2FA, or CAPTCHA.
- Any offline browser (`127.0.0.1:19774`), missing local token, 0 ready accounts,
  or auth/2FA/CAPTCHA signal raises `HumanActionRequired` so the pipeline transitions
  the job cleanly to `paused_human_action`.
- Strict pre-submission schema validation via `validate_huohu_payload(...)` before
  any MCP call is made.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse

from patch_hub.bootstrap import bootstrap, find_node_binary
from patch_hub.config import Settings, load_settings
from patch_hub.models import validate_huohu_payload

bootstrap()

AUTH_ERROR_RE = re.compile(
    r"(login|signed.?out|cookie|captcha|2fa|two.?factor|人机|二次验证|未登录|需要登录|验证身份|verify it'?s you)",
    re.IGNORECASE,
)

OFFLINE_OR_TOKEN_RE = re.compile(
    r"(127\.0\.0\.1:19774|ECONNREFUSED|未找到本地\s*AI\s*控制密钥|请先启动.{0,12}火狐|请先打开一次.{0,12}火狐|ai-endpoint\.json)",
    re.IGNORECASE,
)

AUTH_FAILURE_CODES = {
    "login_expired",
    "captcha_required",
    "auth_required",
    "2fa_required",
}

DEFAULT_SUBMISSION_JITTER_SEC: tuple[float, float] = (3.0, 7.0)


def human_submission_delay(
    min_s: float = DEFAULT_SUBMISSION_JITTER_SEC[0],
    max_s: float = DEFAULT_SUBMISSION_JITTER_SEC[1],
    *,
    sleep_fn: Callable[[float], None] | None = None,
) -> float:
    """Sleep a human-like randomized 3~7s submission pacing delay.

    Skips blocking sleep when `PATCHHUB_FAST_TEST=1`, `PATCHHUB_DISABLE_SUBMIT_JITTER=1`,
    or under pytest `time.sleep` monkeypatch.
    """
    if (
        os.environ.get("PATCHHUB_FAST_TEST") == "1"
        or os.environ.get("PATCHHUB_DISABLE_SUBMIT_JITTER") == "1"
    ):
        return 0.0
    lo = max(0.0, float(min_s))
    hi = max(lo, float(max_s))
    if hi <= 0.0:
        return 0.0
    delay = round(random.uniform(lo, hi), 2)
    (sleep_fn or time.sleep)(delay)
    return delay


class HuohuClientError(RuntimeError):
    """Base error for Huohu MCP/HTTP communication failures."""


class HumanActionRequired(HuohuClientError):
    """Raised when manual human action is needed in the visible Huohu browser."""

    def __init__(
        self,
        reason: str,
        *,
        instructions: str = (
            "请在可见火狐浏览器窗口中启动并登录账号、完成 2FA 或人机验证后，点击继续/调用 resume。"
        ),
        category: str = "account_auth",
        failure_code: str = "human_action_required",
        raw: Any = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.instructions = instructions
        self.category = category
        self.failure_code = failure_code
        self.raw = raw


def resolve_node_bin() -> str | None:
    """Resolve Node.js binary across Windows, macOS, and Linux."""
    env_override = os.environ.get("PATCHHUB_NODE_BIN")
    if env_override:
        p = Path(env_override).expanduser()
        if p.is_file():
            return str(p)

    found = find_node_binary()
    if found:
        return found

    if sys.platform == "darwin":
        for cand in (Path("/opt/homebrew/bin/node"), Path("/usr/local/bin/node")):
            if cand.is_file():
                return str(cand)
    elif sys.platform == "win32":
        for cand in (
            Path(os.environ.get("ProgramFiles", "")) / "nodejs" / "node.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs" / "node.exe",
        ):
            if str(cand) and cand.is_file():
                return str(cand)
    else:
        for cand in (Path("/usr/bin/node"), Path("/usr/local/bin/node")):
            if cand.is_file():
                return str(cand)

    return shutil.which("node")


def resolve_huohu_mcp_entry(settings: Settings | None = None) -> Path | None:
    """Locate `bam-mcp-server.cjs` across Windows and macOS."""
    env_entry = os.environ.get("PATCHHUB_HUOHU_MCP_ENTRY")
    if env_entry:
        p = Path(env_entry).expanduser()
        if p.is_file():
            return p

    if settings is not None and settings.huohu_mcp_entry:
        p = settings.resolved_huohu_mcp_entry
        if p.is_file():
            return p

    candidates: list[Path] = []
    if sys.platform == "win32":
        local_app = Path(
            os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        )
        for app_dir in ("火狐多账号管理器", "火狐多账户管理", "浏览器多账号管理"):
            candidates.append(local_app / "Programs" / app_dir / "tools" / "bam-mcp-server.cjs")
    elif sys.platform == "darwin":
        for app_dir in ("火狐多账号管理器", "火狐多账户管理", "FlowBrowser"):
            candidates.append(
                Path.home() / "Library" / "Application Support" / app_dir / "tools" / "bam-mcp-server.cjs"
            )
            candidates.append(
                Path(f"/Applications/{app_dir}.app/Contents/Resources/tools/bam-mcp-server.cjs")
            )
            candidates.append(
                Path(f"/Applications/{app_dir}.app/Contents/Resources/app/tools/bam-mcp-server.cjs")
            )
    else:
        candidates.append(
            Path.home() / ".local" / "share" / "火狐多账号管理器" / "tools" / "bam-mcp-server.cjs"
        )

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _endpoint_candidate_paths() -> list[Path]:
    home = Path.home()
    flow_home = home / ".flowbrowser"
    cands: list[Path] = [flow_home / "ai-endpoint.json"]
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        for name in ("火狐多账户管理", "火狐多账号管理器", "浏览器多账号管理"):
            cands.append(local_app / "Programs" / name / "bam-ai-endpoint.json")
            cands.append(appdata / name / "profile" / "bam-ai-config.json")
        cands.append(home / "Documents" / "FlowBrowser" / "bam-ai-endpoint.json")
    elif sys.platform == "darwin":
        app_sup = home / "Library" / "Application Support"
        for name in ("火狐多账户管理", "火狐多账号管理器", "FlowBrowser"):
            cands.append(app_sup / name / "bam-ai-endpoint.json")
            cands.append(app_sup / name / "profile" / "bam-ai-config.json")
    return cands


def load_local_endpoint_config() -> dict[str, Any]:
    """Read local Huohu HTTP endpoint & token config if present (never logs token)."""
    env_url = (os.environ.get("BAM_API_URL") or "").strip().rstrip("/")
    env_token = (os.environ.get("BAM_API_TOKEN") or "").strip()
    if env_url and env_token:
        return {"url": env_url, "token": env_token, "source": "env"}

    for cand in _endpoint_candidate_paths():
        if not cand.is_file():
            continue
        try:
            parsed = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("token"):
                port = parsed.get("port") or 19774
                url = env_url or str(parsed.get("url") or f"http://127.0.0.1:{port}").rstrip("/")
                return {
                    "url": url,
                    "token": env_token or str(parsed["token"]),
                    "source": str(cand),
                }
        except Exception:
            continue
    return {"url": env_url or "http://127.0.0.1:19774", "token": env_token, "source": None}


def detect_human_action_signal(obj: Any) -> HumanActionRequired | None:
    """Inspect a Huohu response, task, or error message for auth/2FA/CAPTCHA/offline signals."""
    if obj is None:
        return None
    if isinstance(obj, str):
        if OFFLINE_OR_TOKEN_RE.search(obj):
            return HumanActionRequired(
                reason=obj.strip(),
                instructions=(
                    "请先启动本机「火狐多账号管理器」浏览器（监听 127.0.0.1:19774 并生成 "
                    "~/.flowbrowser/ai-endpoint.json），确认账号处于已登录状态后再点击继续/resume。"
                ),
                category="browser_offline",
                failure_code="browser_offline",
                raw=obj,
            )
        if AUTH_ERROR_RE.search(obj):
            return HumanActionRequired(
                reason=obj.strip(),
                instructions=(
                    "检测到 Google 登录过期、2FA 二次验证或 CAPTCHA 人机验证。"
                    "请在可见火狐浏览器窗口中人工完成登录与验证，完成后点击继续/resume。"
                ),
                category="account_auth",
                failure_code="auth_required",
                raw=obj,
            )
        return None

    if isinstance(obj, dict):
        err_cat = str(obj.get("errorCategory") or "").strip().lower()
        fail_code = str(obj.get("failureCode") or obj.get("errorCode") or "").strip().lower()
        if err_cat == "account_auth" or fail_code in AUTH_FAILURE_CODES:
            msg = str(
                obj.get("error")
                or obj.get("failReason")
                or obj.get("statusText")
                or obj.get("note")
                or f"Account auth required ({fail_code or err_cat})"
            )
            return HumanActionRequired(
                reason=msg,
                category=err_cat or "account_auth",
                failure_code=fail_code or "auth_required",
                raw=obj,
            )
        combined = " ".join(
            str(obj.get(k) or "")
            for k in ("error", "failReason", "statusText", "note", "message")
        ).strip()
        if combined:
            sig = detect_human_action_signal(combined)
            if sig is not None:
                sig.raw = obj
                return sig
        for nested_key in ("tasks", "accounts", "items"):
            nested = obj.get(nested_key)
            if isinstance(nested, list):
                for item in nested:
                    sig = detect_human_action_signal(item)
                    if sig is not None:
                        return sig
    elif isinstance(obj, list):
        for item in obj:
            sig = detect_human_action_signal(item)
            if sig is not None:
                return sig
    return None


def _run_coro_sync(coro_factory: Callable[[], Any]) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


def _extract_mcp_result_payload(result: Any) -> dict[str, Any]:
    """Normalize MCP CallToolResult into a Python dict and raise on tool errors."""
    is_error = bool(getattr(result, "isError", False))
    texts: list[str] = []
    for item in getattr(result, "content", None) or []:
        txt = getattr(item, "text", None)
        if txt is not None:
            texts.append(str(txt))
    joined = "\n".join(texts).strip()
    parsed: Any = None
    if joined:
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            parsed = {"raw": joined}

    if is_error:
        sig = detect_human_action_signal(parsed if isinstance(parsed, dict) else joined)
        if sig is not None:
            raise sig
        err_msg = (
            parsed.get("error")
            if isinstance(parsed, dict) and parsed.get("error")
            else (joined or "Huohu MCP tool call failed")
        )
        raise HuohuClientError(str(err_msg))

    if isinstance(parsed, dict):
        if parsed.get("ok") is False:
            sig = detect_human_action_signal(parsed)
            if sig is not None:
                raise sig
            raise HuohuClientError(str(parsed.get("error") or "Huohu API returned ok=false"))
        return parsed
    if isinstance(parsed, list):
        return {"items": parsed, "ok": True}
    return {"ok": True, "data": parsed}


def _segment_dict(seg: Any) -> dict[str, Any]:
    if hasattr(seg, "model_dump"):
        return seg.model_dump(mode="python")
    if isinstance(seg, dict):
        return dict(seg)
    return {}


def _build_platform_segment(
    *,
    plat: str,
    seg: dict[str, Any],
    idx: int,
    default_prompt: str,
    fallback_imgs: list[str],
    fallback_clean_imgs: list[str] | None = None,
    single_seg: bool = False,
    eff_model: str | None,
    aspect: str | None,
    resolution: str | None,
    duration: int | str | None,
    footage: str | None,
    copies: int,
    unlimited: bool | None,
    module: str | None,
    opt: bool | None,
    keep_agent: bool | None = None,
) -> dict[str, Any]:
    seg_index = int(seg.get("index", idx))
    seg_name = f"seg_{seg_index + 1:02d}"
    seg_imgs = [
        str(p)
        for p in (seg.get("keyframes") or seg.get("clean_keyframes") or fallback_imgs)
        if p
    ]
    raw_clean = seg.get("clean_keyframes")
    if not raw_clean and (single_seg or not seg.get("keyframes")):
        raw_clean = fallback_clean_imgs
    seg_clean_imgs = [str(p) for p in (raw_clean or []) if p]
    meta = seg.get("metadata") if isinstance(seg.get("metadata"), dict) else {}
    seg_prompt = str(meta.get("prompt") or default_prompt or "")
    seg_dur_raw = seg.get("duration_sec")

    if plat == "flow":
        max_imgs = 3 if eff_model == "Veo 3.1 - Lite" else 4
        used_imgs = seg_imgs[:max_imgs]
        use_vid_ref = (
            bool(seg.get("videos"))
            or meta.get("patch_mode") == "mv_reface"
            or bool(meta.get("use_video_ref"))
        )
        seg_videos = [
            str(p)
            for p in (
                seg.get("videos")
                or ([seg.get("video_path")] if (use_vid_ref and seg.get("video_path")) else [])
            )
            if p
        ]
        seg_footage = footage or ("素材" if (seg_videos or len(used_imgs) >= 3) else "帧")
        if seg_footage == "帧" and not seg_videos and len(seg_clean_imgs) >= 2:
            used_imgs = [seg_clean_imgs[0], seg_clean_imgs[-1]]
        if duration is not None:
            seg_dur: int | str = duration
        elif seg_dur_raw:
            # Cap auto-inferred duration at 10s so free-tier Flow accounts do not reject the job
            clamped = max(3, min(10, round(float(seg_dur_raw))))
            seg_dur = f"{clamped}秒"
        else:
            seg_dur = "8秒"
        out: dict[str, Any] = {
            "name": seg_name,
            "prompt": seg_prompt,
            "duration": seg_dur,
            "aspect": aspect or "9:16",
            "resolution": resolution or "720p",
            "footage": seg_footage,
            "copies": max(1, min(4, int(copies))),
        }
        if keep_agent is not None:
            out["keepAgent"] = bool(keep_agent)
        if used_imgs:
            out["images"] = used_imgs
        if seg_videos and seg_footage == "素材":
            out["videos"] = seg_videos[:2]
        return out

    if plat == "nanobanana":
        used_imgs = seg_imgs[:4]
        out = {
            "name": seg_name,
            "prompt": seg_prompt,
            "aspect": aspect or "9:16",
            "resolution": resolution or "720",
            "copies": max(1, min(4, int(copies))),
        }
        if used_imgs:
            out["images"] = used_imgs
        return out

    if plat == "dreamina":
        max_imgs = 10 if (eff_model or "seedance_26_flash") == "seedance_26_flash" else 9
        max_dur = 30 if (eff_model or "seedance_26_flash") == "seedance_26_flash" else 15
        used_imgs = seg_imgs[:max_imgs]
        if duration is not None:
            eff_dur = max(4, min(max_dur, int(duration)))
        elif seg_dur_raw:
            eff_dur = max(4, min(max_dur, math.ceil(float(seg_dur_raw))))
        else:
            eff_dur = 5
        out = {
            "name": seg_name,
            "prompt": seg_prompt,
            "unlimited": bool(unlimited) if unlimited is not None else False,
            "duration": eff_dur,
            "aspect": aspect or "9:16",
            "resolution": resolution or "720p",
            "copies": max(1, min(5, int(copies))),
        }
        if used_imgs:
            out["images"] = used_imgs
        return out

    if plat == "higgsfield":
        hf_model = eff_model or "cinema_studio"
        max_imgs = 10 if hf_model in {"wan_25", "happy_wan"} else (9 if hf_model == "seedance_20" else 4)
        used_imgs = seg_imgs[:max_imgs]
        eff_dur = (
            max(2, min(45, int(duration)))
            if duration is not None
            else (max(2, min(45, math.ceil(float(seg_dur_raw)))) if seg_dur_raw else 5)
        )
        out = {
            "name": seg_name,
            "model": hf_model,
            "mode": "keyframes" if (footage == "帧") else "references",
            "prompt": seg_prompt,
            "duration": eff_dur,
            "aspect": aspect or "16:9",
            "resolution": resolution or "720p",
            "copies": max(1, min(4, int(copies))),
            "generateAudio": True,
        }
        if used_imgs:
            out["images"] = used_imgs
        seg_videos = [str(p) for p in (seg.get("videos") or []) if p]
        if seg_videos:
            out["videos"] = seg_videos[:2]
        return out

    if plat in {"colab", "runninghub"}:
        eff_mod = module or "multi"
        max_imgs = 6 if eff_mod == "mv" else 9
        used_imgs = seg_imgs[:max_imgs]
        out = {
            "name": seg_name,
            "prompt": seg_prompt,
            "aspect": aspect or "9:16",
            "opt": True if opt is None else bool(opt),
        }
        if duration is not None:
            out["duration"] = duration
        elif seg_dur_raw:
            out["duration"] = max(1.0, min(30.0, round(float(seg_dur_raw), 2)))
        if used_imgs:
            out["images"] = used_imgs
        return out

    if plat == "muses":
        used_imgs = seg_imgs[:8]
        eff_dur = (
            max(4, min(30, int(duration)))
            if duration is not None
            else (max(4, min(30, math.ceil(float(seg_dur_raw)))) if seg_dur_raw else 10)
        )
        out = {
            "name": seg_name,
            "prompt": seg_prompt,
            "duration": eff_dur,
            "aspect": aspect or "9:16",
        }
        if used_imgs:
            out["images"] = used_imgs
        return out

    if plat == "gpt":
        used_imgs = seg_imgs[:10]
        out = {
            "name": seg_name,
            "prompt": seg_prompt,
            "aspect": aspect or "自动",
            "copies": 1,
        }
        if used_imgs:
            out["images"] = used_imgs
        return out

    raise ValueError(f"Unsupported Huohu platform: {plat!r}")


def build_huohu_payload(
    *,
    platform: str,
    prompt: str,
    keyframes: list[str] | None = None,
    clean_keyframes: list[str] | None = None,
    segments_videos: list[str] | None = None,
    prep_segments: list[Any] | None = None,
    batch_name: str | None = None,
    model: str | None = None,
    aspect: str | None = None,
    resolution: str | None = None,
    duration: int | str | None = None,
    footage: str | None = None,
    copies: int = 1,
    delivery_mode: str = "both",
    upload_to_drive: bool | None = None,
    auto_send_to_review: bool = False,
    drive_folder: str | None = None,
    unlimited: bool | None = None,
    module: str | None = None,
    opt: bool | None = None,
    res: float | None = None,
    keep_agent: bool | None = None,
) -> dict[str, Any]:
    """Construct a strict per-platform `bam_submit_tasks` payload without illegal field mixing."""
    plat = platform.strip().lower()
    imgs = [str(p) for p in (keyframes or []) if p]
    clean_imgs = [str(p) for p in (clean_keyframes or []) if p]
    seg_dicts = [_segment_dict(s) for s in (prep_segments or [])]
    multi_seg = len(seg_dicts) > 1

    eff_upload = (
        upload_to_drive
        if upload_to_drive is not None
        else (delivery_mode in {"cloud", "both"})
    )

    payload: dict[str, Any] = {
        "platform": plat,
        "deliveryMode": delivery_mode,
        "uploadToDrive": eff_upload,
        "autoSendToReview": auto_send_to_review,
    }
    if batch_name:
        payload["batchName"] = batch_name
    if drive_folder:
        payload["driveFolder"] = drive_folder

    eff_model = model
    if plat == "flow":
        eff_model = model or "Omni 1.2 Flash"
        max_imgs = 3 if eff_model == "Veo 3.1 - Lite" else 4
        used_imgs = imgs[:max_imgs]
        eff_footage = footage or ("素材" if len(used_imgs) >= 3 else "帧")
        if eff_footage == "帧" and len(clean_imgs) >= 2:
            used_imgs = [clean_imgs[0], clean_imgs[-1]]
        eff_duration = duration if duration is not None else "8秒"
        eff_aspect = aspect or "9:16"
        eff_resolution = resolution or "720p"
        eff_copies = max(1, min(4, int(copies)))
        payload.update(
            {
                "model": eff_model,
                "aspect": eff_aspect,
                "resolution": eff_resolution,
                "duration": eff_duration,
                "footage": eff_footage,
                "copies": eff_copies,
                "prompt": prompt,
            }
        )
        if keep_agent is not None:
            payload["keepAgent"] = bool(keep_agent)
    elif plat == "nanobanana":
        eff_model = model or "Nano Banana 3"
        used_imgs = imgs[:4]
        payload.update(
            {
                "model": eff_model,
                "resolution": resolution or "720",
                "aspect": aspect or "9:16",
                "copies": max(1, min(4, int(copies))),
                "prompt": prompt,
            }
        )
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    elif plat == "dreamina":
        eff_model = model or "seedance_26_flash"
        max_imgs = 10 if eff_model == "seedance_26_flash" else 9
        used_imgs = imgs[:max_imgs]
        eff_dur = int(duration) if duration is not None else 5
        eff_dur = max(4, min(30 if eff_model == "seedance_26_flash" else 15, eff_dur))
        payload.update(
            {
                "model": eff_model,
                "unlimited": bool(unlimited) if unlimited is not None else False,
                "aspect": aspect or "9:16",
                "resolution": resolution or "720p",
                "duration": eff_dur,
                "copies": max(1, min(5, int(copies))),
                "prompt": prompt,
            }
        )
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    elif plat == "higgsfield":
        eff_model = model or "cinema_studio"
        max_imgs = 10 if eff_model in {"wan_25", "happy_wan"} else (9 if eff_model == "seedance_20" else 4)
        used_imgs = imgs[:max_imgs]
        eff_dur = max(2, min(45, int(duration) if duration is not None else 5))
        payload.update(
            {
                "model": eff_model,
                "mode": "keyframes" if (footage == "帧") else "references",
                "aspect": aspect or "16:9",
                "resolution": resolution or "720p",
                "duration": eff_dur,
                "copies": max(1, min(4, int(copies))),
                "generateAudio": True,
                "prompt": prompt,
            }
        )
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
        if not multi_seg and segments_videos:
            payload["videos"] = [str(p) for p in segments_videos if p][:2]
    elif plat == "colab":
        eff_mod = module or "multi"
        used_imgs = imgs[:9]
        payload.update(
            {
                "module": eff_mod,
                "aspect": aspect or "9:16",
                "opt": True if opt is None else bool(opt),
                "prompt": prompt,
            }
        )
        if res is not None:
            payload["res"] = float(res)
        if duration is not None:
            payload["duration"] = duration
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    elif plat == "runninghub":
        eff_mod = module or "multi"
        used_imgs = imgs[:9]
        payload.update(
            {
                "module": eff_mod,
                "aspect": aspect or "9:16",
                "opt": True if opt is None else bool(opt),
                "plus": False,
                "prompt": prompt,
            }
        )
        if res is not None:
            payload["res"] = float(res)
        if duration is not None:
            payload["duration"] = duration
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    elif plat == "muses":
        used_imgs = imgs[:8]
        payload.update(
            {
                "aspect": aspect or "9:16",
                "duration": max(4, min(30, int(duration) if duration is not None else 10)),
                "prompt": prompt,
            }
        )
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    elif plat == "gpt":
        used_imgs = imgs[:10]
        payload.update(
            {
                "aspect": aspect or "自动",
                "copies": 1,
                "prompt": prompt,
            }
        )
        if not multi_seg and used_imgs:
            payload["images"] = used_imgs
    else:
        raise ValueError(f"Unsupported Huohu platform: {platform!r}")

    if plat == "flow":
        if seg_dicts:
            payload["segments"] = [
                _build_platform_segment(
                    plat=plat,
                    seg=seg,
                    idx=idx,
                    default_prompt=prompt,
                    fallback_imgs=imgs,
                    fallback_clean_imgs=clean_imgs,
                    single_seg=(len(seg_dicts) == 1),
                    eff_model=eff_model,
                    aspect=aspect,
                    resolution=resolution,
                    duration=duration,
                    footage=footage,
                    copies=copies,
                    unlimited=unlimited,
                    module=module,
                    opt=opt,
                    keep_agent=keep_agent,
                )
                for idx, seg in enumerate(seg_dicts)
            ]
        else:
            seg_01: dict[str, Any] = {
                "name": "seg_01",
                "prompt": prompt,
                "duration": eff_duration,
                "aspect": eff_aspect,
                "resolution": eff_resolution,
                "footage": eff_footage,
                "copies": eff_copies,
            }
            if keep_agent is not None:
                seg_01["keepAgent"] = bool(keep_agent)
            if used_imgs:
                seg_01["images"] = used_imgs
            if segments_videos and eff_footage == "素材":
                seg_01["videos"] = [str(p) for p in segments_videos if p][:2]
            payload["segments"] = [seg_01]
    elif multi_seg:
        payload["segments"] = [
            _build_platform_segment(
                plat=plat,
                seg=seg,
                idx=idx,
                default_prompt=prompt,
                fallback_imgs=imgs,
                fallback_clean_imgs=clean_imgs,
                single_seg=False,
                eff_model=eff_model,
                aspect=aspect,
                resolution=resolution,
                duration=duration,
                footage=footage,
                copies=copies,
                unlimited=unlimited,
                module=module,
                opt=opt,
            )
            for idx, seg in enumerate(seg_dicts)
        ]

    # Enforce strict Pydantic schema before returning
    validate_huohu_payload(payload)
    return payload


def _is_loopback_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        return parsed.scheme in {"http", "https"} and host in {"127.0.0.1", "localhost", "::1"}
    except Exception:
        return False


def _has_tts_payload(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("tts"):
        return True
    for k in ("items", "segments"):
        arr = node.get(k)
        if isinstance(arr, list) and any(isinstance(x, dict) and x.get("tts") for x in arr):
            return True
    batches = node.get("batches")
    if isinstance(batches, list):
        return any(_has_tts_payload(b) for b in batches)
    return False


_FAST_LANE_TOOLS = frozenset(
    {
        "bam_get_status",
        "bam_get_schema",
        "bam_list_accounts",
        "bam_manage_accounts",
        "bam_submit_tasks",
        "bam_get_tasks",
        "bam_manage_tasks",
        "bam_get_logs",
    }
)


def _map_tool_to_http_request(
    tool_name: str, arguments: dict[str, Any] | None
) -> tuple[str, str, dict[str, Any] | None, float] | None:
    """Map supported `bam_*` MCP tools directly to local `/api/v1/*` REST routes."""
    args = arguments or {}
    if tool_name == "bam_get_status":
        return ("GET", "/api/v1/status", None, 15.0)
    if tool_name == "bam_get_schema":
        plat = args.get("platform")
        qs = f"?{urllib.parse.urlencode({'platform': str(plat)})}" if plat else ""
        return ("GET", f"/api/v1/schema{qs}", None, 15.0)
    if tool_name == "bam_list_accounts":
        params: list[tuple[str, str]] = []
        if args.get("platform"):
            params.append(("platform", str(args["platform"])))
        inc = args.get("includeDisabled")
        if inc is True or str(inc).lower() in {"true", "1"}:
            params.append(("includeDisabled", "true"))
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        return ("GET", f"/api/v1/accounts{qs}", None, 20.0)
    if tool_name == "bam_manage_accounts":
        return ("POST", "/api/v1/accounts/action", args, 95.0)
    if tool_name == "bam_submit_tasks":
        timeout_s = 360.0 if _has_tts_payload(args) else 90.0
        return ("POST", "/api/v1/batches", args, timeout_s)
    if tool_name == "bam_get_tasks":
        params = []
        for k in ("batchId", "taskIds", "platform", "status", "limit", "waitSeconds"):
            v = args.get(k)
            if v is not None and v != "":
                params.append((k, str(v)))
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        wait_val = 0.0
        try:
            wait_val = float(args.get("waitSeconds") or 0.0)
        except (TypeError, ValueError):
            wait_val = 0.0
        timeout_s = max(45.0, wait_val + 20.0)
        return ("GET", f"/api/v1/tasks{qs}", None, timeout_s)
    if tool_name == "bam_manage_tasks":
        return ("POST", "/api/v1/tasks/action", args, 45.0)
    if tool_name == "bam_get_logs":
        lim = args.get("limit")
        qs = f"?{urllib.parse.urlencode({'limit': str(lim)})}" if lim is not None else ""
        return ("GET", f"/api/v1/logs{qs}", None, 20.0)
    return None


class HuohuClient:
    """Direct loopback HTTP (Keep-Alive) + MCP stdio fallback client for `huohu-account-ai`."""

    _last_submit_ts: float = 0.0

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        node_bin: str | None = None,
        mcp_entry: str | Path | None = None,
        submit_jitter_range: tuple[float, float] = DEFAULT_SUBMISSION_JITTER_SEC,
    ) -> None:
        self.settings = settings or load_settings()
        self._explicit_node = node_bin
        self._explicit_entry = Path(mcp_entry) if mcp_entry else None
        self.submit_jitter_range = submit_jitter_range
        self._conn_lock = threading.Lock()
        self._http_conns: dict[tuple[str, str, int], http.client.HTTPConnection] = {}

    def close(self) -> None:
        """Close pooled Keep-Alive HTTP connections."""
        with self._conn_lock:
            for conn in self._http_conns.values():
                try:
                    conn.close()
                except Exception:
                    pass
            self._http_conns.clear()

    def _reset_http_conn(self, key: tuple[str, str, int]) -> None:
        conn = self._http_conns.pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _http_request_json(
        self,
        base_url: str,
        token: str,
        method: str,
        route_path: str,
        body_obj: dict[str, Any] | None = None,
        timeout_s: float = 45.0,
    ) -> tuple[int, Any]:
        """Perform a JSON request reusing a persistent HTTP/1.1 Keep-Alive connection."""
        parsed = urllib.parse.urlparse(base_url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        key = (scheme, host, port)

        base_prefix = parsed.path.rstrip("/")
        req_path = f"{base_prefix}{route_path}" if base_prefix else route_path
        payload_bytes = (
            json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
            if body_obj is not None
            else None
        )
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if payload_bytes is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            headers["Content-Length"] = str(len(payload_bytes))

        # Allow one transparent reconnect if a pooled keep-alive socket was closed by peer.
        max_attempts = 2 if method.upper() == "GET" else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            with self._conn_lock:
                conn = self._http_conns.get(key)
                if conn is None:
                    cls = (
                        http.client.HTTPSConnection
                        if scheme == "https"
                        else http.client.HTTPConnection
                    )
                    conn = cls(host, port, timeout=timeout_s)
                    self._http_conns[key] = conn
                else:
                    conn.timeout = timeout_s
                    if conn.sock is not None:
                        try:
                            conn.sock.settimeout(timeout_s)
                        except OSError:
                            pass
                try:
                    conn.request(method.upper(), req_path, body=payload_bytes, headers=headers)
                    resp = conn.getresponse()
                    raw_bytes = resp.read()
                    status_code = int(resp.status)
                    conn_hdr = str(resp.getheader("Connection") or "").lower()
                    if conn_hdr == "close" or resp.will_close:
                        self._reset_http_conn(key)
                    text = raw_bytes.decode("utf-8", errors="replace").strip()
                    if not text:
                        return status_code, {}
                    try:
                        return status_code, json.loads(text)
                    except json.JSONDecodeError:
                        return status_code, {"raw": text}
                except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError) as exc:
                    self._reset_http_conn(key)
                    last_exc = exc
                    if attempt + 1 < max_attempts:
                        continue
                    raise
                except Exception:
                    self._reset_http_conn(key)
                    raise
        assert last_exc is not None
        raise last_exc

    def _should_use_local_http(self, cfg: dict[str, Any]) -> bool:
        if os.environ.get("PATCHHUB_FORCE_MCP") == "1":
            return False
        if os.environ.get("BAM_FORCE_REMOTE") == "1":
            return False
        if self._explicit_entry is not None:
            return False
        token = str(cfg.get("token") or "").strip()
        url = str(cfg.get("url") or "").strip()
        return bool(token and _is_loopback_url(url))

    def _call_local_http_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, dict[str, Any] | None]:
        """Try the direct loopback Keep-Alive HTTP fast lane. Returns `(handled, payload)`."""
        if tool_name not in _FAST_LANE_TOOLS:
            return False, None
        mapped = _map_tool_to_http_request(tool_name, arguments)
        if mapped is None:
            return False, None
        cfg = load_local_endpoint_config()
        if not self._should_use_local_http(cfg):
            return False, None

        method, route_path, body_obj, timeout_s = mapped
        url = str(cfg["url"]).rstrip("/")
        token = str(cfg["token"])
        try:
            status_code, data = self._http_request_json(
                url, token, method, route_path, body_obj, timeout_s=timeout_s
            )
            if status_code == 401 and not os.environ.get("BAM_API_TOKEN"):
                refreshed = load_local_endpoint_config()
                if refreshed.get("token") and refreshed.get("token") != token:
                    url = str(refreshed["url"]).rstrip("/")
                    token = str(refreshed["token"])
                    status_code, data = self._http_request_json(
                        url, token, method, route_path, body_obj, timeout_s=timeout_s
                    )
        except (ConnectionRefusedError, FileNotFoundError, OSError, http.client.HTTPException):
            # Local HTTP unavailable -> let caller fall back seamlessly to bam-mcp-server.cjs
            return False, None

        if status_code == 404:
            return False, None

        if status_code >= 400 or (isinstance(data, dict) and data.get("ok") is False):
            sig = detect_human_action_signal(data)
            if sig is not None:
                raise sig
            err_msg = (
                data.get("error")
                if isinstance(data, dict) and data.get("error")
                else f"HTTP {status_code}: {data}"
            )
            raise HuohuClientError(str(err_msg))

        if isinstance(data, dict):
            return True, data
        if isinstance(data, list):
            return True, {"items": data, "ok": True}
        return True, {"ok": True, "data": data}

    def _pace_before_submit(self) -> float:
        """Apply randomized 3~7s human spacing between consecutive submissions to avoid risk-control trips."""
        if (
            os.environ.get("PATCHHUB_FAST_TEST") == "1"
            or os.environ.get("PATCHHUB_DISABLE_SUBMIT_JITTER") == "1"
        ):
            return 0.0
        lo, hi = self.submit_jitter_range
        if hi <= 0:
            return 0.0
        last_ts = type(self)._last_submit_ts
        now = time.monotonic()
        slept = 0.0
        if last_ts > 0.0:
            target_gap = random.uniform(max(0.0, lo), max(lo, hi))
            elapsed = now - last_ts
            if elapsed < target_gap:
                rem = target_gap - elapsed
                slept = human_submission_delay(rem, rem)
        type(self)._last_submit_ts = time.monotonic()
        return slept

    @property
    def node_bin(self) -> str | None:
        return self._explicit_node or resolve_node_bin()

    @property
    def mcp_entry(self) -> Path | None:
        if self._explicit_entry is not None:
            return self._explicit_entry if self._explicit_entry.is_file() else None
        return resolve_huohu_mcp_entry(self.settings)

    def probe_local_http(self, timeout_s: float = 2.0) -> dict[str, Any]:
        """Fast non-invasive probe of `~/.flowbrowser/ai-endpoint.json` and `127.0.0.1:19774`."""
        cfg = load_local_endpoint_config()
        url = cfg["url"]
        token = cfg["token"]
        info: dict[str, Any] = {
            "endpoint_url": url,
            "endpoint_config_source": cfg.get("source"),
            "has_token": bool(token),
            "browser_online": False,
            "status_code": None,
            "error": None,
        }
        if not token:
            info["error"] = "未找到本地 AI 控制密钥（~/.flowbrowser/ai-endpoint.json）"
            return info
        if not (_is_loopback_url(url) or str(url).lower().startswith("https://")):
            info["error"] = "安全限制：非本机回环地址禁止使用明文 HTTP 传输控制密钥"
            return info

        try:
            status_code, data = self._http_request_json(
                url, token, "GET", "/api/v1/status", None, timeout_s=timeout_s
            )
            info["status_code"] = status_code
            info["browser_online"] = status_code == 200
            if status_code == 200:
                info["status_payload"] = data
            else:
                info["error"] = f"HTTP {status_code}"
        except Exception as exc:
            info["error"] = f"无法连接 {url}: {exc}"
        return info

    async def _call_mcp_async(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        node = self.node_bin
        entry = self.mcp_entry
        if not node:
            raise HuohuClientError("Node.js binary not found (install Node.js or set PATCHHUB_NODE_BIN)")
        if not entry or not entry.is_file():
            raise HuohuClientError(
                "Huohu bam-mcp-server.cjs not found (set PATCHHUB_HUOHU_MCP_ENTRY or config/settings.json)"
            )

        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=node,
            args=[str(entry)],
            env=dict(os.environ),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments or {})
                return _extract_mcp_result_payload(result)

    def call_mcp(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a `bam_*` tool via loopback Keep-Alive HTTP fast lane, falling back to MCP stdio."""
        try:
            handled, payload = self._call_local_http_tool(tool_name, arguments)
            if handled and payload is not None:
                return payload
            return _run_coro_sync(lambda: self._call_mcp_async(tool_name, arguments))
        except HumanActionRequired:
            raise
        except HuohuClientError as exc:
            sig = detect_human_action_signal(str(exc))
            if sig is not None:
                raise sig from exc
            raise
        except Exception as exc:
            sig = detect_human_action_signal(str(exc))
            if sig is not None:
                raise sig from exc
            raise HuohuClientError(str(exc)) from exc

    def doctor(self) -> dict[str, Any]:
        """Check Node, `bam-mcp-server.cjs`, local endpoint token, and live browser status."""
        node = self.node_bin
        entry = self.mcp_entry
        http_probe = self.probe_local_http()
        report: dict[str, Any] = {
            "node_bin": node,
            "node_ok": bool(node),
            "mcp_entry": str(entry) if entry else None,
            "mcp_entry_ok": bool(entry and entry.is_file()),
            "has_token": http_probe["has_token"],
            "endpoint_url": http_probe["endpoint_url"],
            "browser_online": http_probe["browser_online"],
            "mcp_live_ok": False,
            "ready": False,
            "error": http_probe.get("error"),
        }
        if report["node_ok"] and report["mcp_entry_ok"] and http_probe["browser_online"]:
            try:
                status = self.get_status()
                report["mcp_live_ok"] = True
                report["status"] = status
                report["ready"] = True
                report["error"] = None
            except Exception as exc:
                report["error"] = str(exc)
        return report

    def get_status(self) -> dict[str, Any]:
        return self.call_mcp("bam_get_status", {})

    def get_schema(self, platform: str | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"platform": platform} if platform else {}
        return self.call_mcp("bam_get_schema", args)

    def manage_accounts(self, action: str, **kwargs: Any) -> dict[str, Any]:
        args: dict[str, Any] = {"action": action}
        for k, v in kwargs.items():
            if v is not None:
                args[k] = v
        return self.call_mcp("bam_manage_accounts", args)

    def get_logs(self, limit: int = 60) -> dict[str, Any]:
        return self.call_mcp("bam_get_logs", {"limit": limit})

    def list_accounts(
        self,
        platform: str = "all",
        include_disabled: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"platform": platform}
        if include_disabled:
            args["includeDisabled"] = True
        return self.call_mcp("bam_list_accounts", args)

    def ensure_ready_accounts(self, platform: str, min_credits: int = 0) -> list[dict[str, Any]]:
        """Verify at least 1 ready account (and credit sufficiency when reported) exists for `platform`."""
        resp = self.list_accounts(platform=platform, include_disabled=False)
        sig = detect_human_action_signal(resp)
        if sig is not None:
            raise sig

        known_platforms = (
            "flow",
            "nanobanana",
            "dreamina",
            "higgsfield",
            "colab",
            "runninghub",
            "muses",
            "gpt",
        )
        plat_key = (platform or "").strip().lower()
        accounts: list[dict[str, Any]] = []
        raw_accts = resp.get("accounts")
        if isinstance(raw_accts, list):
            accounts = [a for a in raw_accts if isinstance(a, dict)]
        elif isinstance(raw_accts, dict):
            plat_list = raw_accts.get(platform) or raw_accts.get(plat_key)
            if (not isinstance(plat_list, list) or not plat_list) and plat_key == "nanobanana":
                flow_list = raw_accts.get("flow")
                if isinstance(flow_list, list):
                    plat_list = flow_list
            if isinstance(plat_list, list):
                accounts = [a for a in plat_list if isinstance(a, dict)]
            else:
                for val in raw_accts.values():
                    if isinstance(val, list):
                        accounts.extend(a for a in val if isinstance(a, dict))
        elif plat_key == "all":
            for key in known_platforms:
                plat_list = resp.get(key)
                if isinstance(plat_list, list):
                    accounts.extend(a for a in plat_list if isinstance(a, dict))
            if not accounts and isinstance(resp.get("items"), list):
                accounts = [a for a in resp["items"] if isinstance(a, dict)]
        else:
            plat_list = resp.get(platform)
            if plat_list is None and plat_key != platform:
                plat_list = resp.get(plat_key)
            if (not isinstance(plat_list, list) or not plat_list) and plat_key == "nanobanana":
                flow_list = resp.get("flow")
                if isinstance(flow_list, list):
                    plat_list = flow_list
            if isinstance(plat_list, list):
                accounts = [a for a in plat_list if isinstance(a, dict)]
            elif isinstance(resp.get("items"), list):
                accounts = [a for a in resp["items"] if isinstance(a, dict)]

        ready_accounts = [a for a in accounts if self._account_is_ready(a)]
        if not ready_accounts:
            raise HumanActionRequired(
                f"平台 {platform!r} 当前可用/已登录账号数为 0（共 {len(accounts)} 个账号）",
                instructions=(
                    f"请在可见火狐浏览器窗口中启用并登录至少 1 个 {platform} 账号，"
                    "如遇 Google 2FA 或人机验证请人工完成后，再点击继续/resume。"
                ),
                category="account_auth",
                failure_code="no_ready_accounts",
                raw={"platform": platform, "account_count": len(accounts)},
            )
        if min_credits > 0:
            numeric_credits = [
                int(a["credits"])
                for a in ready_accounts
                if isinstance(a.get("credits"), (int, float))
            ]
            if numeric_credits and max(numeric_credits) < min_credits:
                raise HumanActionRequired(
                    f"平台 {platform!r} 就绪账号单号最高积分仅 {max(numeric_credits)}，不足以提交单段所需 {min_credits} 点任务",
                    instructions="请在火狐浏览器中切换到积分充足的账号，或缩短分段时长（如 720p 3点/秒，免费号最长 10 秒）后重试。",
                    category="insufficient_credits",
                    failure_code="insufficient_credits",
                    raw={"platform": platform, "max_credits": max(numeric_credits), "required_credits": min_credits},
                )
        return self.sort_accounts_by_soonest_refresh(ready_accounts, min_credits=min_credits)

    @staticmethod
    def _parse_refresh_hint_ms(text: str, now_ms: float) -> float:
        import datetime as _dt
        if not text:
            return float("inf")
        base = _dt.datetime.fromtimestamp(now_ms / 1000.0)
        today_start = _dt.datetime(base.year, base.month, base.day).timestamp() * 1000.0
        best = float("inf")

        def _try(y: int, m: int, d: int) -> None:
            nonlocal best
            try:
                ts = _dt.datetime(y, m, d).timestamp() * 1000.0
            except ValueError:
                return
            if today_start <= ts < best:
                best = ts

        for mm in re.finditer(r"\b(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?", text):
            _try(int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))
        for mm in re.finditer(r"(?<!\d)(\d{1,2})[月./-](\d{1,2})[日号]?(?!\d)", text):
            m, d = int(mm.group(1)), int(mm.group(2))
            if 1 <= m <= 12 and 1 <= d <= 31:
                _try(base.year, m, d)
                try:
                    if _dt.datetime(base.year, m, d).timestamp() * 1000.0 < today_start:
                        _try(base.year + 1, m, d)
                except ValueError:
                    pass
        for mm in re.finditer(r"(?<!\d)(\d{1,2})[号日]", text):
            d = int(mm.group(1))
            if 1 <= d <= 31:
                _try(base.year, base.month, d)
                try:
                    if _dt.datetime(base.year, base.month, d).timestamp() * 1000.0 < today_start:
                        ny, nm = (base.year + 1, 1) if base.month == 12 else (base.year, base.month + 1)
                        _try(ny, nm, d)
                except ValueError:
                    pass
        return best

    @classmethod
    def sort_accounts_by_soonest_refresh(
        cls,
        accounts: list[dict[str, Any]],
        *,
        now_ts: float | None = None,
        min_credits: int = 0,
    ) -> list[dict[str, Any]]:
        """Sort ready accounts by soonest upcoming credit refresh -> sufficient credits -> longest idle."""
        import datetime as _dt
        cur_ms = float(now_ts * 1000.0) if now_ts is not None else (time.time() * 1000.0)

        def _eff_refresh_ms(a: dict[str, Any]) -> float:
            best = float("inf")
            nra = a.get("nextRefreshAt")
            if isinstance(nra, (int, float)) and nra >= cur_ms - 60_000:
                best = min(best, float(nra))
            ra = str(a.get("refreshAt") or "").strip()
            if re.match(r"^\d{1,2}:\d{2}$", ra):
                hh, mm = map(int, ra.split(":"))
                if 0 <= hh < 24 and 0 <= mm < 60:
                    base = _dt.datetime.fromtimestamp(cur_ms / 1000.0)
                    cand = base.replace(hour=hh, minute=mm, second=0, microsecond=0) + _dt.timedelta(minutes=2)
                    if cand.timestamp() * 1000.0 <= cur_ms:
                        cand += _dt.timedelta(days=1)
                    best = min(best, cand.timestamp() * 1000.0)
            hint_text = " ".join(str(a.get(k) or "") for k in ("groupName", "name", "note"))
            hint_ms = cls._parse_refresh_hint_ms(hint_text, cur_ms)
            if hint_ms < best:
                best = hint_ms
            return best

        def _sort_key(a: dict[str, Any]) -> tuple[int, float, int, float]:
            cred = a.get("credits")
            has_enough = (
                0 if (min_credits <= 0 or not isinstance(cred, (int, float)) or int(cred) >= min_credits) else 1
            )
            idle = float(a.get("lastUsed") or 0.0)
            cred_rank = -(int(cred) if isinstance(cred, (int, float)) else 50)
            return (has_enough, _eff_refresh_ms(a), cred_rank, idle)

        return sorted(accounts, key=_sort_key)

    @staticmethod
    def estimate_flow_credits(payload: dict[str, Any]) -> int:
        """Estimate maximum per-segment credit cost for a Flow submission payload."""
        if str(payload.get("platform") or "").lower() != "flow":
            return 0
        model = str(payload.get("model") or "Omni 1.2 Flash")
        if "veo" in model.lower():
            return 10
        segs = payload.get("segments") or [payload]
        max_need = 0
        for s in segs:
            if not isinstance(s, dict):
                continue
            res = str(s.get("resolution") or payload.get("resolution") or "720p").lower()
            rate = 1 if res == "360p" else 3
            raw_dur = s.get("duration") or payload.get("duration") or "8秒"
            m = re.search(r"(\d+)", str(raw_dur))
            sec = int(m.group(1)) if m else 8
            max_need = max(max_need, sec * rate)
        return max_need

    @staticmethod
    def _account_is_ready(acct: dict[str, Any]) -> bool:
        if acct.get("enabled") is False:
            return False
        if acct.get("needsLogin") is True or acct.get("loginExpired") is True:
            return False
        if acct.get("errorCategory") == "account_auth":
            return False
        status = str(
            acct.get("status") or acct.get("loginStatus") or acct.get("state") or ""
        ).strip().lower()
        if status in {
            "needs_login",
            "login_expired",
            "loginfailed",
            "login_failed",
            "logged_out",
            "offline",
            "2fa",
            "captcha",
            "disabled",
            "error",
            "banned",
            "suspended",
        }:
            return False
        if acct.get("ready") is True or acct.get("loggedIn") is True:
            return True
        if status in {"ready", "logged_in", "online", "active", "ok", "idle"}:
            return True
        enabled = acct.get("enabled")
        return bool(enabled) if enabled is not None else False

    def submit_batch_http(self, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
        """Submit a validated batch directly over local loopback HTTP (`/api/v1/batches`)."""
        validated = validate_huohu_payload(payload)
        clean_payload = validated.model_dump(mode="json", exclude_none=True)
        cfg = load_local_endpoint_config()
        url = cfg["url"].rstrip("/")
        token = cfg["token"]
        if not token:
            raise HumanActionRequired(
                "未找到本地 AI 控制密钥（~/.flowbrowser/ai-endpoint.json）",
                category="browser_offline",
                failure_code="browser_offline",
            )
        self._pace_before_submit()
        try:
            status_code, out = self._http_request_json(
                url, token, "POST", "/api/v1/batches", clean_payload, timeout_s=timeout_s
            )
        except Exception as exc:
            raise HuohuClientError(f"HTTP POST /api/v1/batches failed: {exc}") from exc
        if status_code >= 400:
            raise HuohuClientError(f"HTTP {status_code}: {out}")
        sig = detect_human_action_signal(out)
        if sig is not None:
            raise sig
        return out if isinstance(out, dict) else {"ok": True, "data": out}

    def submit_tasks(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate payload strictly via `validate_huohu_payload`, then call `bam_submit_tasks`."""
        validated = validate_huohu_payload(payload)
        clean_payload = validated.model_dump(mode="json", exclude_none=True)
        self._pace_before_submit()
        resp = self.call_mcp("bam_submit_tasks", clean_payload)
        sig = detect_human_action_signal(resp)
        if sig is not None:
            raise sig
        return resp

    def get_tasks(
        self,
        *,
        batch_id: str | None = None,
        task_ids: str | list[str] | None = None,
        platform: str | None = None,
        status: str | None = None,
        limit: int = 50,
        wait_seconds: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"limit": limit}
        if batch_id:
            args["batchId"] = batch_id
        if task_ids:
            args["taskIds"] = ",".join(task_ids) if isinstance(task_ids, list) else str(task_ids)
        if platform:
            args["platform"] = platform
        if status:
            args["status"] = status
        if wait_seconds is not None:
            args["waitSeconds"] = wait_seconds
        return self.call_mcp("bam_get_tasks", args)

    def manage_tasks(self, action: str, **kwargs: Any) -> dict[str, Any]:
        args: dict[str, Any] = {"action": action}
        for k, v in kwargs.items():
            if v is not None:
                args[k] = v
        return self.call_mcp("bam_manage_tasks", args)

    def transfer_files(self, files: list[dict[str, Any]]) -> dict[str, Any]:
        if not files:
            raise ValueError("files must not be empty")
        return self.call_mcp("bam_transfer_files", {"files": files})

    def poll_until_complete(
        self,
        *,
        batch_id: str | None = None,
        task_ids: list[str] | None = None,
        timeout_s: float = 900.0,
        poll_interval_s: float = 8.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll `bam_get_tasks` until all tasks finish, fail, or trigger `HumanActionRequired`."""
        deadline = time.monotonic() + timeout_s
        last_resp: dict[str, Any] = {}
        stalled_dl_since: dict[str, float] = {}
        stalled_dl_retried: set[str] = set()
        while True:
            wait_sec = min(20.0, max(0.0, poll_interval_s))
            resp = self.get_tasks(
                batch_id=batch_id,
                task_ids=task_ids,
                limit=200,
                wait_seconds=wait_sec,
            )
            last_resp = resp
            if on_progress is not None:
                on_progress(resp)

            tasks = [t for t in (resp.get("tasks") or []) if isinstance(t, dict)]
            sig = detect_human_action_signal(tasks)
            if sig is not None:
                raise sig

            now_mono = time.monotonic()
            for t in tasks:
                tid = str(t.get("id") or "")
                tstat = str(t.get("status") or "").strip().lower()
                if not tid or tstat in {"done", "completed", "failed", "cancelled", "canceled", "error"}:
                    continue
                msg = " ".join(str(t.get(k) or "") for k in ("statusText", "note", "error", "message"))
                if "下载菜单里没有" in msg:
                    started = stalled_dl_since.setdefault(tid, now_mono)
                    if (now_mono - started) >= 90.0 and tid not in stalled_dl_retried:
                        stalled_dl_retried.add(tid)
                        try:
                            self.manage_tasks("retry", id=tid)
                        except Exception:
                            pass
                else:
                    stalled_dl_since.pop(tid, None)

            terminal_statuses = {"done", "completed", "failed", "cancelled", "canceled", "error"}
            if tasks:
                active = [
                    t
                    for t in tasks
                    if str(t.get("status") or "").strip().lower() not in terminal_statuses
                ]
                if not active:
                    return resp

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for Huohu tasks (batch_id={batch_id!r}, task_ids={task_ids!r})"
                )
            time.sleep(min(poll_interval_s, max(0.5, deadline - time.monotonic())))
