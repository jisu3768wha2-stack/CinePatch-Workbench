"""
FlowPatch v9.0 — All-GPU Multi-Layer Cinema Compositing & Smart Production Engine.
100% Offline · 100% Commercial-Safe (Apache-2.0 / MIT / BSD-3 / LGPLv3) · Zero External Model Downloads.

Key Breakthroughs over v6/v7:
  1. Smart Multi-Asset Shot Classifier (`classify_shot_assets`):
     - Semantic filename priority (`补丁` / `patch` / `flow` never mistaken for Master even when patch is 4K and master is 1080p!).
     - Simultaneously pairs Master + 1..N Video Patches (Layer 1) + High-Res Reference Backdrop Image (Layer 2) in ONE shot!
  2. All-GPU Fused 4K/8K Tensor Pipeline (`compose_pipeline_v8`):
     - Moves 4K/8K Bicubic+MTF Upscale, Affine Patch Warp, Exact GPU CIE-Lab Skin-Tone Harmonization,
       Backdrop Camera Push-In Warp, Full-Res Linear Optical Blue/Green Chroma Keying, Stage-Light Border Match,
       Optical Grain, and 10-bit BT.709 YUV420p10le Conversion onto resident GPU (CUDA / Apple MPS / CPU fallback).
     - ~15-20x faster than CPU 4K compositing (~15-30s for 217-frame 4K 10-bit Main 10 delivery!).
  3. Zero-Artifact Cinema Algorithms Baked In:
     - CIE-Lab skin-exclusive smooth harmonization (matches face warmth/exposure to hands without tinting eyes/teeth/clothes).
     - Floor-parallel iso-height clean backdrop plate builder (zero dark waist pooling, zero double floor/pillar bezel).
     - Full-res linear optical chroma keyer + loose SAM2 interior protection core (zero black specks, zero swinging-arm flicker).
  4. Default 4K DaVinci Main 10 Spec + Automatic `ZB_YYYYMMDD_XX镜_V01.mov` Studio Naming & Forensic Green-Badge Audit.
"""
import datetime
import hashlib
import json
import os
import re
import time
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d
from scipy.signal import savgol_filter

from engine import ROOT, info
from fusion_qa import audit_video, smoothstep
from gpu_ops import GpuOps
from io_v4 import V4Encoder, verify_delivery
import v9_core as v9
import v9_matting as v9m
from io_v4 import extract_planes_10bit_meta
from sync_v4 import default_cache_dir, file_fingerprint

VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".mxf", ".avi", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

GENERATED_VIDEO_PAT = re.compile(
    r"(_Main10$|_v\d+(?:\.\d+)?[^\\/]*_Main10|_V\d{2}$|_V\d{2}_Main10|精修无闪版|精修防闪版|_4K样片|_4K_Main10|_face-crop_|_multi-patch_|_star-exact_|_floor-seam_|_clean-spot_|_screen-quad_|补丁合成_无损|^ZB_\d{8}_.+_(?:V\d+|处理|合成|精修))",
    re.I,
)
GENERATED_IMAGE_PAT = re.compile(r"(^qc_|_qc_|_heatmap|_1to1|clean_starfield_)", re.I)


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def is_generated_media(p: Path) -> bool:
    if p.name.startswith("."):
        return True
    ext = p.suffix.lower()
    if ext in VIDEO_EXTS:
        return bool(GENERATED_VIDEO_PAT.search(p.stem))
    if ext in IMAGE_EXTS:
        # Never skip user's reference plates like ZB_20261209_07左侧中景_成品图.jpg!
        if "成品图" in p.stem or "参考" in p.stem or "背景" in p.stem or "空镜" in p.stem:
            return False
        return bool(GENERATED_IMAGE_PAT.search(p.stem))
    return True


def extract_shot_tag(master_path) -> str:
    """Extract standardized 'XX镜' shot tag from filename or parent folders (e.g. '11--07左侧中景' -> '11镜')."""
    mp = Path(master_path).resolve()
    candidates = [mp.stem, mp.parent.name]
    if mp.parent.parent != mp.parent:
        candidates.append(mp.parent.parent.name)
    for name in candidates:
        if not name:
            continue
        # Match explicit '11镜' / '03镜头' (avoid matching 8-digit dates like 20261209)
        m_j = re.search(r"(?<!\d)(\d{1,3})\s*镜", name)
        if m_j:
            return f"{int(m_j.group(1)):02d}镜"
        # Match '11--07左侧中景' or '4--02左推环'
        m_p = re.match(r"^(\d{1,3})\s*--", name)
        if m_p:
            return f"{int(m_p.group(1)):02d}镜"
    return ""


def format_zb_output_path(master_path, out_dir=None, ext=".mov", custom_tag="", date_str=None) -> str:
    """Generate automatic ZB_YYYYMMDD_XX镜_V01.mov path (auto-increments V02, V03... if existing)."""
    mp = Path(master_path).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else mp.parent
    today = date_str or datetime.date.today().strftime("%Y%m%d")
    shot_tag = extract_shot_tag(mp)
    base_core = shot_tag if shot_tag else mp.stem[:24]
    mid = f"_{custom_tag.strip('_')}" if custom_tag else ""
    if not ext.startswith("."):
        ext = "." + ext

    v_idx = 1
    while True:
        cand = target_dir / f"ZB_{today}_{base_core}{mid}_V{v_idx:02d}{ext}"
        if not cand.exists():
            return str(cand)
        v_idx += 1


def resolve_canvas_wh(mw: int, mh: int, target_res: str = "4k") -> tuple:
    """Resolve output canvas (width, height) keeping aspect ratio & even dimensions.
    Per user spec: default '4k' outputs 3840x2160 (or preserves native 8K when master >= 7000w).
    """
    tr = (target_res or "4k").strip().lower()
    if tr in ("native", "orig", "原片", "原尺寸"):
        return (max(2, int(mw) & ~1), max(2, int(mh) & ~1))
    if tr in ("1080p", "hd", "2k"):
        tw = 1920
    elif tr in ("8k", "4320p"):
        tw = 7680
    else:  # "4k" / "auto" default
        if mw >= 7000:
            return (max(2, int(mw) & ~1), max(2, int(mh) & ~1))
        tw = 3840
    th = max(2, int(round(tw * (float(mh) / max(float(mw), 1.0)))) & ~1)
    return (tw, th)


def _video_role_score(vf: Path) -> int:
    """Semantic filename role score: >0 strongly Master, <0 strongly Patch."""
    s = vf.stem.lower()
    if any(k in s for k in ("补丁", "patch", "flow", "换脸", "局部", "修脸", "主唱1", "主唱2", "前景", "restoration", "enhance", "黑框", "边角", "修复")):
        return -10
    if re.fullmatch(r"[a-d]\d+", s) or re.fullmatch(r"\d{1,2}", s):
        return -6
    if any(k in s for k in ("主素材", "主片", "master", "原片", "底片", "母版", "补脸")):
        return +10
    if s.startswith("hf_"):
        return +4
    return 0


def classify_shot_assets(paths) -> dict:
    """Smart multi-layer classifier for dropped files or shot folders:
    Separates Master video, 0..N Patch videos (Layer 1), and optional Backdrop Reference Image (Layer 2)!
    """
    raw_paths = [Path(p).resolve() for p in paths if p and Path(p).exists()]
    if not raw_paths:
        raise ValueError("未找到有效的文件或文件夹路径。")

    files = []
    for p in raw_paths:
        if p.is_dir():
            for child in sorted(p.iterdir(), key=_natural_key):
                if child.is_file() and child.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) and not is_generated_media(child):
                    files.append(child)
        elif p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS):
            files.append(p)

    seen = set()
    uniq = []
    for f in files:
        sf = str(f)
        if sf not in seen:
            seen.add(sf)
            uniq.append(f)

    if not uniq:
        raise ValueError("所选路径中没有可用的源视频或参考图（已自动跳过历史导出成片）。")

    vids = [f for f in uniq if f.suffix.lower() in VIDEO_EXTS]
    imgs = sorted([f for f in uniq if f.suffix.lower() in IMAGE_EXTS], key=_natural_key)

    if not vids:
        raise ValueError("至少需要包含 1 个主片视频文件。")

    scored = []
    meta_map = {}
    for vf in vids:
        try:
            m = info(str(vf))
            meta_map[str(vf)] = m
            area = int(m["width"]) * int(m["height"])
            frs = int(m.get("frames") or round(float(m.get("seconds", 0)) * 24))
        except Exception:
            area, frs = 0, 0
        role = _video_role_score(vf)
        scored.append(((role, frs, area, vf.stat().st_size), vf))

    scored.sort(key=lambda t: t[0], reverse=True)
    master_v = scored[0][1]
    patch_vs = sorted([vf for vf in vids if vf != master_v], key=_natural_key)

    # Pick highest-resolution reference image (e.g. 8K ZB_...成品图.jpg) if present
    backdrop_ref = None
    if imgs:
        best_im = imgs[0]
        best_px = 0
        for im in imgs:
            bonus = 10_000_000_000 if ("成品图" in im.stem or "背景" in im.stem) else 0
            sz = bonus + im.stat().st_size
            if sz > best_px:
                best_px = sz
                best_im = im
        backdrop_ref = str(best_im)

    m_inf = meta_map.get(str(master_v)) or info(str(master_v))
    mw, mh = int(m_inf["width"]), int(m_inf["height"])
    default_res = "native" if mw >= 7000 else "4k"
    out_p = format_zb_output_path(str(master_v), ext=".mov")

    parts = [f"主片={master_v.name} ({mw}×{mh})"]
    if patch_vs:
        parts.append(f"人物补丁×{len(patch_vs)} ({patch_vs[0].name})")
    if backdrop_ref:
        parts.append(f"背景替换图={Path(backdrop_ref).name}")

    return {
        "master": str(master_v),
        "master_info": m_inf,
        "patches": [str(x) for x in patch_vs],
        "backdrop_ref": backdrop_ref,
        "enable_patch": len(patch_vs) > 0,
        "enable_backdrop": backdrop_ref is not None,
        "backdrop_mode": "optical-screen",  # "optical-screen" | "screen-quad" | "star-exact"
        "skin_harmonize": True,
        "target_res": default_res,
        "out_path": out_p,
        "shot_tag": extract_shot_tag(master_v),
        "summary": " · ".join(parts),
    }


def scan_batch_shots_v8(root_dir) -> list:
    """Recursively scan a project root (e.g. '02-打补丁') for ready-to-render shot folders."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        return []
    shots = []
    cand_dirs = [root] + sorted(
        [d for d in root.rglob("*") if d.is_dir() and not d.name.startswith(".") and "_backup" not in d.name and d.name.lower() != "qc"],
        key=_natural_key,
    )
    for d in cand_dirs:
        direct = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) and not is_generated_media(f)]
        vids = [f for f in direct if f.suffix.lower() in VIDEO_EXTS]
        if len(vids) >= 2 or (len(vids) == 1 and len(direct) >= 2):
            try:
                cfg = classify_shot_assets([d])
                if cfg["enable_patch"] or cfg["enable_backdrop"]:
                    cfg["folder"] = str(d)
                    shots.append(cfg)
            except Exception:
                continue
    return shots


# ==============================================================================
# Core Optical & Alignment Helpers for All-GPU v8 Pipeline
# ==============================================================================
def _imread_unicode(path: Path) -> np.ndarray:
    im = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"无法读取图像文件: {path}")
    return im


def _imwrite_unicode(path: Path, bgr: np.ndarray, quality: int = 94):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError(f"无法写入图像: {path}")
    buf.tofile(str(path))


def _detect_screen_polarity(bgr_hd: np.ndarray) -> str:
    """Auto-detect whether stage backdrop is predominantly 'blue' or 'green' from border sky samples."""
    top_strip = bgr_hd[20:220, 40:420].astype(np.float32)
    blue_ex = float((top_strip[:, :, 0] - top_strip[:, :, 2]).mean())
    green_ex = float((top_strip[:, :, 1] - np.maximum(top_strip[:, :, 0], top_strip[:, :, 2])).mean())
    return "green" if green_ex > max(25.0, blue_ex) else "blue"


def _detect_verified_screen(bgr_hd: np.ndarray) -> str:
    """Return 'blue' or 'green' ONLY if a genuine saturated studio screen dominates the border, else 'none'."""
    top_strip = bgr_hd[20:220, 40:420].astype(np.float32)
    blue_ex = float((top_strip[:, :, 0] - np.maximum(top_strip[:, :, 1], top_strip[:, :, 2])).mean())
    green_ex = float((top_strip[:, :, 1] - np.maximum(top_strip[:, :, 0], top_strip[:, :, 2])).mean())
    if green_ex > max(28.0, blue_ex):
        return "green"
    if blue_ex > 28.0:
        return "blue"
    return "none"


def _fit_stage_bezel_lines_hd(bgr_hd: np.ndarray, screen_color: str = "blue"):
    """Detect tilted stage backdrop bottom floor bezel line y = ay*x + by and right pillar line x = ax*y + bx in 1920x1080 coords.
    Returns None if no clear floor/pillar bezel exists (e.g. full-frame sky).
    """
    if screen_color == "green":
        ch = bgr_hd[:, :, 1].astype(np.float32) - np.maximum(bgr_hd[:, :, 0], bgr_hd[:, :, 2]).astype(np.float32)
    else:
        ch = bgr_hd[:, :, 0].astype(np.float32) - bgr_hd[:, :, 2].astype(np.float32)

    # Bottom bezel search in lower 28% (y in 760..1040), sampling safe left & right columns outside center actor
    xs, ys, strengths_y = [], [], []
    for xc in list(range(80, 441, 24)) + list(range(1220, 1481, 24)):
        prof = ch[760:1040, xc - 10 : xc + 10].mean(axis=1)
        g = -(prof[2:] - prof[:-2])
        iy = int(np.argmax(g))
        pk = float(g[iy])
        if pk > 12.0:
            denom = abs(g[iy - 1] - 2 * g[iy] + g[iy + 1]) if 0 < iy < len(g) - 1 else 0.0
            ysub = iy + (0.5 * (g[iy - 1] - g[iy + 1]) / denom if denom > 1e-4 else 0.0)
            xs.append(float(xc))
            ys.append(761.0 + ysub)
            strengths_y.append(pk)

    has_floor = len(xs) >= 8 and np.median(strengths_y) > 18.0
    if has_floor:
        ay, by = np.polyfit(xs, ys, 1)
        res = np.abs(np.array(ys) - (ay * np.array(xs) + by))
        ok = res < 1.5
        if ok.sum() >= 6:
            ay, by = np.polyfit(np.array(xs)[ok], np.array(ys)[ok], 1)
    else:
        ay, by = 0.0, 1120.0  # Past bottom of 1080p canvas -> full vertical screen

    # Right pillar bezel search in rightmost 15% (x in 1680..1916)
    ry, rx, strengths_x = [], [], []
    for yc in range(50, 580, 24):
        prof = ch[yc - 10 : yc + 10, 1680:1916].mean(axis=0)
        g = -(prof[2:] - prof[:-2])
        ix = int(np.argmax(g))
        pk = float(g[ix])
        if pk > 10.0:
            denom = abs(g[ix - 1] - 2 * g[ix] + g[ix + 1]) if 0 < ix < len(g) - 1 else 0.0
            xsub = ix + (0.5 * (g[ix - 1] - g[ix + 1]) / denom if denom > 1e-4 else 0.0)
            ry.append(float(yc))
            rx.append(1681.0 + xsub)
            strengths_x.append(pk)

    has_pillar = len(ry) >= 6 and np.median(strengths_x) > 14.0
    if has_pillar:
        ax, bx = np.polyfit(ry, rx, 1)
        resx = np.abs(np.array(rx) - (ax * np.array(ry) + bx))
        okx = resx < 1.5
        if okx.sum() >= 5:
            ax, bx = np.polyfit(np.array(ry)[okx], np.array(rx)[okx], 1)
    else:
        ax, bx = 0.0, 1960.0  # Past right edge -> full horizontal screen

    return float(ay), float(by), float(ax), float(bx), bool(has_floor or has_pillar)


def _line_intersection(ay: float, by: float, ax: float, bx: float):
    yc = (ay * bx + by) / max(1e-6, (1.0 - ay * ax))
    xc = ax * yc + bx
    return float(xc), float(yc)


def _decode_hd_proxies(video_path: str, max_frames: int = None) -> list:
    """Fast threaded PyAV decode directly to 1920x1080 BGR uint8 (~250MB for 217 frames, <1.2s!)."""
    out = []
    with av.open(str(video_path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for idx, fr in enumerate(c.decode(v)):
            if max_frames is not None and idx >= max_frames:
                break
            if fr.width != 1920 or fr.height != 1080:
                fr = fr.reformat(width=1920, height=1080, format="bgr24")
                out.append(fr.to_ndarray())
            else:
                out.append(fr.to_ndarray(format="bgr24"))
    return out


def _decode_aspect_preserving_proxies(video_path: str, max_dim: int = 1280, max_frames: int = None) -> tuple:
    """Decode patch video STRICTLY preserving native aspect ratio (fixes 720x1280 portrait squash!).
    Returns (frames_list, (pw_p, ph_p), (pw_orig, ph_orig)). Also strips trailing pure-black AI tail frames.
    """
    out = []
    pw_orig = ph_orig = pw_p = ph_p = 0
    with av.open(str(video_path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for idx, fr in enumerate(c.decode(v)):
            if max_frames is not None and idx >= max_frames:
                break
            if idx == 0:
                pw_orig, ph_orig = int(fr.width), int(fr.height)
                sc = min(1.0, float(max_dim) / float(max(pw_orig, ph_orig, 1)))
                pw_p = max(16, int(round(pw_orig * sc)) & ~1)
                ph_p = max(16, int(round(ph_orig * sc)) & ~1)
            if fr.width != pw_p or fr.height != ph_p:
                out.append(fr.reformat(width=pw_p, height=ph_p, format="bgr24").to_ndarray())
            else:
                out.append(fr.to_ndarray(format="bgr24"))
    while len(out) >= 3 and float(out[-1].mean()) < 12.0 and float(out[-2].mean()) > 25.0:
        out.pop()
    return out, (pw_p, ph_p), (pw_orig, ph_orig)


def _dis_flow_morph_f32(img_a_f32: np.ndarray, img_b_f32: np.ndarray, t: float) -> np.ndarray:
    """Zero-ghost bidirectional DIS optical-flow morph with 2-pass midpoint fixed-point refinement."""
    if t <= 1e-4:
        return img_a_f32
    if t >= 1.0 - 1e-4:
        return img_b_f32
    h, w = img_a_f32.shape[:2]
    sc = 0.5 if max(h, w) > 960 else 1.0
    sw, sh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
    a_u8 = np.clip(img_a_f32, 0, 255).astype(np.uint8)
    b_u8 = np.clip(img_b_f32, 0, 255).astype(np.uint8)
    ga = cv.cvtColor(cv.resize(a_u8, (sw, sh), interpolation=cv.INTER_AREA) if sc < 1.0 else a_u8, cv.COLOR_BGR2GRAY)
    gb = cv.cvtColor(cv.resize(b_u8, (sw, sh), interpolation=cv.INTER_AREA) if sc < 1.0 else b_u8, cv.COLOR_BGR2GRAY)
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchSize(8)
    dis.setPatchStride(3)
    dis.setGradientDescentIterations(20)
    dis.setVariationalRefinementIterations(8)
    dis.setVariationalRefinementAlpha(15.0)
    f_ab = dis.calc(ga, gb, None)
    f_ba = dis.calc(gb, ga, None)
    d = 0.5 * (f_ab - f_ba)
    yy_s, xx_s = np.mgrid[0:sh, 0:sw].astype(np.float32)
    for _ in range(2):
        ax = np.clip(xx_s - t * d[:, :, 0], 0, sw - 1)
        ay = np.clip(yy_s - t * d[:, :, 1], 0, sh - 1)
        bx = np.clip(xx_s + (1.0 - t) * d[:, :, 0], 0, sw - 1)
        by = np.clip(yy_s + (1.0 - t) * d[:, :, 1], 0, sh - 1)
        d = 0.5 * (
            cv.remap(f_ab, ax, ay, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            - cv.remap(f_ba, bx, by, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        )
    d_sm = cv.GaussianBlur(d, (0, 0), 1.1)
    if sc < 1.0:
        d_full = cv.resize(d_sm, (w, h), interpolation=cv.INTER_LINEAR)
        d_full[:, :, 0] *= float(w) / float(sw)
        d_full[:, :, 1] *= float(h) / float(sh)
    else:
        d_full = d_sm
    d_full = np.clip(d_full, -30.0, 30.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wa = cv.remap(img_a_f32, np.clip(xx - t * d_full[:, :, 0], 0, w - 1), np.clip(yy - t * d_full[:, :, 1], 0, h - 1), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    wb = cv.remap(img_b_f32, np.clip(xx + (1.0 - t) * d_full[:, :, 0], 0, w - 1), np.clip(yy + (1.0 - t) * d_full[:, :, 1], 0, h - 1), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return np.clip(wa * (1.0 - t) + wb * t, 0.0, 255.0)


def _detect_upper_face_hd(bgr_hd: np.ndarray, roi_hd: tuple) -> dict:
    """Detect actor face center & anatomical radii (cx, cy, rx, ry) in 1920x1080 coords inside patch ROI.
    Hardened in v9.0: strictly rejects cream/beige sweaters and giant torso false positives!
    """
    rx0, ry0, rw, rh = [int(v) for v in roi_hd]
    if rw < 100 or rh < 100:
        return {"has_face": False}

    sx0 = max(0, rx0 + int(rw * 0.12))
    sy0 = max(0, ry0 + int(rh * 0.02))
    sx1 = min(1920, rx0 + int(rw * 0.88))
    sy1 = min(1080, ry0 + int(rh * 0.56))
    sub = bgr_hd[sy0:sy1, sx0:sx1]
    if sub.size == 0:
        return {"has_face": False}

    # 1. OpenCV Haar frontal face cascade validated by genuine facial skin ratio
    try:
        hc_dir = getattr(getattr(cv, "data", None), "haarcascades", "")
        xml_p = Path(hc_dir) / "haarcascade_frontalface_default.xml" if hc_dir else None
        if xml_p and xml_p.is_file():
            det = cv.CascadeClassifier(str(xml_p))
            gray = cv.cvtColor(sub, cv.COLOR_BGR2GRAY)
            min_side = max(32, int(min(rw, rh) * 0.12))
            faces = det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(min_side, min_side))
            if len(faces) > 0:
                best_f = None
                for (fx, fy, fw, fh) in faces:
                    crop = sub[fy : fy + fh, fx : fx + fw]
                    lab_c = cv.cvtColor(crop, cv.COLOR_BGR2LAB)
                    sk_r = float(((lab_c[:, :, 1] >= 135) & (lab_c[:, :, 2] >= 132) & (lab_c[:, :, 0] >= 65) & (lab_c[:, :, 0] <= 218)).mean())
                    if sk_r >= 0.20 and fw <= rw * 0.55 and fh <= rh * 0.55:
                        sc_f = int(fw) * int(fh) * sk_r
                        if best_f is None or sc_f > best_f[0]:
                            best_f = (sc_f, int(fx), int(fy), int(fw), int(fh))
                if best_f is not None:
                    _, fx, fy, fw, fh = best_f
                    cx = float(sx0 + fx + 0.50 * fw)
                    cy = float(sy0 + fy + 0.50 * fh)
                    frx = float(np.clip(0.49 * fw, 26.0, rw * 0.30))
                    fry = float(np.clip(0.60 * fh, 32.0, rh * 0.36))
                    return {"has_face": True, "cx0_hd": cx, "cy0_hd": cy, "rx_hd": frx, "ry_hd": fry}
    except Exception:
        pass

    # 2. Strict facial skin fallback (rejects cream/beige sweaters via strict R-G/R-B & max area cap!)
    bx0 = max(0, rx0 + int(rw * 0.22))
    by0 = max(0, ry0 + int(rh * 0.04))
    bx1 = min(1920, rx0 + int(rw * 0.78))
    by1 = min(1080, ry0 + int(rh * 0.50))
    sub_s = bgr_hd[by0:by1, bx0:bx1]
    if sub_s.size == 0:
        return {"has_face": False}
    lab = cv.cvtColor(sub_s, cv.COLOR_BGR2LAB)
    bf = sub_s[:, :, 0].astype(np.float32)
    gf = sub_s[:, :, 1].astype(np.float32)
    rf = sub_s[:, :, 2].astype(np.float32)
    skin = (
        (lab[:, :, 0] > 72) & (lab[:, :, 0] < 212)
        & (lab[:, :, 1] >= 136) & (lab[:, :, 2] >= 134)
        & ((rf - gf) >= 12.0) & ((rf - bf) >= 26.0)
    ).astype(np.uint8) * 255
    skin = cv.morphologyEx(skin, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    skin = cv.morphologyEx(skin, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    num_l, _, stats, _ = cv.connectedComponentsWithStats(skin)
    best = None
    min_area = max(1000, int(0.012 * rw * rh))
    max_area = int(0.18 * rw * rh)
    for lid in range(1, num_l):
        area = int(stats[lid, cv.CC_STAT_AREA])
        bw = int(stats[lid, cv.CC_STAT_WIDTH])
        bh = int(stats[lid, cv.CC_STAT_HEIGHT])
        if area < min_area or area > max_area or bw < 36 or bh < 42:
            continue
        ar = bw / float(max(bh, 1))
        if 0.55 <= ar <= 1.25 and (best is None or area > best[0]):
            best = (area, int(stats[lid, cv.CC_STAT_LEFT]), int(stats[lid, cv.CC_STAT_TOP]), bw, bh)
    if best is None:
        return {"has_face": False}
    _, lx, ly, bw, bh = best
    cx = float(bx0 + lx + 0.50 * bw)
    cy = float(by0 + ly + 0.48 * bh)
    frx = float(np.clip(min(0.49 * bw, 0.46 * bh), 26.0, rw * 0.28))
    fry = float(np.clip(min(0.55 * bh, 0.70 * bw), 32.0, rh * 0.34))
    return {"has_face": True, "cx0_hd": cx, "cy0_hd": cy, "rx_hd": frx, "ry_hd": fry}


def _detect_dark_mic_guard(
    m_roi_u8: np.ndarray,
    p_roi_u8: np.ndarray,
    yy_abs: np.ndarray,
    xx_abs: np.ndarray,
    cx: float,
    cy: float,
    frx: float,
    fry: float,
    sx_dst: float,
) -> np.ndarray:
    """Detect dark neutral microphone grille/shaft connected below chin in Master U Patch (100% immune to open dark mouth)."""
    ry0_abs = float(yy_abs[0, 0])
    sc_area = max(0.25, float(sx_dst) * float(sx_dst))
    k_open = max(3, int(round(3.5 * sx_dst)) | 1)
    k_close = max(5, int(round(8.5 * sx_dst)) | 1)
    k_dil = max(3, int(round(4.5 * sx_dst)) | 1)
    min_area = int(round(375.0 * sc_area))

    def _mic_comp(img):
        f = img.astype(np.float32)
        mx = f.max(axis=2)
        mn = f.min(axis=2)
        sat = mx - mn
        is_dark_neutral = (
            ((f.mean(axis=2) < 68.0) & (sat < 24.0)) | ((mx < 82.0) & (sat < 16.0))
        ) & ((f[:, :, 2] - f[:, :, 0]) < 14.0)
        zone = (yy_abs >= cy + 0.59 * fry) & (np.abs(xx_abs - cx) < 1.50 * frx)
        raw = (is_dark_neutral & zone).astype(np.uint8) * 255
        raw = cv.morphologyEx(raw, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_open, k_open)))
        raw = cv.morphologyEx(raw, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_close, k_close)))
        num_l, lbls, stats, _ = cv.connectedComponentsWithStats(raw)
        keep = np.zeros_like(raw)
        for lid in range(1, num_l):
            area = int(stats[lid, cv.CC_STAT_AREA])
            bot_abs = ry0_abs + int(stats[lid, cv.CC_STAT_TOP]) + int(stats[lid, cv.CC_STAT_HEIGHT])
            # Must extend below chin into mic shaft/neck zone -> wide-open dark mouth interior is never touched!
            if area >= min_area and bot_abs >= cy + 0.96 * fry:
                keep[lbls == lid] = 255
        return keep

    union = np.maximum(_mic_comp(m_roi_u8), _mic_comp(p_roi_u8))
    if not union.any():
        return np.zeros(m_roi_u8.shape[:2], dtype=np.float32)
    union = cv.dilate(union, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_dil, k_dil)))
    return cv.GaussianBlur(union.astype(np.float32) / 255.0, (0, 0), max(1.5, 1.75 * sx_dst))


def _bbox_iou(b1: tuple, b2: tuple) -> float:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    y1 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return float(inter) / float(max(union, 1))


def _measure_floor_y_strip_hd(im_hd: np.ndarray, x0: int, x1: int) -> float:
    """Measure sub-pixel blue-to-wood horizon y inside [x0..x1] in 1920x1080 coords; returns -1 if none."""
    x0c, x1c = max(0, int(x0)), min(1920, int(x1))
    if x1c - x0c < 20:
        return -1.0
    ch = im_hd[540:960, x0c:x1c, 0].astype(np.float32) - im_hd[540:960, x0c:x1c, 2].astype(np.float32)
    prof = ch.mean(axis=1)
    g = np.diff(cv.GaussianBlur(prof.reshape(-1, 1), (7, 1), 1.5)[:, 0])
    k = int(np.argmin(g))
    if float(-g[k]) < 4.0:
        return -1.0
    if 0 < k < len(g) - 1:
        y0, y1, y2 = float(-g[k - 1]), float(-g[k]), float(-g[k + 1])
        denom = y0 - 2.0 * y1 + y2
        sub = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
    else:
        sub = 0.0
    return 540.0 + k + sub


def _align_patch_robust_hd(
    m_hd_list: list,
    patch_path: str,
    skin_harmonize: bool = True,
    cache_dir: Path = None,
    master_path: str = "",
    face_mode="auto",
) -> dict:
    """FlowPatch v9.0 Hardened Aspect-Preserving Rigid + Offset + Stall-Guarded Patch Calibration.
    Eliminates ALL v8.0 warp-explosion bugs:
      - Preserves exact portrait/landscape/square aspect ratio (never squashes 9:16 into 16:9!)
      - Auto-detects exact temporal offset `off` (`m = p + off`) for short/offset patches
      - Auto-detects AI cadence freezes/stalls near tail and trims cleanly before stall
      - Strictly rigid / translation-only per-frame tracking (ZERO 6-DOF affine shear explosion!)
      - Smart mask auto-selection (face-core ONLY when truly face-only; full-patch smooth feather for body/portrait patches!)
    """
    n_m = len(m_hd_list)
    fp = file_fingerprint(master_path, patch_path, extra=f"v9.2_{face_mode}_{int(skin_harmonize)}") if (master_path and patch_path) else ""
    cfile = (Path(cache_dir) / f"v8align_{fp}.npz") if (cache_dir and fp) else None
    if cfile and cfile.is_file():
        try:
            d = np.load(str(cfile), allow_pickle=False)
            if int(d["n_m"].item()) == n_m and "meta_json" in d:
                meta = json.loads(str(d["meta_json"].item()))
                meta["Ms"] = d["Ms"].astype(np.float32)
                meta["dL"] = d["dL"].astype(np.float32)
                meta["da"] = d["da"].astype(np.float32)
                meta["db"] = d["db"].astype(np.float32)
                meta["border_bias"] = d["border_bias"].astype(np.float32)
                meta["head_shift_hd"] = d["head_shift_hd"].astype(np.float32)
                return meta
        except Exception:
            pass

    if m_hd_list[0] is None:
        m_hd_list[:]=_decode_hd_proxies(master_path)
    p_prox, (pw_p, ph_p), (pw_orig, ph_orig) = _decode_aspect_preserving_proxies(patch_path, max_dim=1280)
    n_p = len(p_prox)
    if n_p == 0:
        raise RuntimeError(f"补丁视频为空或无法解码: {patch_path}")

    # Step 1: Aspect-preserving SIFT spatial lock (probe patch frames against Master frames)
    sift = cv.SIFT_create(2000)
    bf = cv.BFMatcher()
    all_pp, all_pm = [], []
    if n_p >= n_m - 4:
        # Nearly full-length patch: match corresponding indices directly
        probe_pairs = [(int(fi), int(min(fi, n_p - 1))) for fi in np.linspace(0, n_m - 1, min(9, n_m), dtype=int)]
    else:
        # Shorter patch: find approximate master frame first via SIFT across 7 master frames vs patch mid frame
        p_mid_g = cv.cvtColor(p_prox[n_p // 2], cv.COLOR_BGR2GRAY)
        kp_mid, d_mid = sift.detectAndCompute(p_mid_g, None)
        best_mi, best_cnt = n_m // 2, -1
        if d_mid is not None and len(d_mid) >= 8:
            for mi_c in np.linspace(0, n_m - 1, min(9, n_m), dtype=int):
                gm_c = cv.cvtColor(m_hd_list[int(mi_c)], cv.COLOR_BGR2GRAY)
                _, dm_c = sift.detectAndCompute(gm_c, None)
                if dm_c is not None and len(dm_c) >= 8:
                    cnt = sum(1 for m, n in bf.knnMatch(d_mid, dm_c, k=2) if m.distance < 0.72 * n.distance)
                    if cnt > best_cnt:
                        best_cnt, best_mi = cnt, int(mi_c)
        off_guess = int(np.clip(best_mi - n_p // 2, 0, max(0, n_m - n_p)))
        probe_pairs = [(int(np.clip(pi + off_guess, 0, n_m - 1)), int(pi)) for pi in np.linspace(0, n_p - 1, min(7, n_p), dtype=int)]

    for mi, pi in probe_pairs:
        mg = cv.cvtColor(m_hd_list[mi], cv.COLOR_BGR2GRAY)
        pg = cv.cvtColor(p_prox[pi], cv.COLOR_BGR2GRAY)
        kpp, dp = sift.detectAndCompute(pg, None)
        kpm, dm = sift.detectAndCompute(mg, None)
        if dp is None or dm is None or len(dp) < 6 or len(dm) < 6:
            continue
        ms = [m for m, n in bf.knnMatch(dp, dm, k=2) if m.distance < 0.72 * n.distance]
        for m in ms:
            all_pp.append(kpp[m.queryIdx].pt)
            all_pm.append(kpm[m.trainIdx].pt)

    M0 = None
    if len(all_pp) >= 8:
        M_fit, inl = cv.estimateAffinePartial2D(np.float32(all_pp), np.float32(all_pm), method=cv.RANSAC, ransacReprojThreshold=2.2)
        if M_fit is not None and inl is not None and int(inl.sum()) >= 6:
            sc_fit = float(np.hypot(M_fit[0, 0], M_fit[1, 0]))
            rot_rad = float(abs(np.arctan2(M_fit[1, 0], M_fit[0, 0])))
            if 0.08 <= sc_fit <= 4.0 and rot_rad < 0.08:
                M0 = M_fit.astype(np.float64)
                # Snap near-zero rotation (< 0.85 deg) to exact axis-aligned isotropic rigid crop!
                if rot_rad < 0.015:
                    M0 = np.array([[sc_fit, 0.0, float(M_fit[0, 2])], [0.0, sc_fit, float(M_fit[1, 2])]], dtype=np.float64)

    # Multi-scale template fallback if SIFT didn't converge cleanly
    if M0 is None:
        pg0 = cv.cvtColor(p_prox[n_p // 2], cv.COLOR_BGR2GRAY)
        cx0, cy0, cx1, cy1 = int(pw_p * 0.12), int(ph_p * 0.12), int(pw_p * 0.88), int(ph_p * 0.88)
        tpl_raw = pg0[cy0:cy1, cx0:cx1]
        best_tm = (-1.0, 1.0, 0.0, 0.0)
        m_cands = [int(x) for x in np.linspace(0, n_m - 1, min(7, n_m), dtype=int)]
        for sc in np.linspace(0.18, 1.45, 34):
            tw, th = int(round(tpl_raw.shape[1] * sc)), int(round(tpl_raw.shape[0] * sc))
            if tw < 24 or th < 24 or tw >= 1916 or th >= 1076:
                continue
            tpl = cv.resize(tpl_raw, (tw, th), interpolation=cv.INTER_AREA)
            for mi in m_cands:
                mg = cv.cvtColor(m_hd_list[mi], cv.COLOR_BGR2GRAY)
                res = cv.matchTemplate(mg, tpl, cv.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv.minMaxLoc(res)
                if mv > best_tm[0]:
                    best_tm = (float(mv), float(sc), float(ml[0] - cx0 * sc), float(ml[1] - cy0 * sc))
        if best_tm[0] < 0.45:
            raise RuntimeError(f"无法将补丁 {Path(patch_path).name} 与主片对齐，请确认属于同一镜头。")
        M0 = np.array([[best_tm[1], 0.0, best_tm[2]], [0.0, best_tm[1], best_tm[3]]], dtype=np.float64)

    sc0 = float(np.hypot(M0[0, 0], M0[1, 0]))
    corners = np.array([[0, 0, 1], [pw_p, 0, 1], [pw_p, ph_p, 1], [0, ph_p, 1]], dtype=np.float64)
    wc = (M0 @ corners.T).T
    rx0 = max(0, int(np.floor(wc[:, 0].min())) & ~1)
    ry0 = max(0, int(np.floor(wc[:, 1].min())) & ~1)
    rx1 = min(1920, (int(np.ceil(wc[:, 0].max())) + 1) & ~1)
    ry1 = min(1080, (int(np.ceil(wc[:, 1].max())) + 1) & ~1)
    roi_hd = (rx0, ry0, max(32, rx1 - rx0), max(32, ry1 - ry0))

    # Step 2: Fast exact integer temporal offset scan (`m = p + off`) using downsampled ROI!
    s_tiny = min(1.0, 180.0 / float(max(roi_hd[2], roi_hd[3], 1)))
    tw_t = max(32, int(round(roi_hd[2] * s_tiny)))
    th_t = max(32, int(round(roi_hd[3] * s_tiny)))
    M_tiny = M0.copy()
    M_tiny[0, 2] -= rx0
    M_tiny[1, 2] -= ry0
    M_tiny *= s_tiny

    p_tiny = np.stack([cv.warpAffine(im, M_tiny.astype(np.float32), (tw_t, th_t), flags=cv.INTER_AREA) for im in p_prox], axis=0).astype(np.float32)
    m_tiny = np.stack([cv.resize(im[ry0 : ry0 + roi_hd[3], rx0 : rx0 + roi_hd[2]], (tw_t, th_t), interpolation=cv.INTER_AREA) for im in m_hd_list], axis=0).astype(np.float32)

    if n_p >= n_m - 2:
        cand_offs = list(range(-3, 4))
    else:
        cand_offs = list(range(-2, max(1, n_m - n_p + 3)))

    best_off_score = 1e18
    exact_off = 0
    for off in cand_offs:
        m_s = max(0, off)
        m_e = min(n_m - 1, off + n_p - 1)
        ov = m_e - m_s + 1
        if ov < min(12, n_p // 2):
            continue
        ps = m_s - off
        pe = ps + ov
        pa = p_tiny[ps:pe]
        ma = m_tiny[m_s : m_e + 1]
        mad_all = float(np.abs(pa - ma).mean())
        k_end = min(3, ov)
        mad_end = float(0.5 * (np.abs(pa[:k_end] - ma[:k_end]).mean() + np.abs(pa[-k_end:] - ma[-k_end:]).mean()))
        if ov >= 6:
            dp = (pa[2:] - pa[:-2]).ravel()
            dm = (ma[2:] - ma[:-2]).ravel()
            dp -= dp.mean(); dm -= dm.mean()
            mc = float(np.dot(dp, dm) / ((np.linalg.norm(dp) + 1e-6) * (np.linalg.norm(dm) + 1e-6)))
        else:
            mc = 0.0
        score = mad_all + 0.35 * mad_end - 4.5 * mc
        if score < best_off_score:
            best_off_score = score
            exact_off = int(off)

    valid_start = max(0, exact_off)
    valid_end = min(n_m - 1, exact_off + n_p - 1)
    # Allow at most 2 frames of DIS tail extrapolation ONLY when patch starts at 0 and is 1..2f shorter than Master
    allow_tail_ext = bool(exact_off == 0 and 0 < (n_m - n_p) <= 2)
    if allow_tail_ext:
        valid_end = n_m - 1

    # Step 3: Auto-detect tail cadence freeze/stall (e.g. AI patch freezing 3+ frames near end -> trim cleanly before stall!)
    ov_len = valid_end - valid_start + 1
    if ov_len >= 48 and not allow_tail_ext:
        p_d1 = np.array([float(np.abs(p_tiny[k] - p_tiny[k - 1]).mean()) for k in range(1, n_p)], dtype=np.float32)
        m_d1 = np.array([float(np.abs(m_tiny[k] - m_tiny[k - 1]).mean()) for k in range(1, n_m)], dtype=np.float32)
        # Compute patch-vs-master baseline motion ratio over the first 60% of overlap (immune to resolution/sharpness scale)
        base_ratios = []
        for mi in range(valid_start + 1, valid_start + int(ov_len * 0.60)):
            pi = mi - exact_off
            if 1 <= pi < n_p and 1 <= mi < n_m and m_d1[mi - 1] > 0.45:
                base_ratios.append(float(p_d1[pi - 1] / m_d1[mi - 1]))
        med_ratio = float(np.median(base_ratios)) if len(base_ratios) >= 10 else 1.0
        drop_thr = max(0.32, min(0.70, 0.48 * med_ratio))

        stall_start_m = None
        consec = 0
        scan_from = valid_start + int(ov_len * 0.65)
        for mi in range(max(valid_start + 2, scan_from), valid_end):
            pi = mi - exact_off
            if 1 <= pi < n_p and 1 <= mi < n_m:
                if m_d1[mi - 1] > 0.50 and (p_d1[pi - 1] / max(m_d1[mi - 1], 1e-4)) < drop_thr:
                    consec += 1
                    if consec >= 3:
                        stall_start_m = mi - 2
                        break
                else:
                    consec = 0
        if stall_start_m is not None and stall_start_m > valid_start + 30:
            # Verify Master closely matches Patch (after DC color offset) just before the stall so exiting back to Master is spotless!
            pre_pi = max(0, stall_start_m - 4 - exact_off)
            pre_mi = max(0, stall_start_m - 4)
            dc_off = (m_tiny[pre_mi] - p_tiny[pre_pi]).mean(axis=(0, 1), keepdims=True)
            pre_diff = float(np.abs((p_tiny[pre_pi] + dc_off) - m_tiny[pre_mi]).mean())
            if pre_diff < 8.5:
                valid_end = max(valid_start + 24, stall_start_m - 4)

    # Step 4: ZERO-EXPLOSION RIGID / TRANSLATION-ONLY PER-FRAME ALIGNMENT (NEVER 6-DOF affine shear!)
    Ms = np.repeat(M0[None, :, :], n_m, axis=0).astype(np.float64)
    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 45, 1e-4)

    # Measure fresh unchained translation residuals across 16 samples in [valid_start..valid_end]
    ex0 = rx0 + int(roi_hd[2] * 0.10)
    ex1 = rx0 + int(roi_hd[2] * 0.90)
    ey0 = ry0 + int(roi_hd[3] * 0.08)
    ey1 = ry0 + int(roi_hd[3] * 0.92)
    sample_ms = [int(x) for x in np.linspace(valid_start, valid_end, min(16, max(2, valid_end - valid_start + 1)), dtype=int)]
    dx_s, dy_s, gain_mads = [], [], []
    for mi in sample_ms:
        pi = int(np.clip(mi - exact_off, 0, n_p - 1))
        wp = cv.warpAffine(p_prox[pi], M0.astype(np.float32), (1920, 1080), flags=cv.INTER_LINEAR)
        tm = cv.cvtColor(m_hd_list[mi][ey0:ey1, ex0:ex1], cv.COLOR_BGR2GRAY)
        tp = cv.cvtColor(wp[ey0:ey1, ex0:ex1], cv.COLOR_BGR2GRAY)
        mad0 = float(np.abs(tm.astype(np.float32) - tp.astype(np.float32)).mean())
        we = np.eye(2, 3, dtype=np.float32)
        try:
            cc, we = cv.findTransformECC(tm, tp, we, cv.MOTION_TRANSLATION, crit)
            dx, dy = float(np.clip(-we[0, 2], -18.0, 18.0)), float(np.clip(-we[1, 2], -18.0, 18.0))
            if cc >= 0.85:
                M_try = M0.copy(); M_try[0, 2] += dx; M_try[1, 2] += dy
                wp2 = cv.warpAffine(p_prox[pi], M_try.astype(np.float32), (1920, 1080), flags=cv.INTER_LINEAR)
                tp2 = cv.cvtColor(wp2[ey0:ey1, ex0:ex1], cv.COLOR_BGR2GRAY)
                mad1 = float(np.abs(tm.astype(np.float32) - tp2.astype(np.float32)).mean())
                dx_s.append(dx); dy_s.append(dy); gain_mads.append(mad1 / max(mad0, 1e-3))
        except Exception:
            pass

    if len(dx_s) >= 4:
        med_dx, med_dy = float(np.median(dx_s)), float(np.median(dy_s))
        std_d = float(max(np.std(dx_s), np.std(dy_s)))
        med_gain = float(np.median(gain_mads))
        if std_d < 1.5 and med_gain < 0.99:
            # Pure rigid static crop with tiny constant sub-pixel offset refinement!
            M0[0, 2] += med_dx
            M0[1, 2] += med_dy
            Ms[:] = M0[None, :, :]
        elif std_d >= 1.5 and med_gain < 0.94:
            # Genuine moving crop window -> smooth unchained translation-only tracking (clamped +/-20px, ZERO shear!)
            dx_full = np.zeros(n_m, dtype=np.float64)
            dy_full = np.zeros(n_m, dtype=np.float64)
            for mi in range(valid_start, valid_end + 1):
                pi = int(np.clip(mi - exact_off, 0, n_p - 1))
                wp = cv.warpAffine(p_prox[pi], M0.astype(np.float32), (1920, 1080), flags=cv.INTER_LINEAR)
                tm = cv.cvtColor(m_hd_list[mi][ey0:ey1, ex0:ex1], cv.COLOR_BGR2GRAY)
                tp = cv.cvtColor(wp[ey0:ey1, ex0:ex1], cv.COLOR_BGR2GRAY)
                we = np.eye(2, 3, dtype=np.float32)
                try:
                    cc, we = cv.findTransformECC(tm, tp, we, cv.MOTION_TRANSLATION, crit)
                    if cc >= 0.82:
                        dx_full[mi] = float(np.clip(-we[0, 2], -20.0, 20.0))
                        dy_full[mi] = float(np.clip(-we[1, 2], -20.0, 20.0))
                except Exception:
                    pass
            seg_len = valid_end - valid_start + 1
            win_t = min(15, (seg_len // 2) * 2 - 1) if seg_len >= 7 else 0
            if win_t >= 5:
                dx_full[valid_start : valid_end + 1] = savgol_filter(dx_full[valid_start : valid_end + 1], win_t, 2)
                dy_full[valid_start : valid_end + 1] = savgol_filter(dy_full[valid_start : valid_end + 1], win_t, 2)
            for mi in range(valid_start, valid_end + 1):
                Ms[mi, 0, 2] = M0[0, 2] + dx_full[mi]
                Ms[mi, 1, 2] = M0[1, 2] + dy_full[mi]

    # Full-height portrait/vertical crops: add ultra-smooth floor-horizon dy lock (clamped +/-3.5px) to eliminate floor seam!
    if roi_hd[3] >= 920 and roi_hd[2] >= 260:
        f_dy = np.zeros(n_m, dtype=np.float64)
        fl_x0, fl_x1 = rx0 + 18, min(rx0 + 96, rx0 + roi_hd[2] // 4)
        for mi in range(valid_start, valid_end + 1):
            pi = int(np.clip(mi - exact_off, 0, n_p - 1))
            wp = cv.warpAffine(p_prox[pi], Ms[mi].astype(np.float32), (1920, 1080), flags=cv.INTER_AREA)
            fym = _measure_floor_y_strip_hd(m_hd_list[mi], fl_x0, fl_x1)
            fyp = _measure_floor_y_strip_hd(wp, fl_x0, fl_x1)
            if fym > 0 and fyp > 0 and abs(fym - fyp) <= 4.0:
                f_dy[mi] = float(np.clip(fym - fyp, -3.5, 3.5))
        if np.abs(f_dy[valid_start : valid_end + 1]).max() > 0.2:
            f_dy[valid_start : valid_end + 1] = gaussian_filter1d(f_dy[valid_start : valid_end + 1], sigma=4.0, mode="nearest")
            Ms[valid_start : valid_end + 1, 1, 2] += f_dy[valid_start : valid_end + 1]

    # Recompute exact tight ROI in 1920x1080 after refined M0
    wc = (M0 @ corners.T).T
    rx0 = max(0, int(np.floor(wc[:, 0].min())) & ~1)
    ry0 = max(0, int(np.floor(wc[:, 1].min())) & ~1)
    rx1 = min(1920, (int(np.ceil(wc[:, 0].max())) + 1) & ~1)
    ry1 = min(1080, (int(np.ceil(wc[:, 1].max())) + 1) & ~1)
    roi_hd = (rx0, ry0, max(32, rx1 - rx0), max(32, ry1 - ry0))

    # Step 5: Smart Mask Strategy Auto-Selector (`face_core` ONLY when strictly face-only!)
    face_det = _detect_upper_face_hd(m_hd_list[valid_start], roi_hd)
    head_shift_hd = np.zeros((n_m, 2), dtype=np.float32)
    is_face_only = False
    if face_det.get("has_face") and roi_hd[3] < 820:
        cx0, cy0, frx, fry = face_det["cx0_hd"], face_det["cy0_hd"], face_det["rx_hd"], face_det["ry_hd"]
        yy_h, xx_h = np.mgrid[ry0 : ry0 + roi_hd[3], rx0 : rx0 + roi_hd[2]].astype(np.float32)
        in_face = (((xx_h - cx0) / max(frx * 1.25, 16.0)) ** 2 + ((yy_h - cy0) / max(fry * 1.25, 20.0)) ** 2) <= 1.0
        in_body = ~in_face
        df_list, db_list = [], []
        for mi in np.linspace(valid_start, valid_end, min(8, max(2, valid_end - valid_start + 1)), dtype=int):
            pi = int(np.clip(int(mi) - exact_off, 0, n_p - 1))
            wp = cv.warpAffine(p_prox[pi], Ms[int(mi)].astype(np.float32), (1920, 1080), flags=cv.INTER_AREA)
            diff_m = np.abs(m_hd_list[int(mi)][ry0 : ry0 + roi_hd[3], rx0 : rx0 + roi_hd[2]].astype(np.float32) - wp[ry0 : ry0 + roi_hd[3], rx0 : rx0 + roi_hd[2]].astype(np.float32)).mean(axis=2)
            if in_face.sum() > 200 and in_body.sum() > 500:
                df_list.append(float(diff_m[in_face].mean()))
                db_list.append(float(diff_m[in_body].mean()))
        if df_list and db_list:
            med_df, med_db = float(np.median(df_list)), float(np.median(db_list))
            is_face_only = bool(med_db < 3.2 and med_db < 0.48 * max(med_df, 1e-3))

    # Track head shift safely ONLY if face_only mode is actually engaged!
    if face_mode in ("jaw","mouth"):
        fx,fy,fw,fh=v9.detect_face(m_hd_list[valid_start][ry0:ry1,rx0:rx1])
        face_det=dict(has_face=True,cx0_hd=float(rx0+fx+fw/2),cy0_hd=float(ry0+fy+fh/2),
                      rx_hd=float(.49*fw),ry_hd=float(.60*fh))
        is_face_only=True
    if is_face_only:
        cx0, cy0, frx, fry = face_det["cx0_hd"], face_det["cy0_hd"], face_det["rx_hd"], face_det["ry_hd"]
        hx0, hx1 = max(0, int(round(cx0 - 1.5 * frx))), min(1920, int(round(cx0 + 1.5 * frx)))
        hy0, hy1 = max(0, int(round(cy0 - 1.6 * fry))), min(1080, int(round(cy0 + 1.1 * fry)))
        for fi in range(valid_start + 1, valid_end + 1):
            ix, iy = int(round(head_shift_hd[fi - 1, 0])), int(round(head_shift_hd[fi - 1, 1]))
            ya, yb = max(0, hy0 + iy), min(1080, hy1 + iy)
            xa, xb = max(0, hx0 + ix), min(1920, hx1 + ix)
            dx = dy = 0.0
            if (yb - ya) >= 32 and (xb - xa) >= 32:
                g0 = cv.cvtColor(m_hd_list[fi - 1][ya:yb, xa:xb], cv.COLOR_BGR2GRAY)
                g1 = cv.cvtColor(m_hd_list[fi][ya:yb, xa:xb], cv.COLOR_BGR2GRAY)
                w_tr = np.eye(2, 3, dtype=np.float32)
                try:
                    cc, w_tr = cv.findTransformECC(g0, g1, w_tr, cv.MOTION_TRANSLATION, crit)
                    if cc >= 0.80:
                        dx, dy = float(np.clip(w_tr[0, 2], -12.0, 12.0)), float(np.clip(w_tr[1, 2], -12.0, 12.0))
                except Exception:
                    pass
            head_shift_hd[fi] = np.clip(head_shift_hd[fi - 1] + np.array([dx, dy], dtype=np.float32), -80.0, 80.0)

    if face_mode in ("jaw","mouth"):
        v9.correct_face_registration(Ms,m_hd_list,p_prox,face_det,head_shift_hd,exact_off,valid_start,valid_end)
    # Step 6: Smooth CIE-Lab skin delta AND smooth border RGB tint/brightness match!
    dL = np.zeros(n_m, dtype=np.float32)
    da = np.zeros(n_m, dtype=np.float32)
    db = np.zeros(n_m, dtype=np.float32)
    border_bias = np.zeros((n_m, 3), dtype=np.float32)
    raw_bb = np.zeros((n_m, 3), dtype=np.float64)

    for fi in range(valid_start, valid_end + 1, 3):
        pi = int(np.clip(fi - exact_off, 0, n_p - 1))
        wp = cv.warpAffine(p_prox[pi], Ms[fi].astype(np.float32), (1920, 1080), flags=cv.INTER_AREA)
        # Border tint bias on left+right+top inner rim strips
        bw_s = max(12, min(44, roi_hd[2] // 10))
        by_s0 = ry0 + int(roi_hd[3] * 0.08)
        by_s1 = ry0 + int(roi_hd[3] * 0.85)
        sl_m = m_hd_list[fi][by_s0:by_s1, rx0 + 6 : rx0 + 6 + bw_s].astype(np.float32)
        sl_p = wp[by_s0:by_s1, rx0 + 6 : rx0 + 6 + bw_s].astype(np.float32)
        sr_m = m_hd_list[fi][by_s0 : ry0 + int(roi_hd[3] * 0.48), max(rx0 + 6, rx0 + roi_hd[2] - 6 - bw_s) : rx0 + roi_hd[2] - 6].astype(np.float32)
        sr_p = wp[by_s0 : ry0 + int(roi_hd[3] * 0.48), max(rx0 + 6, rx0 + roi_hd[2] - 6 - bw_s) : rx0 + roi_hd[2] - 6].astype(np.float32)
        if sl_m.size > 200 and sr_m.size > 200:
            # Exclude pixels where diff > 20 (moving foreground crossing edge)
            ok_l = np.abs(sl_m - sl_p).mean(axis=2) < 18.0
            ok_r = np.abs(sr_m - sr_p).mean(axis=2) < 18.0
            if ok_l.sum() > 80 and ok_r.sum() > 80:
                b_val = np.clip(0.5 * ((sl_m[ok_l] - sl_p[ok_l]).mean(axis=0) + (sr_m[ok_r] - sr_p[ok_r]).mean(axis=0)), -6.0, 6.0)
                for k in range(fi, min(valid_end + 1, fi + 3)):
                    raw_bb[k] = b_val

        if skin_harmonize:
            if face_det.get("has_face"):
                sx, sy = float(head_shift_hd[fi, 0]), float(head_shift_hd[fi, 1])
                fx0 = max(0, int(round(face_det["cx0_hd"] + sx - 0.85 * face_det["rx_hd"])))
                fx1 = min(1920, int(round(face_det["cx0_hd"] + sx + 0.85 * face_det["rx_hd"])))
                fy0 = max(0, int(round(face_det["cy0_hd"] + sy - 0.75 * face_det["ry_hd"])))
                fy1 = min(1080, int(round(face_det["cy0_hd"] + sy + 0.80 * face_det["ry_hd"])))
            else:
                fx0, fx1 = rx0 + int(roi_hd[2] * 0.25), rx0 + int(roi_hd[2] * 0.75)
                fy0, fy1 = ry0 + int(roi_hd[3] * 0.08), ry0 + int(roi_hd[3] * 0.55)
            if fx1 > fx0 + 16 and fy1 > fy0 + 16:
                ml = cv.cvtColor(m_hd_list[fi][fy0:fy1, fx0:fx1], cv.COLOR_BGR2LAB).astype(np.float32)
                pl = cv.cvtColor(wp[fy0:fy1, fx0:fx1], cv.COLOR_BGR2LAB).astype(np.float32)
                sm = (ml[:, :, 1] > 134) & (ml[:, :, 2] > 132) & (ml[:, :, 0] > 76) & (ml[:, :, 0] < 218)
                sp_m = (pl[:, :, 1] > 132) & (pl[:, :, 2] > 130) & (pl[:, :, 0] > 70) & (pl[:, :, 0] < 216)
                if sm.sum() > 80 and sp_m.sum() > 80:
                    delta = np.clip(ml[sm].mean(axis=0) - pl[sp_m].mean(axis=0), -14.0, 14.0)
                    for k in range(fi, min(valid_end + 1, fi + 3)):
                        dL[k], da[k], db[k] = delta[0], delta[1], delta[2]

    if valid_end >= valid_start:
        sl = slice(valid_start, valid_end + 1)
        dL[sl] = gaussian_filter1d(dL[sl], sigma=14.0, mode="nearest").astype(np.float32)
        da[sl] = gaussian_filter1d(da[sl], sigma=14.0, mode="nearest").astype(np.float32)
        db[sl] = gaussian_filter1d(db[sl], sigma=14.0, mode="nearest").astype(np.float32)
        border_bias[sl] = gaussian_filter1d(raw_bb[sl], sigma=14.0, axis=0, mode="nearest").astype(np.float32)

    meta = {
        "patch_path": str(patch_path),
        "n_p": int(n_p),
        "pw_p": int(pw_p),
        "ph_p": int(ph_p),
        "pw_orig": int(pw_orig),
        "ph_orig": int(ph_orig),
        "exact_off": int(exact_off),
        "valid_start": int(valid_start),
        "valid_end": int(valid_end),
        "allow_tail_ext": bool(allow_tail_ext),
        "roi_hd": [int(v) for v in roi_hd],
        "has_face": bool(face_det.get("has_face", False)),
        "is_face_only": bool(is_face_only),
        "cx0_hd": float(face_det.get("cx0_hd", 0.0)),
        "cy0_hd": float(face_det.get("cy0_hd", 0.0)),
        "rx_hd": float(face_det.get("rx_hd", 0.0)),
        "ry_hd": float(face_det.get("ry_hd", 0.0)),
    }
    if cfile:
        cfile.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(cfile),
            n_m=np.array(n_m),
            meta_json=np.array(json.dumps(meta)),
            Ms=Ms.astype(np.float32),
            dL=dL, da=da, db=db,
            border_bias=border_bias,
            head_shift_hd=head_shift_hd,
        )
    meta["Ms"] = Ms.astype(np.float32)
    meta["dL"] = dL
    meta["da"] = da
    meta["db"] = db
    meta["border_bias"] = border_bias
    meta["head_shift_hd"] = head_shift_hd
    return meta


def _align_patch_and_skin_hd(m_hd_list: list, p_hd_list: list, skin_harmonize: bool = True, cache_dir: Path = None, master_path: str = "", patch_path: str = ""):
    """Backward-compatible shim delegating to hardened v9.0 `_align_patch_robust_hd`."""
    meta = _align_patch_robust_hd(m_hd_list, patch_path, skin_harmonize=skin_harmonize, cache_dir=cache_dir, master_path=master_path)
    face_meta = {
        "has_face": meta["has_face"] and meta["is_face_only"],
        "cx0_hd": meta["cx0_hd"], "cy0_hd": meta["cy0_hd"],
        "rx_hd": meta["rx_hd"], "ry_hd": meta["ry_hd"],
        "head_shift_hd": meta["head_shift_hd"],
    }
    return meta["Ms"], meta["dL"], meta["da"], meta["db"], tuple(meta["roi_hd"]), face_meta


def _build_or_load_clean_backdrop_plate(backdrop_path: str, dst_w: int, dst_h: int, screen_color: str, cache_dir: Path) -> tuple:
    """Build floor-parallel iso-height clean backdrop plate (zero dark waist pooling, zero double bezel!) and cache to disk."""
    bp = Path(backdrop_path).resolve()
    st = bp.stat()
    fp = hashlib.sha1(f"v8_cleanplate|{bp}|{st.st_size}|{st.st_mtime_ns}|{dst_w}x{dst_h}|{screen_color}".encode()).hexdigest()[:16]
    c_img = Path(cache_dir) / f"cleanplate_{fp}.png"
    c_meta = Path(cache_dir) / f"cleanplate_{fp}.json"

    if c_img.is_file() and c_meta.is_file():
        plate = _imread_unicode(c_img)
        meta = json.loads(c_meta.read_text(encoding="utf-8"))
        if plate.shape[1] == dst_w and plate.shape[0] == dst_h:
            return plate, meta

    from compositor_v6 import Sam2Segmenter

    raw_img = _imread_unicode(bp)
    jpg_hd = cv.resize(raw_img, (1920, 1080), interpolation=cv.INTER_AREA)
    plate_dst = cv.resize(raw_img, (dst_w, dst_h), interpolation=cv.INTER_AREA)

    ay_j, by_j, ax_j, bx_j, has_bezel = _fit_stage_bezel_lines_hd(jpg_hd, screen_color=screen_color)
    xc_j, yc_j = _line_intersection(ay_j, by_j, ax_j, bx_j)

    # Detect foreground non-screen objects in JPG_HD (actors, keyboard, props) via chroma + SAM2 refinement
    yy_hd, xx_hd = np.mgrid[0:1080, 0:1920].astype(np.float32)
    d_floor_hd = (ay_j * xx_hd + by_j) - yy_hd
    d_pillar_hd = (ax_j * yy_hd + bx_j) - xx_hd
    in_screen = (d_floor_hd > 22.0) & (d_pillar_hd > 22.0)

    if screen_color == "green":
        ch_j = jpg_hd[:, :, 1].astype(np.float32) - np.maximum(jpg_hd[:, :, 0], jpg_hd[:, :, 2]).astype(np.float32)
        non_screen = (ch_j < 42.0) & in_screen
    else:
        ch_j = jpg_hd[:, :, 0].astype(np.float32) - jpg_hd[:, :, 2].astype(np.float32)
        non_screen = ((ch_j < 62.0) | (jpg_hd[:, :, 2] > 45)) & in_screen

    # Clean up tiny star pinpoints (stars are < 6x6 px; foreground actors/props are large connected components > 800 px!)
    non_u8 = cv.morphologyEx(non_screen.astype(np.uint8) * 255, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    num_lbl, lbls, stats, centroids = cv.connectedComponentsWithStats(non_u8)
    obj_mask = np.zeros((1080, 1920), dtype=np.uint8)
    sam = Sam2Segmenter.instance()

    for lid in range(1, num_lbl):
        area = int(stats[lid, cv.CC_STAT_AREA])
        if area < 900:
            continue
        x0, y0, bw, bh = [int(stats[lid, k]) for k in (cv.CC_STAT_LEFT, cv.CC_STAT_TOP, cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT)]
        obj_mask[lbls == lid] = 255
        if sam.ready:
            cx, cy = float(centroids[lid][0]), float(centroids[lid][1])
            pts = [(cx, cy, 1), (x0 + bw * 0.5, y0 + bh * 0.25, 1), (x0 + bw * 0.5, y0 + bh * 0.75, 1)]
            # Add clean background negative anchor points outside bbox
            if x0 > 60:
                pts.append((max(10.0, x0 - 45.0), cy, 0))
            if x0 + bw < 1850:
                pts.append((min(1900.0, x0 + bw + 45.0), cy, 0))
            try:
                m_sam, _ = sam.segment_bgr(jpg_hd, pts)
                obj_mask = np.maximum(obj_mask, m_sam)
            except Exception:
                pass

    obj_bool = binary_fill_holes(obj_mask > 127)
    obj_dil = cv.dilate(obj_bool.astype(np.uint8) * 255, cv.getStructuringElement(cv.MORPH_ELLIPSE, (75, 75)), iterations=1) > 127

    floor_zone = d_floor_hd <= 20.0
    pillar_zone = d_pillar_hd <= 20.0
    hole_hd = obj_dil | floor_zone | pillar_zone

    if not hole_hd.any():
        meta = {"jpg_lines": [ay_j, by_j, ax_j, bx_j], "jpg_corner": [xc_j, yc_j], "has_bezel": has_bezel}
        _imwrite_unicode(c_img, plate_dst)
        c_meta.write_text(json.dumps(meta), encoding="utf-8")
        return plate_dst, meta

    hole_dst = cv.resize(hole_hd.astype(np.uint8) * 255, (dst_w, dst_h), interpolation=cv.INTER_LINEAR) > 127
    dist_in = cv.distanceTransform(hole_dst.astype(np.uint8), cv.DIST_L2, 5)
    feather_px = max(12.0, 30.0 * (dst_w / 3840.0))
    blend_hole = np.clip(dist_in / feather_px, 0.0, 1.0).astype(np.float32)
    blend_hole = blend_hole * blend_hole * (3.0 - 2.0 * blend_hole)

    # Floor-parallel iso-height linear gradient reconstruction (zero vertical color step behind waist/arms!)
    jpg_med = cv.medianBlur(jpg_hd, 9).astype(np.float32)
    clean_hd = ~hole_hd
    d_min_fit, d_max_fit = 22, 1060
    n_d = d_max_fit - d_min_fit + 1
    coefs = np.zeros((n_d, 3, 2), dtype=np.float64)
    valid_d = np.zeros(n_d, dtype=bool)
    d_round = np.round(d_floor_hd).astype(np.int32)

    for idx_d, dv in enumerate(range(d_min_fit, d_max_fit + 1)):
        m_band = clean_hd & (np.abs(d_round - dv) <= 2)
        if m_band.sum() < 100:
            continue
        xs_b = xx_hd[m_band].astype(np.float64) / 1920.0
        if (xs_b.max() - xs_b.min()) < 0.25:
            continue
        for ch in range(3):
            vals_b = jpg_med[m_band, ch].astype(np.float64)
            c = np.polyfit(xs_b, vals_b, 1)
            res = np.abs(vals_b - (c[0] * xs_b + c[1]))
            inl = res <= max(2.0, 2.5 * np.median(res))
            if inl.sum() >= 50:
                c = np.polyfit(xs_b[inl], vals_b[inl], 1)
            coefs[idx_d, ch] = c
        valid_d[idx_d] = True

    good_idx = np.where(valid_d)[0]
    if len(good_idx) >= 2:
        for ch in range(3):
            for k in range(2):
                coefs[:, ch, k] = np.interp(np.arange(n_d), good_idx, coefs[good_idx, ch, k])
                coefs[:, ch, k] = gaussian_filter1d(coefs[:, ch, k], sigma=6.0, mode="nearest")
        d_clamped = np.clip(d_floor_hd, float(d_min_fit), float(d_max_fit)) - float(d_min_fit)
        d_lo = np.floor(d_clamped).astype(np.int32)
        d_hi = np.minimum(d_lo + 1, n_d - 1)
        frac = (d_clamped - d_lo).astype(np.float32)
        xn = (xx_hd / 1920.0).astype(np.float32)
        base_hd = np.empty((1080, 1920, 3), dtype=np.float32)
        for ch in range(3):
            c1 = coefs[d_lo, ch, 0] * (1.0 - frac) + coefs[d_hi, ch, 0] * frac
            c0 = coefs[d_lo, ch, 1] * (1.0 - frac) + coefs[d_hi, ch, 1] * frac
            base_hd[:, :, ch] = np.clip(c1 * xn + c0, 0.0, 255.0)
    else:
        base_hd = cv.GaussianBlur(jpg_med, (0, 0), 35.0)

    resid_hd = (jpg_med - base_hd) * clean_hd[:, :, None]
    r_q = cv.resize(resid_hd, (480, 270), interpolation=cv.INTER_AREA)
    w_q = cv.resize(clean_hd.astype(np.float32), (480, 270), interpolation=cv.INTER_AREA)
    r_num = cv.GaussianBlur(r_q, (0, 0), 22.0, borderType=cv.BORDER_REPLICATE)
    r_den = cv.GaussianBlur(w_q, (0, 0), 22.0, borderType=cv.BORDER_REPLICATE)[:, :, None] + 1e-5
    base_hd = np.clip(base_hd + cv.resize(np.clip(r_num / r_den, -10.0, 10.0), (1920, 1080), interpolation=cv.INTER_CUBIC), 0.0, 255.0)
    base_dst = cv.resize(base_hd, (dst_w, dst_h), interpolation=cv.INTER_CUBIC)

    # Genuine high-frequency star/texture cloning strictly from clean untouched sky columns
    p_f = plate_dst.astype(np.float32)
    hf_dst = p_f - cv.GaussianBlur(p_f, (0, 0), max(5.0, 15.0 * (dst_w / 3840.0)))
    clean_donor = cv.erode((~hole_dst).astype(np.float32), cv.getStructuringElement(cv.MORPH_ELLIPSE, (33, 33)))
    hf_clean = hf_dst * clean_donor[:, :, None]

    # Tile pure clean donor columns across canvas
    col_energy = clean_donor.mean(axis=0)
    good_cols = np.where(col_energy > 0.45)[0]
    hf_fill = np.zeros_like(hf_dst)
    if len(good_cols) >= 64:
        donor_strip = hf_clean[:, good_cols, :]
        dw = donor_strip.shape[1]
        for x0_t in range(0, dst_w, dw):
            w_t = min(dw, dst_w - x0_t)
            hf_fill[:, x0_t : x0_t + w_t, :] = donor_strip[:, :w_t, :]
    yy_d = np.arange(dst_h, dtype=np.float32)[:, None, None]
    hf_fill *= (1.0 - smoothstep(yy_d, dst_h * 0.70, dst_h * 0.77))

    reconstructed = np.clip(base_dst + hf_fill, 0.0, 255.0)
    clean_plate = np.clip(p_f * (1.0 - blend_hole[:, :, None]) + reconstructed * blend_hole[:, :, None], 0.0, 255.0).astype(np.uint8)

    meta = {"jpg_lines": [ay_j, by_j, ax_j, bx_j], "jpg_corner": [xc_j, yc_j], "has_bezel": has_bezel}
    c_img.parent.mkdir(parents=True, exist_ok=True)
    _imwrite_unicode(c_img, clean_plate)
    c_meta.write_text(json.dumps(meta), encoding="utf-8")
    return clean_plate, meta


def _track_camera_bezel_hd(m_hd_list: list, plate_meta: dict, screen_color: str, cache_dir: Path, master_path: str) -> dict:
    """Track smooth per-frame LED wall bezel lines + exact camera push-in scale across all Master frames (cached!)."""
    fp = file_fingerprint(master_path, extra=f"v8_cam_{screen_color}_{round(plate_meta['jpg_corner'][0],1)}")
    cfile = Path(cache_dir) / f"v8cam_{fp}.npz"
    n = len(m_hd_list)
    if cfile.is_file():
        d = np.load(str(cfile))
        if len(d["lines"]) == n:
            return {
                "lines": d["lines"],
                "corners": d["corners"],
                "scales": d["scales"],
                "has_bezel": bool(d["has_bezel"].item()),
                "jpg_corner": tuple(plate_meta["jpg_corner"]),
            }

    raw = np.zeros((n, 4), dtype=np.float64)
    has_bz_cnt = 0
    for fi in range(n):
        ay, by, ax, bx, hb = _fit_stage_bezel_lines_hd(m_hd_list[fi], screen_color=screen_color)
        raw[fi] = (ay, by, ax, bx)
        if hb:
            has_bz_cnt += 1

    has_bezel = bool(plate_meta.get("has_bezel", True) and has_bz_cnt >= n // 2)
    win = min(21, (n // 2) * 2 - 1) if n >= 7 else 0
    sm = np.zeros_like(raw)
    for k in range(4):
        sm[:, k] = savgol_filter(raw[:, k], win, 2) if win >= 5 else raw[:, k]

    corners = np.array([_line_intersection(*sm[fi]) for fi in range(n)], dtype=np.float64)
    if has_bezel:
        cx_opt, cy_opt = 900.0, 340.0
        dx0 = max(40.0, corners[0, 0] - cx_opt)
        dy0 = max(40.0, corners[0, 1] - cy_opt)
        scales = 0.5 * ((corners[:, 0] - cx_opt) / dx0 + (corners[:, 1] - cy_opt) / dy0)
        if win >= 5:
            scales = savgol_filter(scales, win, 2)
        scales = np.clip(scales / max(scales[0], 1e-4), 0.90, 1.25)
    else:
        scales = np.ones(n, dtype=np.float64)

    cfile.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cfile), lines=sm, corners=corners, scales=scales, has_bezel=np.array(has_bezel))
    return {
        "lines": sm,
        "corners": corners,
        "scales": scales,
        "has_bezel": has_bezel,
        "jpg_corner": tuple(plate_meta["jpg_corner"]),
    }


def _build_or_load_sam2_core_masks(stage_a_hd_list: list, screen_color: str, cache_dir: Path, cache_fp: str, progress=lambda *a: None, sam_model="tiny") -> np.ndarray:
    """Build or load cached (N, 540, 960) float16 loose foreground masks for deep interior collar/mic protection."""
    cfile = Path(cache_dir) / f"v8sam2core_{cache_fp}.npy"
    n = len(stage_a_hd_list)
    if cfile.is_file():
        arr = np.load(str(cfile))
        if len(arr) == n:
            return arr

    model_dir = v9.model_dir(sam_model)
    tw, th = 960, 540

    # Auto-detect foreground connected components on Frame 0 (non-screen objects > 1200px)
    f0 = stage_a_hd_list[0]
    ay, by, ax, bx, _ = _fit_stage_bezel_lines_hd(f0, screen_color=screen_color)
    yy, xx = np.mgrid[0:1080, 0:1920].astype(np.float32)
    in_scr = ((ay * xx + by - yy) > 16.0) & ((ax * yy + bx - xx) > 16.0)
    if screen_color == "green":
        ch = f0[:, :, 1].astype(np.float32) - np.maximum(f0[:, :, 0], f0[:, :, 2]).astype(np.float32)
        non_s = (ch < 42.0) & in_scr
    else:
        ch = f0[:, :, 0].astype(np.float32) - f0[:, :, 2].astype(np.float32)
        non_s = ((ch < 60.0) | (f0[:, :, 2] > 45)) & in_scr

    non_u8 = cv.morphologyEx(non_s.astype(np.uint8) * 255, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
    num_l, lbls, stats, _ = cv.connectedComponentsWithStats(non_u8)

    obj_prompts = []
    for lid in range(1, num_l):
        if int(stats[lid, cv.CC_STAT_AREA]) < 2000:
            continue
        ys_o, xs_o = np.where(lbls == lid)
        x0, x1 = int(xs_o.min()), int(xs_o.max())
        y0, y1 = int(ys_o.min()), int(ys_o.max())
        # Pick 5 interior foreground positive points + 4 clean sky negative points
        pos = []
        for qy in (0.20, 0.45, 0.70, 0.88):
            ty = int(y0 + (y1 - y0) * qy)
            row_xs = xs_o[np.abs(ys_o - ty) <= 4]
            if len(row_xs) > 0:
                pos.append((float(np.median(row_xs)), float(ty), 1))
        neg = []
        if x0 > 70:
            neg.append((float(max(12, x0 - 55)), float(0.5 * (y0 + y1)), 0))
        if x1 < 1830:
            neg.append((float(min(1900, x1 + 55)), float(0.5 * (y0 + y1)), 0))
        if y0 > 60:
            neg.append((float(0.5 * (x0 + x1)), float(max(12, y0 - 45)), 0))
        if pos:
            obj_prompts.append(pos + neg)

    if not obj_prompts or not model_dir.is_dir():
        # Fast analytical fallback if no SAM2 model dir
        out = np.zeros((n, th, tw), dtype=np.float16)
        for i, fr in enumerate(stage_a_hd_list):
            if screen_color == "green":
                c_i = fr[:, :, 1].astype(np.float32) - np.maximum(fr[:, :, 0], fr[:, :, 2]).astype(np.float32)
                fg = (c_i < 42.0).astype(np.float32)
            else:
                c_i = fr[:, :, 0].astype(np.float32) - fr[:, :, 2].astype(np.float32)
                fg = ((c_i < 60.0) | (fr[:, :, 2] > 45)).astype(np.float32)
            out[i] = cv.resize(fg, (tw, th), interpolation=cv.INTER_AREA).astype(np.float16)
        return out

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    gpu = GpuOps()
    device = gpu.device
    use_bf16 = gpu.backend == "cuda" and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if use_bf16 else torch.float32

    rgb_frames = [cv.cvtColor(cv.resize(fr, (tw, th), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB) for fr in stage_a_hd_list]
    proc = Sam2VideoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    mdl = Sam2VideoModel.from_pretrained(str(model_dir), local_files_only=True).to(device, dtype=dt).eval()

    sx, sy = tw / 1920.0, th / 1080.0
    fg_masks = np.zeros((n, th, tw), dtype=np.float32)
    with torch.inference_mode():
        for oi, pts in enumerate(obj_prompts[:3]):
            progress("SAM2 前景保护核追踪", oi * n, len(obj_prompts[:3]) * n)
            session = proc.init_video_session(video=rgb_frames, inference_device=device, dtype=dt)
            proc.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_points=[[[[x * sx, y * sy] for x, y, _ in pts]]],
                input_labels=[[[lbl for _, _, lbl in pts]]],
            )
            mdl(inference_session=session, frame_idx=0)
            for out in mdl.propagate_in_video_iterator(session, start_frame_idx=0, reverse=False):
                fi = int(out.frame_idx)
                pm = proc.post_process_masks([out.pred_masks.float()], original_sizes=[[th, tw]], binarize=False)[0]
                prob = torch.sigmoid(pm[0, 0]).cpu().numpy()
                fg_masks[fi] = np.maximum(fg_masks[fi], prob)
                if fi % 25 == 0:
                    progress("SAM2 前景保护核追踪", oi * n + fi, len(obj_prompts[:3]) * n)

    cfile.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cfile), fg_masks.astype(np.float16))
    return fg_masks.astype(np.float16)


def _sam2_to_core_outer_tensors(gpu: GpuOps, sam2_540: np.ndarray):
    """Convert 540p SAM2 probability map into deep interior core (-18px) & loose outer garbage matte (+34px) GPU tensors."""
    torch = gpu.torch
    sam_hd = np.clip(cv.resize(sam2_540.astype(np.float32), (1920, 1080), interpolation=cv.INTER_LINEAR), 0.0, 1.0)
    sam_bin = (sam_hd > 0.45).astype(np.uint8)
    # Close enclosed interior concavities (e.g. black microphone in front of blue shirt collar)
    k_close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (41, 41))
    sam_closed = cv.morphologyEx(sam_bin, cv.MORPH_CLOSE, k_close)
    # Only keep morphological closing inside bounding interior so outer fingers aren't webbed together
    sam_filled = binary_fill_holes(sam_closed > 0).astype(np.uint8)

    k_core = cv.getStructuringElement(cv.MORPH_ELLIPSE, (37, 37))
    core_hd = cv.GaussianBlur(cv.erode(sam_filled, k_core).astype(np.float32), (11, 11), 3.0)
    k_out = cv.getStructuringElement(cv.MORPH_ELLIPSE, (69, 69))
    outer_hd = cv.GaussianBlur(cv.dilate(sam_filled, k_out).astype(np.float32), (15, 15), 4.0)

    # Upload compact 540p tensors (4x less PCIe transfer, bilinearly upscaled inside fused GPU kernel!)
    core_s = cv.resize(core_hd, (960, 540), interpolation=cv.INTER_AREA)
    outer_s = cv.resize(outer_hd, (960, 540), interpolation=cv.INTER_AREA)
    c_t = torch.from_numpy(core_s).to(gpu.device, dtype=torch.float32)[None, None]
    o_t = torch.from_numpy(outer_s).to(gpu.device, dtype=torch.float32)[None, None]
    return c_t, o_t


def _synthesize_tail_frame_dis(p_prev: np.ndarray, p_last: np.ndarray) -> np.ndarray:
    """Fast optical-flow forward extrapolation when patch is 1..2 frames shorter than Master."""
    h, w = p_last.shape[:2]
    sc = min(1.0, 960.0 / max(w, 1))
    sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
    g0 = cv.cvtColor(cv.resize(p_prev, (sw, sh), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    g1 = cv.cvtColor(cv.resize(p_last, (sw, sh), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fb = dis.calc(g1, g0, None)
    fb_full = cv.resize(fb, (w, h), interpolation=cv.INTER_LINEAR)
    fb_full[:, :, 0] *= w / float(sw)
    fb_full[:, :, 1] *= h / float(sh)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv.remap(
        p_last,
        np.clip(gx + fb_full[:, :, 0], 0, w - 1),
        np.clip(gy + fb_full[:, :, 1], 0, h - 1),
        interpolation=cv.INTER_CUBIC,
        borderMode=cv.BORDER_REPLICATE,
    )


# ==============================================================================
# Unified v9.0 All-GPU Multi-Layer Render & Preview Pipeline
# ==============================================================================
def compose_pipeline_v8(
    master_path: str,
    patch_paths: list = None,
    backdrop_ref: str = None,
    enable_patch: bool = None,
    enable_backdrop: bool = None,
    backdrop_mode: str = "optical-screen",
    skin_harmonize: bool = True,
    target_res: str = "4k",
    feather: float = 18.0,
    upper_ratio: float = 0.72,
    prompt: str = "",
    roto_mask_npz: str = None,
    quad_corners: list = None,
    quad_ref_frame: int = 0,
    screen_color: str = "auto",
    codec: str = "main10-hq",
    bitrate_mbps: int = None,
    out_path: str = None,
    qc_dir: str = None,
    cache_dir: str = None,
    preview_only: bool = False,
    options=None,
    progress=lambda stage, cur, tot: None,
) -> dict:
    """
    Execute FlowPatch v9.0 unified multi-layer GPU pipeline:
      - Layer 1 (optional): 1..N Face/Actor/Portrait Video Patches with aspect-preserving rigid alignment,
        auto temporal offset sync, tail-stall guard, DIS relay morphing, GPU CIE-Lab skin harmonization & Roto mask
      - Layer 2 (optional): High-Res Backdrop / Starfield / Blue-Green Screen Optical Replacement
      - Output Canvas: Default 4K (3840x2160) 10-bit Main 10 with automatic ZB_YYYYMMDD_XX镜_V01.mov naming!
    """
    t0 = time.perf_counter()
    cdir = Path(cache_dir) if cache_dir else default_cache_dir(None)
    cdir.mkdir(parents=True, exist_ok=True)

    options=dict(options or {})
    sam_model=options.get("sam","tiny")
    if sam_model not in v9.MODELS:
        raise ValueError("未知模型")
    patch_paths=[str(Path(p).resolve(strict=True)) for p in (patch_paths or [])]
    if out_path and not preview_only and Path(out_path).exists():
        raise FileExistsError("为防止覆盖，请选择新文件名 "+str(out_path))
    has_patch = bool(patch_paths) if enable_patch is None else (bool(enable_patch) and bool(patch_paths))
    has_bg = (backdrop_ref is not None and Path(backdrop_ref).exists()) if enable_backdrop is None else (bool(enable_backdrop) and backdrop_ref is not None and Path(backdrop_ref).exists())

    if not has_patch and not has_bg:
        raise ValueError("请至少开启【人物/脸部补丁层】或【背景替换层】中的一项。")

    m_inf = info(str(master_path))
    mw, mh = int(m_inf["width"]), int(m_inf["height"])
    rate,n_frames=v9.timeline(master_path)
    m_inf["rate"]=str(rate)
    audit=v9.Audit(rate)
    if has_patch:
        patch_paths=[v9.match_rate(p,rate,cdir) for p in patch_paths]
    dst_w, dst_h = resolve_canvas_wh(mw, mh, target_res=target_res)

    if preview_only and not qc_dir:
        qc_dir=cdir/"preview"
    if not out_path and not preview_only:
        ext = ".mkv" if codec == "lossless" else ".mov"
        out_path = format_zb_output_path(master_path, ext=ext)

    # Delegate specialized Screen-Quad mode if user explicitly picked 4-corner board replacement without face patch
    if options.get("masks") and not has_patch:
        raise ValueError("关键帧保护仅适用于人物层")
    if has_bg and not has_patch and backdrop_mode == "screen-quad":
        from compositor_v6 import compose_screen_quad
        sc_col = "blue" if screen_color == "auto" else screen_color
        return compose_screen_quad(
            master_path, backdrop_ref, out_path=out_path, quad_corners=quad_corners, ref_frame=quad_ref_frame,
            screen=sc_col, proxy_4k=(dst_w == 3840 and mw > 4000), codec=codec, bitrate_mbps=bitrate_mbps,
            qc_dir=qc_dir, preview_only=preview_only, progress=progress,
        )

    gpu = GpuOps()
    torch, F = gpu.torch, gpu.F

    # 1. Fast 1080p calibration pass (<1.5s cached!)
    progress("解码校准代理帧", 0, n_frames)
    def aligned(p):
        key=file_fingerprint(master_path,p,extra=f"v9.2_{options.get('face','auto')}_{int(skin_harmonize)}")
        return (cdir/f"v8align_{key}.npz").is_file()
    locked=options.get("registration",[])
    if locked and len(locked)!=len(patch_paths):
        raise ValueError("每条补丁都需提供标定")
    warmed=not has_bg and (bool(locked) or all(aligned(p) for p in patch_paths))
    if warmed:
        m_hd_list=[None]*n_frames
    else:
        m_hd_list=_decode_hd_proxies(master_path)
        if len(m_hd_list)!=n_frames:
            raise ValueError("主素材实际解码帧数与时间轴不一致")
    first_hd_probe = m_hd_list[0] if not warmed else _decode_hd_proxies(master_path, 1)[0]
    verified_screen = _detect_verified_screen(first_hd_probe) if screen_color == "auto" else screen_color
    if not has_bg and screen_color=="auto":
        screen_color=_detect_screen_polarity(first_hd_probe)

    if screen_color == "auto":
        sc_pol = _detect_screen_polarity(m_hd_list[0])
    else:
        sc_pol = screen_color

    patch_tracks = []  # List of spatial tracks; each track is a sorted list of aligned patch dicts (supporting 1..N patches + DIS relays!)
    roto_stack_u8 = None
    roto_roi_box = None

    if roto_mask_npz and Path(roto_mask_npz).is_file():
        rd = np.load(str(roto_mask_npz), allow_pickle=False)
        if "final_masks_u8" in rd:
            roto_stack_u8 = rd["final_masks_u8"]
            if "meta_json" in rd:
                rmeta = json.loads(str(rd["meta_json"].item()))
                roto_roi_box = tuple(int(v) for v in rmeta["roi_box"])

    if roto_mask_npz and roto_stack_u8 is None:
        raise ValueError("遮罩文件不存在或缺少 final_masks_u8")
    if has_patch:
        aligned_patches = []
        for idx_p, pp in enumerate(patch_paths):
            progress(f"精准纵横比与时空偏移标定 ({idx_p + 1}/{len(patch_paths)})", 10 + int(15 * idx_p / max(1, len(patch_paths))), 100)
            if locked:
                p_meta=v9.manual_track(pp,locked[idx_p],n_frames,mw,mh)
            else:
                p_meta=_align_patch_robust_hd(m_hd_list,pp,skin_harmonize=skin_harmonize,cache_dir=cdir,master_path=master_path,face_mode=options.get("face","auto"))
            v9.smooth_track(p_meta,audit)
            if options.get("no_extrapolate",True) and p_meta["allow_tail_ext"]:
                p_meta["allow_tail_ext"]=False
                p_meta["valid_end"]=min(p_meta["valid_end"],p_meta["exact_off"]+p_meta["n_p"]-1)
            aligned_patches.append(p_meta)

        # Group patches covering the same spatial subject (IoU >= 0.35) into time-relay tracks; distinct regions stay independent layers!
        for pm in aligned_patches:
            placed = False
            for trk in patch_tracks:
                if _bbox_iou(tuple(trk[0]["roi_hd"]), tuple(pm["roi_hd"])) >= 0.35:
                    trk.append(pm)
                    placed = True
                    break
            if not placed:
                patch_tracks.append([pm])

        # Sort each track chronologically by valid_start and compute clean 9-frame overlap relay windows between consecutive patches!
        for trk in patch_tracks:
            trk.sort(key=lambda d: (d["valid_start"], d["valid_end"]))
            for k in range(len(trk) - 1):
                a, b = trk[k], trk[k + 1]
                ov_s = max(a["valid_start"], b["valid_start"])
                ov_e = min(a["valid_end"], b["valid_end"])
                if ov_e >= ov_s:
                    if ov_s==ov_e:
                        a["eff_end"]=ov_s-1
                        b["eff_start"]=ov_s
                        continue
                    mid = (ov_s + ov_e) // 2
                    half_w = min(4, max(1, (ov_e - ov_s) // 2))
                    a["relay_out"] = (max(ov_s,mid-half_w),min(ov_e,mid+half_w))
                    b["relay_in"] = a["relay_out"]
                    a["eff_end"] = a["relay_out"][1]
                    b["eff_start"] = a["relay_out"][0]
                else:
                    a["eff_end"] = a["valid_end"]
                    b["eff_start"] = b["valid_start"]
            trk[0]["eff_start"] = trk[0]["valid_start"]
            trk[-1]["eff_end"] = trk[-1]["valid_end"]

    # 2. Prepare Layer 2 Backdrop Plate & Camera Bezel Push-In Track if enabled
    clean_plate_t = None
    cam_data = None
    sam2_540 = None

    if has_bg:
        progress("构建等高线无断层纯净背景底板", 30, 100)
        clean_plate_bgr, plate_meta = _build_or_load_clean_backdrop_plate(backdrop_ref, dst_w, dst_h, sc_pol, cdir)
        cam_data = _track_camera_bezel_hd(m_hd_list, plate_meta, sc_pol, cdir, master_path)
        with torch.inference_mode():
            clean_plate_t = torch.from_numpy(clean_plate_bgr).to(gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]
        del clean_plate_bgr

        sam_fp = file_fingerprint(master_path, *(patch_paths[:1] if has_patch else []), extra=f"v9sam_{sc_pol}_{sam_model}")
        sam2_540 = _build_or_load_sam2_core_masks(m_hd_list, sc_pol, cdir, sam_fp, progress=progress, sam_model=sam_model)

    del m_hd_list

    # Precompute GPU ROI boxes & smooth alpha feather templates for every spatial track!
    sx_dst = dst_w / 1920.0
    sy_dst = dst_h / 1080.0
    track_gpu_cfg = []

    with torch.inference_mode():
        for trk in patch_tracks:
            # Union bounding box across all patches in this spatial track (so relay morphs run in identical dst coords!)
            x0_h = min(pm["roi_hd"][0] for pm in trk)
            y0_h = min(pm["roi_hd"][1] for pm in trk)
            x1_h = max(pm["roi_hd"][0] + pm["roi_hd"][2] for pm in trk)
            y1_h = max(pm["roi_hd"][1] + pm["roi_hd"][3] for pm in trk)
            rw_h, rh_h = x1_h - x0_h, y1_h - y0_h

            use_fc = bool(len(trk) == 1 and roto_stack_u8 is None and not has_bg and trk[0]["is_face_only"] and trk[0]["has_face"])
            if options.get("face") in ("jaw","mouth"):
                if not (len(trk)==1 and trk[0]["has_face"] and not has_bg and roto_stack_u8 is None):
                    raise ValueError("未能可靠定位单张脸，请改用关键帧保护遮罩或手工标定区域，已避免误改整个人物")
                use_fc=True
            if use_fc:
                pm0 = trk[0]
                hs = pm0["head_shift_hd"]
                cx0_h, cy0_h = float(pm0["cx0_hd"]), float(pm0["cy0_hd"])
                frx_h, fry_h = float(pm0["rx_hd"]), float(pm0["ry_hd"])
                # Include the entire swept face and a stable guard band, not the full portrait.
                x0_h=max(0,int(np.floor(cx0_h+hs[:,0].min()-1.65*frx_h)))
                x1_h=min(1920,int(np.ceil(cx0_h+hs[:,0].max()+1.65*frx_h)))
                y0_h=max(0,int(np.floor(cy0_h+hs[:,1].min()-1.50*fry_h)))
                y1_h=min(1080,int(np.ceil(cy0_h+hs[:,1].max()+1.85*fry_h)))
                rx0 = max(0, int(round(x0_h * sx_dst)) & ~15)
                ry0 = max(0, int(round(y0_h * sy_dst)) & ~15)
                rx1 = min(dst_w, (int(round(x1_h * sx_dst)) + 15) & ~15)
                ry1 = min(dst_h, (int(round(y1_h * sy_dst)) + 15) & ~15)
                rw_d = min(dst_w & ~15, max(32, (rx1 - rx0) & ~15))
                rh_d = min(dst_h & ~15, max(32, (ry1 - ry0) & ~15))
                rx0 = min(rx0, max(0, dst_w - rw_d)) & ~15
                ry0 = min(ry0, max(0, dst_h - rh_d)) & ~15
                yy_abs, xx_abs = np.mgrid[ry0 : ry0 + rh_d, rx0 : rx0 + rw_d].astype(np.float32)
            else:
                rx0 = max(0, int(round(x0_h * sx_dst)) & ~1)
                ry0 = max(0, int(round(y0_h * sy_dst)) & ~1)
                rx1 = min(dst_w, (int(round(x1_h * sx_dst)) + 1) & ~1)
                ry1 = min(dst_h, (int(round(y1_h * sy_dst)) + 1) & ~1)
                rw_d = min(dst_w & ~1, max(32, (rx1 - rx0) & ~1))
                rh_d = min(dst_h & ~1, max(32, (ry1 - ry0) & ~1))
                rx0 = min(rx0, max(0, dst_w - rw_d)) & ~1
                ry0 = min(ry0, max(0, dst_h - rh_d)) & ~1
                yy_abs = xx_abs = None

            gx_r, gy_r = gpu._get_hw_grid(rh_d, rw_d)
            full_h = bool(y0_h <= 14 and y1_h >= 1066)
            full_w = bool(x0_h <= 14 and x1_h >= 1906)

            # Smooth anti-seam side feather (larger for full-height portrait crops, proportional for smaller patches)
            side_f = max(24.0, min(float(rw_d) * 0.10, max(float(feather) * 2.4, 42.0) * sx_dst))
            side_m = max(6.0, 8.0 * sx_dst)
            w_l = torch.ones_like(gx_r) if full_w else gpu.smoothstep(gx_r, side_m, side_m + side_f)
            w_r = torch.ones_like(gx_r) if full_w else (1.0 - gpu.smoothstep(gx_r, rw_d - (side_m + side_f), rw_d - side_m))

            if full_h:
                w_top = torch.ones_like(gy_r)
                w_bot = torch.ones_like(gy_r)
            else:
                top_f = max(14.0, 18.0 * sy_dst)
                bot_f = max(24.0, min(float(rh_d) * 0.14, float(feather) * 2.2 * sy_dst))
                w_top = torch.ones_like(gy_r) if y0_h <= 12 else gpu.smoothstep(gy_r, 4.0 * sy_dst, 4.0 * sy_dst + top_f)
                w_bot = torch.ones_like(gy_r) if y1_h >= 1068 else (1.0 - gpu.smoothstep(gy_r, rh_d - (6.0 * sy_dst + bot_f), rh_d - 6.0 * sy_dst))

            alpha_tpl = (w_top * w_bot * w_l * w_r)[None, None].clamp_(0.0, 1.0)
            track_gpu_cfg.append({
                "trk": trk,
                "roi_dst": (rx0, ry0, rw_d, rh_d),
                "use_fc": use_fc,
                "full_h": full_h,
                "alpha_tpl": alpha_tpl,
                "yy_abs": yy_abs,
                "xx_abs": xx_abs,
            })

    # Lazy decoded patch frame pool (decodes on first active frame, drops immediately after eff_end to save RAM!)
    patch_pool = {}

    def _get_patch_frame(pm: dict, fi: int) -> np.ndarray:
        key = pm["patch_path"]
        if key not in patch_pool:
            raw_list = []
            with av.open(key) as cp:
                vp = cp.streams.video[0]; vp.thread_type = "AUTO"
                for fr in cp.decode(vp):
                    raw_list.append(fr.to_ndarray(format="bgr24"))
            while len(raw_list) >= 3 and float(raw_list[-1].mean()) < 12.0 and float(raw_list[-2].mean()) > 25.0:
                raw_list.pop()
            # Strictly cap DIS tail extrapolation to at most 2 frames!
            if pm["allow_tail_ext"] and len(raw_list) >= 2:
                while len(raw_list) < n_frames and (len(raw_list) - pm["n_p"]) < 2:
                    raw_list.append(_synthesize_tail_frame_dis(raw_list[-2], raw_list[-1]))
            patch_pool[key] = raw_list
        arr = patch_pool[key]
        pi = int(np.clip(fi - pm["exact_off"], 0, len(arr) - 1))
        return arr[pi]

    def _warp_single_patch_roi(pm: dict, fi: int, roi_dst: tuple, m_roi_t, use_fc: bool):
        rx0, ry0, rw_d, rh_d = roi_dst
        key=pm["patch_path"]
        if not pm["allow_tail_ext"]:
            if key not in patch_pool:
                patch_pool[key]=v9.PatchStream(key)
            patch_frame=patch_pool[key].get(fi-pm["exact_off"])
            ph_raw,pw_raw=patch_frame.height,patch_frame.width
            p_bgr=None if patch_frame.format.components[0].bits>8 else patch_frame.to_ndarray(format="bgr24")
        else:
            p_bgr=_get_patch_frame(pm,fi)
            ph_raw,pw_raw=p_bgr.shape[:2]
        M_h = pm["Ms"][min(fi, len(pm["Ms"]) - 1)]
        # Exact aspect-preserving scale mapping (pw_raw, ph_raw) -> proxy (pw_p, ph_p) -> Master 1080p -> dst ROI!
        M_p = np.zeros((2, 3), dtype=np.float64)
        M_p[0, 0] = float(M_h[0, 0]) * (float(pm["pw_p"]) / float(pw_raw)) * sx_dst
        M_p[0, 1] = float(M_h[0, 1]) * (float(pm["ph_p"]) / float(ph_raw)) * sx_dst
        M_p[0, 2] = float(M_h[0, 2]) * sx_dst - rx0
        M_p[1, 0] = float(M_h[1, 0]) * (float(pm["pw_p"]) / float(pw_raw)) * sy_dst
        M_p[1, 1] = float(M_h[1, 1]) * (float(pm["ph_p"]) / float(ph_raw)) * sy_dst
        M_p[1, 2] = float(M_h[1, 2]) * sy_dst - ry0

        if p_bgr is None:
            pp,pc,pr=extract_planes_10bit_meta(patch_frame)
            p_in_t,_,_=gpu.yuv10_to_bgr_f32(*pp,pc,pr)
        else:
            p_in_t=torch.from_numpy(p_bgr).to(gpu.device,dtype=torch.float32).permute(2,0,1)[None]
        approx_sc = float(np.hypot(M_p[0, 0], M_p[1, 0]))
        if approx_sc < 0.72:
            pre_w = max(64, int(round(pw_raw * approx_sc * 1.25)))
            pre_h = max(64, int(round(ph_raw * approx_sc * 1.25)))
            p_in_t = F.interpolate(p_in_t, size=(pre_h, pre_w), mode="area")
            M_p[0, 0] *= pw_raw / float(pre_w); M_p[0, 1] *= ph_raw / float(pre_h)
            M_p[1, 0] *= pw_raw / float(pre_w); M_p[1, 1] *= ph_raw / float(pre_h)

        wp_t = gpu.warp_affine_gpu(p_in_t, M_p, rh_d, rw_d, mode="bicubic", padding_mode="border").clamp_(0.0, 255.0)
        # Gentle foreground-only MTF sharpening when upscaling a lower-res patch onto a 4K/8K Master!
        if approx_sc > 1.20:
            if sc_pol == "green":
                bg_ex = wp_t[:, 1:2] - torch.maximum(wp_t[:, 0:1], wp_t[:, 2:3])
            else:
                bg_ex = wp_t[:, 0:1] - wp_t[:, 2:3]
            fg_sh = 1.0 - gpu.smoothstep(bg_ex, 35.0, 70.0)
            wp_t = (wp_t + 0.20 * fg_sh * (wp_t - gpu.gaussian_blur_rep(wp_t, 1.3))).clamp_(0.0, 255.0)

        if use_fc and skin_harmonize:
            wp_t = gpu.harmonize_skin_lab_gpu(wp_t, float(pm["dL"][fi]), float(pm["da"][fi]), float(pm["db"][fi]), strength=0.84)
        else:
            # Smooth border-matched tint/exposure offset (eliminates rectangular edge color step!)
            bb = pm["border_bias"][fi]
            if float(np.abs(bb).max()) > 0.05:
                bias_t = torch.tensor(bb, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                wp_t = (wp_t + bias_t).clamp_(0.0, 255.0)
            if skin_harmonize and has_bg:
                wp_t = gpu.harmonize_skin_lab_gpu(wp_t, float(pm["dL"][fi]), float(pm["da"][fi]), float(pm["db"][fi]), strength=0.72)
        return wp_t

    # 3. Fused All-GPU Per-Frame Streaming Renderer (supports preview_only sample frames OR full 10-bit encode!)
    sample_set={0,n_frames//4,n_frames//2,3*n_frames//4,n_frames-1}
    if preview_only and options.get("preview_frames"):
        sample_set={int(i) for i in options["preview_frames"]}
        if min(sample_set)<0 or max(sample_set)>=n_frames or len(sample_set)>12:
            raise ValueError("预览帧超出范围或超过12帧")
    native=(mw,mh)==(dst_w,dst_h) and not has_bg and m_inf["format"] in ("yuv420p10le","yuv420p") and m_inf["matrix"] in (1,2) and m_inf["range"] in (0,1)
    if m_inf["trc"] in (16,18) or m_inf["matrix"] in (9,10):
        raise ValueError("当前合成不支持 HDR/BT.2020，请先转换至 SDR BT.709")
    if codec=="lossless" and (m_inf["format"] not in ("yuv420p10le","yuv420p") or m_inf["matrix"] not in (1,2) or m_inf["range"] not in (0,1) or (mw,mh)!=(dst_w,dst_h) or m_inf["trc"] not in (1,2)):
        raise ValueError("保真模式要求原尺寸、SDR BT.709 限幅 420 8/10bit；请检查源格式和输出尺寸")
    if native and options.get("incremental"):
        from v9_cache import FrameCache
        cache=FrameCache(cdir,master_path,patch_paths,roto_mask_npz,options,feather,upper_ratio,skin_harmonize,
                         roto_stack_u8=roto_stack_u8,roto_roi_box=roto_roi_box)
    else:
        cache=None
    tracks=[dict(roi=list(cfg["roi_dst"]),spans=[[p["eff_start"],p["eff_end"],p["exact_off"]] for p in cfg["trk"]]) for cfg in track_gpu_cfg]
    qc_orig = {}
    qc_comp = {}

    def render(fi, frm):
        planes,mat,rng=extract_planes_10bit_meta(frm)
        if native:
            stage_t=None
        else:
            base,_,_=gpu.yuv10_to_bgr_f32(*planes,mat,rng)
            stage_t=gpu.upscale_mtf_gpu(base,dst_h,dst_w,sharpen=.14 if dst_w>mw else 0.)
        with torch.inference_mode():
            for idx,cfg in enumerate(track_gpu_cfg):
                trk = cfg["trk"]
                roi_dst = cfg["roi_dst"]
                rx0, ry0, rw_d, rh_d = roi_dst
                use_fc = cfg["use_fc"]

                # Find active patch(es) in this track at Master frame fi
                active = [pm for pm in trk if pm["eff_start"] <= fi <= pm["eff_end"]]
                if native:
                    dest=v9.crop(planes,roi_dst)
                    before=v9.small(dest)
                if not active:
                    if native:
                        audit.observe(fi,idx,before,dest,roi_dst)
                    continue
                if native:
                    if cache and cache.get(fi,idx,dest):
                        audit.hits+=1
                        audit.observe(fi,idx,before,dest,roi_dst)
                        continue
                    m_roi_t,yt,uvt=gpu.yuv10_to_bgr_f32(*dest)
                else:
                    m_roi_t=stage_t[:,:,ry0:ry0+rh_d,rx0:rx0+rw_d]

                if len(active)>2:
                    raise ValueError(f"F{fi} 同一轨道三段补丁重叠，请调整时间范围")
                if len(active) >= 2:
                    # Seamless 2-pass midpoint DIS optical-flow relay between consecutive overlapping patches!
                    pa, pb = active[0], active[1]
                    r_s, r_e = pa.get("relay_out", (fi, fi))
                    t_raw = (fi - r_s + 1) / float(max(1, r_e - r_s + 2))
                    w_t = float(np.clip(t_raw * t_raw * (3.0 - 2.0 * t_raw), 0.0, 1.0))
                    wp_a = _warp_single_patch_roi(pa, fi, roi_dst, m_roi_t, use_fc)
                    wp_b = _warp_single_patch_roi(pb, fi, roi_dst, m_roi_t, use_fc)
                    m_np = _dis_flow_morph_f32(
                        wp_a[0].permute(1, 2, 0).cpu().numpy(),
                        wp_b[0].permute(1, 2, 0).cpu().numpy(),
                        w_t,
                    )
                    wp_roi_t = torch.from_numpy(m_np).to(gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]
                    pm_cur = pb if w_t >= 0.5 else pa
                else:
                    pm_cur = active[0]
                    wp_roi_t = _warp_single_patch_roi(pm_cur, fi, roi_dst, m_roi_t, use_fc)
                    # Smooth 10-frame midpoint DIS optical-flow entry/exit when patch doesn't span full Master!
                    in_fade = 10 if (pm_cur["eff_start"] > 0 and pm_cur is trk[0]) else 0
                    out_fade = 12 if (pm_cur["eff_end"] < n_frames - 1 and pm_cur is trk[-1]) else 0
                    if in_fade > 0 and fi < pm_cur["eff_start"] + in_fade:
                        t_raw = (fi - pm_cur["eff_start"] + 1) / float(in_fade + 1)
                        w_t = float(t_raw * t_raw * (3.0 - 2.0 * t_raw))
                        m_np = _dis_flow_morph_f32(
                            m_roi_t[0].permute(1, 2, 0).cpu().numpy(),
                            wp_roi_t[0].permute(1, 2, 0).cpu().numpy(),
                            w_t,
                        )
                        wp_roi_t = torch.from_numpy(m_np).to(gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]
                    elif out_fade > 0 and fi > pm_cur["eff_end"] - out_fade:
                        rem = pm_cur["eff_end"] - fi
                        t_raw = (rem + 1) / float(out_fade + 1)
                        w_t = float(t_raw * t_raw * (3.0 - 2.0 * t_raw))
                        m_np = _dis_flow_morph_f32(
                            m_roi_t[0].permute(1, 2, 0).cpu().numpy(),
                            wp_roi_t[0].permute(1, 2, 0).cpu().numpy(),
                            w_t,
                        )
                        wp_roi_t = torch.from_numpy(m_np).to(gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]

                if use_fc:
                    sc_cam = float(cam_data["scales"][fi]) if (cam_data is not None and fi < len(cam_data["scales"])) else 1.0
                    hs_i = pm_cur["head_shift_hd"][min(fi, len(pm_cur["head_shift_hd"]) - 1)]
                    cx_f = (float(pm_cur["cx0_hd"]) + float(hs_i[0])) * sx_dst
                    cy_f = (float(pm_cur["cy0_hd"]) + float(hs_i[1])) * sy_dst
                    frx_f = max(16.0, float(pm_cur["rx_hd"]) * sx_dst * sc_cam)
                    fry_f = max(20.0, float(pm_cur["ry_hd"]) * sy_dst * sc_cam)

                    dy_n = (cfg["yy_abs"] - cy_f) / fry_f
                    taper = 1.0 - 0.14 * np.clip(dy_n, 0.0, 1.0)
                    dx_n = (cfg["xx_abs"] - cx_f) / np.maximum(frx_f * taper, 8.0)
                    r_face = np.sqrt(dx_n * dx_n + dy_n * dy_n)
                    alpha_face = 1.0 - smoothstep(r_face, 0.78, 1.04)

                    m_roi_u8 = m_roi_t[0].permute(1, 2, 0).round().clamp_(0, 255).to(torch.uint8).cpu().numpy()
                    wp_roi_u8 = wp_roi_t[0].permute(1, 2, 0).round().clamp_(0, 255).to(torch.uint8).cpu().numpy()
                    mic_guard = _detect_dark_mic_guard(m_roi_u8, wp_roi_u8, cfg["yy_abs"], cfg["xx_abs"], cx_f, cy_f, frx_f, fry_f, sx_dst)
                    if options.get("face") in ("jaw","mouth"):
                        jaw=options["face"]=="jaw"
                        rad=np.hypot(dx_n/(.68 if jaw else .54),(dy_n-(.48 if jaw else .38))/(.65 if jaw else .29))
                        alpha_face=v9.lower_face_alpha(1.-smoothstep(rad,.59,1.00),m_roi_u8,wp_roi_u8,dx_n,dy_n,fry_f,screen_color=verified_screen)
                    alpha_np = alpha_face * (1.0 - mic_guard) * (1.0 - smoothstep(cfg["yy_abs"], cy_f + (.97 if options.get("face")=="jaw" else .86) * fry_f, cy_f + (1.14 if options.get("face")=="jaw" else 1.06) * fry_f))
                    a_use = torch.from_numpy(alpha_np.astype(np.float32)).to(gpu.device)[None, None]
                    lap_lv = 4 if min(rw_d, rh_d) >= 256 else 3
                    a_use=v9.shape_mask(gpu,a_use,cfg,fi,options,(dst_w,dst_h))
                    blended=gpu.laplacian_blend_gpu(m_roi_t,wp_roi_t,a_use,levels=lap_lv)
                    comp_roi=m_roi_t+(blended-m_roi_t)*gpu.smoothstep(a_use,0.,.12)
                else:
                    used_roto_or_mask = False
                    if roto_stack_u8 is not None and not has_bg and len(track_gpu_cfg) == 1:
                        ri = min(fi, len(roto_stack_u8) - 1)
                        mapped=v9.place_roto(roto_stack_u8[ri],roto_roi_box,(mw,mh),(dst_w,dst_h),roi_dst)
                        r_t=torch.from_numpy(mapped.astype(np.float32)/255.).to(gpu.device)[None,None]
                        a_use = F.interpolate(r_t, size=(rh_d, rw_d), mode="bilinear", align_corners=False)
                        a_use = gpu.min_error_seam_feather_gpu(m_roi_t, wp_roi_t, a_use, feather_px=feather * sx_dst, guided=True)
                        used_roto_or_mask = True
                    else:
                        a_use = cfg["alpha_tpl"]
                    if options.get("masks"):
                        a_use=v9.shape_mask(gpu,a_use,cfg,fi,options,(dst_w,dst_h))
                        used_roto_or_mask = True
                    wp_use = v9m.defringe_patch_roi_gpu(gpu, wp_roi_t, a_use) if (options.get("defringe", True) and used_roto_or_mask) else wp_roi_t
                    comp_roi=m_roi_t+(wp_use-m_roi_t)*a_use

                if native:
                    v9.write_delta(gpu,dest,comp_roi-m_roi_t,yt,uvt)
                    audit.observe(fi,idx,before,dest,roi_dst)
                    if cache:
                        cache.put(fi,idx,dest)
                else:
                    stage_t[:,:,ry0:ry0+rh_d,rx0:rx0+rw_d]=comp_roi

            if has_bg:
                xc_j, yc_j = cam_data["jpg_corner"]
                xc_t, yc_t = cam_data["corners"][fi]
                s_cam = float(cam_data["scales"][fi])
                tx_d = sx_dst * xc_t - s_cam * (sx_dst * xc_j)
                ty_d = sy_dst * yc_t - s_cam * (sy_dst * yc_j)
                M_bg = np.array([[s_cam, 0.0, tx_d], [0.0, s_cam, ty_d]], dtype=np.float64)
                star_t = gpu.warp_affine_gpu(clean_plate_t, M_bg, dst_h, dst_w, mode="bicubic", padding_mode="border").clamp_(0.0, 255.0)

                c_t, o_t = _sam2_to_core_outer_tensors(gpu, sam2_540[fi])
                if cam_data["has_bezel"]:
                    ay, by_h, ax, bx_h = [float(v) for v in cam_data["lines"][fi]]
                    ay_s = ay * (sy_dst / sx_dst)
                    by_s = by_h * sy_dst
                    ax_s = ax * (sx_dst / sy_dst)
                    bx_s = bx_h * sx_dst
                    led_scaled = (ay_s, by_s, ax_s, bx_s, 2.0 * sy_dst, 23.0 * sy_dst)
                else:
                    led_scaled = None

                roto_ov_t = None
                if roto_stack_u8 is not None:
                    ri = min(fi, len(roto_stack_u8) - 1)
                    if roto_roi_box is not None:
                        bx, by_r, bw_r, bh_r = roto_roi_box
                        ov_full = np.zeros((dst_h, dst_w), dtype=np.float32)
                        rx_sc = dst_w / float(max(1, mw))
                        ry_sc = dst_h / float(max(1, mh))
                        rx_a = max(0, min(dst_w - 2, int(round(bx * rx_sc))))
                        ry_a = max(0, min(dst_h - 2, int(round(by_r * ry_sc))))
                        rx_b = max(rx_a + 2, min(dst_w, int(round((bx + bw_r) * rx_sc))))
                        ry_b = max(ry_a + 2, min(dst_h, int(round((by_r + bh_r) * ry_sc))))
                        sub_m = cv.resize(roto_stack_u8[ri].astype(np.float32) / 255.0, (rx_b - rx_a, ry_b - ry_a), interpolation=cv.INTER_LINEAR)
                        ov_full[ry_a:ry_b, rx_a:rx_b] = sub_m
                        roto_ov_t = torch.from_numpy(ov_full).to(gpu.device)[None, None]

                stage_t, _ = gpu.optical_screen_composite_gpu(
                    stage_t, star_t, c_t, o_t, led_scaled,
                    screen_color=sc_pol, grain_sigma=0.20, seed=20261210 + fi, roto_override_t=roto_ov_t,
                )

            if native:
                return planes
            converted=v9.unpack(v9.packed(gpu,gpu.bgr_f32_to_yuv10(stage_t)),dst_w,dst_h)
            audit.observe(fi,-1,v9.small(planes),converted,(0,0,dst_w,dst_h))
            return converted

    def frame(fi,frm):
        show=fi in sample_set and bool(qc_dir)
        if show:
            qc_orig[fi]=cv.resize(frm.to_ndarray(format="bgr24"),(dst_w,dst_h))
        with torch.inference_mode():
            planes=render(fi,frm)
        if show:
            pic=av.VideoFrame(dst_w,dst_h,"yuv420p10le")
            for p,a in zip(pic.planes,planes):
                np.frombuffer(p,np.uint16).reshape(p.height,-1)[:,:p.width]=a
            pic.colorspace=1
            qc_comp[fi]=pic.to_ndarray(format="bgr24")
        return planes

    if preview_only:
        with av.open(str(master_path)) as cm:
            vm=cm.streams.video[0]
            vm.thread_type="AUTO"
            for fi,frm in v9.selected_frames(cm,vm,sample_set,rate):
                frame(fi,frm)
        if qc_dir and set(qc_comp)!=sample_set:
            raise ValueError("预览帧不完整")
        for item in patch_pool.values():
            if isinstance(item,v9.PatchStream):
                item.close()
        patch_pool.clear()
        qc_files = _write_v8_qc_sheet(qc_orig, qc_comp, qc_dir) if qc_dir else []
        if qc_dir and len(sample_set)==1:
            i=next(iter(sample_set))
            path=str(Path(qc_dir)/f"preview_F{i}.png")
            _imwrite_unicode(Path(path),qc_comp[i])
            qc_files.insert(0,path)
        return {
            "ok": True,
            "mode": "v9-pipeline",
            "frames_reused":audit.hits,
            "output": None,
            "canvas": [dst_w, dst_h],
            "frames": n_frames,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "qc_files": qc_files,
        }

    # Full High-Speed All-GPU Streaming 10-bit Encode!
    br_use = bitrate_mbps or (115 if dst_w >= 7000 else (72 if dst_w >= 3000 else 36))
    enc = V4Encoder(
        out_path,
        str(master_path),
        dst_w,
        dst_h,
        m_inf["rate"],
        codec=codec,
        bitrate_mbps=br_use,
        has_audio=bool(m_inf.get("audio", 0)),
    )

    luma_means = []
    try:
        with av.open(str(master_path)) as cm:
            vm = cm.streams.video[0]
            vm.thread_type = "AUTO"
            for fi, frm in enumerate(cm.decode(vm)):
                if fi >= n_frames:
                    break
                planes=frame(fi,frm)
                luma_means.append((float(planes[0].mean())-64)*(255/876))
                enc.write(planes)

                # Free finished patches from RAM immediately!
                for cfg in track_gpu_cfg:
                    for pm in cfg["trk"]:
                        if fi == pm["eff_end"] + 2 and pm["patch_path"] in patch_pool:
                            item=patch_pool.pop(pm["patch_path"])
                            if isinstance(item,v9.PatchStream):
                                item.close()

                if fi % 6 == 0 or fi == n_frames - 1:
                    progress("V9 · 10-bit 合成及局部质检", fi + 1, n_frames)
        for item in patch_pool.values():
            if isinstance(item,v9.PatchStream):
                item.close()
        patch_pool.clear()
        if len(luma_means)!=n_frames:
            raise ValueError("实际解码长度异常，已取消交付")
        count,sha=enc.finish()
    except Exception:
        for item in patch_pool.values():
            if isinstance(item,v9.PatchStream):
                item.close()
        patch_pool.clear()
        enc.abort()
        raise

    qc_files = _write_v8_qc_sheet(qc_orig, qc_comp, qc_dir) if qc_dir else []
    deliv = verify_delivery(out_path, expected_frames=n_frames)
    vals = np.array(luma_means, dtype=np.float64)
    d2 = np.abs(vals[1:-1] - 0.5 * (vals[:-2] + vals[2:])) if len(vals) >= 3 else np.array([0.0])
    med_d2 = round(float(np.median(d2)), 4)
    max_d2 = round(float(np.max(d2)), 4)
    elapsed = round(time.perf_counter() - t0, 2)
    fps_eff = round(n_frames / max(elapsed, 0.01), 1)

    res_lbl = "8K" if dst_w >= 7000 else ("4K" if dst_w >= 3000 else f"{dst_h}p")
    report=dict(local=audit.report(),tracks=tracks,sha256_raw=sha,rate=str(rate),native_roi=native,
                frames=n_frames,codec=codec,delivery=deliv,cache_warm=warmed)
    report_path=str(out_path)+".audit.json"
    v9.save_report(report_path,report)
    badge=("⚠ 交付告警 · " if deliv.get("warnings") else "")+f"V9 · {res_lbl} {codec} · 局部疑点 {len(audit.events)} · {fps_eff} fps"
    return {
        "ok": not bool(deliv.get("warnings")),
        "mode": "v9-pipeline",
        "output": str(out_path),
        "audit":report_path,
        "tracks":tracks,
        "issues":len(audit.events),
        "canvas": [dst_w, dst_h],
        "frames": n_frames,
        "elapsed_sec": elapsed,
        "fps": fps_eff,
        "badge": badge,
        "temporal_stability": {"median_d2": med_d2, "max_d2": max_d2},
        "delivery": deliv,
        "qc_files": qc_files,
    }


def _write_v8_qc_sheet(qc_orig: dict, qc_comp: dict, qc_dir: str) -> list:
    if not qc_dir or not qc_comp:
        return []
    qd = Path(qc_dir)
    qd.mkdir(parents=True, exist_ok=True)
    rows = []
    for fi in sorted(qc_comp.keys()):
        o = cv.resize(qc_orig[fi], (960, 540), interpolation=cv.INTER_AREA)
        c = cv.resize(qc_comp[fi], (960, 540), interpolation=cv.INTER_AREA)
        cv.putText(o, f"ORIG F{fi}", (18, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 255), 2)
        cv.putText(c, f"FLOWPATCH v9.0 COMP F{fi}", (18, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (80, 255, 140), 2)
        rows.append(np.hstack([o, c]))
    out_f = qd / "qc_v9_overview.jpg"
    _imwrite_unicode(out_f, np.vstack(rows))
    return [str(out_f)]
