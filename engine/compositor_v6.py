"""
FlowPatch v6.0 Advanced Production Engine:
  1. Smart File / Multi-File / Folder & Batch Auto-Pairing (`auto_pair_inputs`, `scan_multi_shot_root`)
  2. Offline Local SAM 2.1 Tiny Interactive & Guided Segmentation (`Sam2Segmenter`, Apache 2.0)
  3. Multi-Patch Temporal-Relay & Spatial-Grid 10-bit GPU Compositor (`compose_multi_patch`):
     - Supports 1..N patches (temporal segments with GPU optical-flow morph crossfade + spatial multi-zones)
     - Automatic static vs dynamic per-frame sub-pixel ECC camera-drift tracking
     - 3 Matte modes: `face-hull`, `actor-union`, `sam2`
     - Source BT.601/BT.709 matrix decoding, GPU multi-band pyramid blend, MTF micro-sharpen, 8K->4K proxy
  4. Planar Blue/Green Screen Quad Tracker & C-infinity Cinema Keyer (`compose_screen_quad`)
"""
import os
import re
import time
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

from cinema_keyer import build_edge_extended_source, key_and_composite_quad_v45
from engine import ROOT, info
from gpu_ops import GpuOps
from prompt_guide import build_persistent_face_mattes_q, parse_compositing_prompt, temporal_window_weight
from io_v4 import (
    AsyncFrameReader,
    V4Encoder,
    extract_planes_10bit,
    extract_planes_10bit_meta,
    prune_cache_dir,
    verify_delivery,
)
from sync_v4 import (
    _audio_coarse_lag_frames,
    _body_grad_features,
    _decode_all_luma_crops,
    _read_sparse_bgr,
    _refine_ecc_crop,
    _sift_register_pair,
    default_cache_dir,
    file_fingerprint,
)

VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".mxf", ".avi", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
IGNORE_PAT = re.compile(
    r"(_Main10$|_v\d+(?:\.\d+)?[^\\/]*_Main10|_v\d+终版|精修无闪版|精修防闪版|_4K样片|_face-crop_|_multi-patch_|_star-exact_|_floor-seam_|_clean-spot_|_screen-quad_|补丁合成_无损)",
    re.I,
)


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def is_generated_output(p: Path) -> bool:
    if p.name.startswith("."):
        return True
    return bool(IGNORE_PAT.search(p.stem))


def auto_pair_inputs(paths):
    """Given 1..N file or folder paths (from drag-drop, multi-select, or folder picker),
    automatically classify into:
      {"master": str, "patches": [str, ...], "suggested_mode": str, "summary": str}
    """
    raw_paths = [Path(p).resolve() for p in paths if p and Path(p).exists()]
    if not raw_paths:
        raise ValueError("未找到有效的视频或文件夹路径。")

    files = []
    for p in raw_paths:
        if p.is_dir():
            for child in sorted(p.iterdir(), key=_natural_key):
                if child.is_file() and child.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) and not is_generated_output(child):
                    files.append(child)
        elif p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS):
            files.append(p)

    # Deduplicate preserving order
    seen = set()
    uniq = []
    for f in files:
        s = str(f)
        if s not in seen:
            seen.add(s)
            uniq.append(f)

    if not uniq:
        raise ValueError("所选路径中没有找到可用的源视频或参考图（已自动跳过历史导出成片）。")

    vids = [f for f in uniq if f.suffix.lower() in VIDEO_EXTS]
    imgs = [f for f in uniq if f.suffix.lower() in IMAGE_EXTS]

    if not vids:
        raise ValueError("至少需要包含一个主片视频文件。")

    if len(vids) == 1 and not imgs:
        return {
            "master": str(vids[0]),
            "patches": [],
            "suggested_mode": "clean-spot",
            "summary": f"单视频导入: {vids[0].name}",
        }

    if len(vids) == 1 and imgs:
        return {
            "master": str(vids[0]),
            "patches": [str(im) for im in imgs],
            "suggested_mode": "star-exact",
            "summary": f"主片 {vids[0].name} + 参考图 {imgs[0].name}",
        }

    # Score videos to identify the Master vs 1..N Patches
    scored = []
    for vf in vids:
        try:
            m = info(str(vf))
            area = int(m["width"]) * int(m["height"])
            frs = int(m.get("frames") or 0)
            sz = vf.stat().st_size
        except Exception:
            area, frs, sz = 0, 0, vf.stat().st_size
        nm_low = vf.stem.lower()
        name_bonus = 0
        if any(k in nm_low for k in ("主素材", "主片", "master", "原片", "底片")):
            name_bonus += 2
        if any(k in nm_low for k in ("flow", "patch", "主唱1", "主唱2")):
            name_bonus -= 1
        if re.fullmatch(r"[a-d]\d+", nm_low):
            name_bonus -= 2
        scored.append(((area, name_bonus, frs, sz), vf))

    scored.sort(key=lambda t: t[0], reverse=True)
    master_v = scored[0][1]
    rest_v = sorted([vf for vf in vids if vf != master_v], key=_natural_key)
    # When a shot folder already contains Master + Patch videos, do NOT mix static reference stills
    # (e.g. 成品图.jpg / screenshots) into video patches!
    all_patches = [str(p) for p in rest_v]
    skip_note = f"（已自动忽略同目录 {len(imgs)} 张静态参考图）" if imgs else ""

    sug_mode = "multi-patch" if len(rest_v) >= 2 else "face-crop"
    return {
        "master": str(master_v),
        "patches": all_patches,
        "suggested_mode": sug_mode,
        "summary": f"自动配对: 主片={master_v.name} + 补丁×{len(all_patches)}{skip_note}",
    }


def scan_multi_shot_root(root_dir):
    """Recursively scan a parent directory for shot folders that each contain (1 Master + >=1 Patch)."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        return []

    shots = []
    # Check root itself + all subdirectories up to depth 3
    cand_dirs = [root] + sorted([d for d in root.rglob("*") if d.is_dir() and not d.name.startswith(".") and "_backup" not in d.name], key=_natural_key)
    for d in cand_dirs:
        direct_media = [
            f for f in d.iterdir()
            if f.is_file() and f.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS) and not is_generated_output(f)
        ]
        vids = [f for f in direct_media if f.suffix.lower() in VIDEO_EXTS]
        if len(vids) >= 2 or (len(vids) == 1 and len(direct_media) >= 2):
            try:
                paired = auto_pair_inputs([d])
                if paired["patches"]:
                    paired["folder"] = str(d)
                    shots.append(paired)
            except Exception:
                continue
    return shots


# ==============================================================================
# Offline Local SAM 2.1 Tiny Segmenter (Apache 2.0, 100% offline)
# ==============================================================================
class Sam2Segmenter:
    _inst = None

    @classmethod
    def instance(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        self.model_dir = __import__("v9_core").model_dir()
        self.ready = self.model_dir.is_dir()
        self._proc = None
        self._mdl = None
        self._device = None

    def _ensure_loaded(self):
        if not self.ready:
            raise FileNotFoundError(f"未找到本地离线 SAM2 模型目录: {self.model_dir}")
        if self._mdl is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import Sam2Model, Sam2Processor

        gpu = GpuOps()
        self._device = gpu.device
        self._proc = Sam2Processor.from_pretrained(str(self.model_dir), local_files_only=True)
        self._mdl = Sam2Model.from_pretrained(str(self.model_dir), local_files_only=True).to(self._device).eval()

    def segment_bgr(self, bgr_np, points_xy_lbl):
        """Segment object in BGR uint8 image given list of (x, y, label) where label=1(+) or 0(-).
        Returns (mask_u8_0_255, best_iou).
        """
        if not points_xy_lbl:
            raise ValueError("请至少在画面上点击一个目标点。")
        self._ensure_loaded()
        import torch
        from PIL import Image

        rgb = cv.cvtColor(bgr_np, cv.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
        pts = [[[[float(x), float(y)] for (x, y, _) in points_xy_lbl]]]
        lbls = [[[int(l) for (_, _, l) in points_xy_lbl]]]

        raw_inp = self._proc(images=pil_im, input_points=pts, input_labels=lbls, return_tensors="pt")
        orig_sizes = raw_inp["original_sizes"].cpu()
        # MPS (Apple Silicon Metal) requires float32 rather than float64 tensors
        inp = {
            k: (v.to(self._device, dtype=torch.float32) if torch.is_tensor(v) and v.is_floating_point() else (v.to(self._device) if torch.is_tensor(v) else v))
            for k, v in raw_inp.items()
        }
        with torch.inference_mode():
            out = self._mdl(**inp)
        masks = self._proc.post_process_masks(out.pred_masks.cpu(), orig_sizes)[0]
        ious = out.iou_scores[0, 0].cpu().numpy()
        best_i = int(np.argmax(ious))
        m_bool = masks[0, best_i].numpy() > 0
        return (m_bool.astype(np.uint8) * 255), float(ious[best_i])


# ==============================================================================
# MODE: multi-patch (1..N patches: temporal relay + spatial multi-zone + dynamic ECC)
# ==============================================================================
def _analyze_subclip_patch(master_path, patch_path, m_inf, cache_dir, dynamic_ecc="auto", progress=lambda *a: None):
    """Register a patch that may cover either a temporal sub-window (e.g. 主唱1 / 主唱2)
    or a spatial sub-region (e.g. A1..D3) of Master, with optional per-frame dynamic ECC tracking!
    """
    fp = file_fingerprint(master_path, patch_path, extra=f"v6_sub_{dynamic_ecc}")
    cfile = Path(cache_dir) / f"subsync_{fp}.npz"
    if cfile.is_file():
        try:
            d = np.load(str(cfile), allow_pickle=False)
            return {
                "patch_path": patch_path,
                "m_start": int(d["m_start"].item()),
                "m_end": int(d["m_end"].item()),
                "Ms": d["Ms"],  # (m_len, 2, 3)
                "roi_box": tuple(int(v) for v in d["roi_box"]),
                "plan_mode": [str(x) for x in d["plan_mode"].tolist()],
                "plan_p0": d["plan_p0"].astype(np.int32),
                "plan_p1": d["plan_p1"].astype(np.int32),
                "plan_alpha": d["plan_alpha"].astype(np.float32),
                "scores": d["scores"].astype(np.float32),
                "is_dynamic": bool(d["is_dynamic"].item()),
                "med_ecc": float(d["med_ecc"].item()),
            }
        except (ValueError, KeyError, OSError):
            pass  # Legacy pickle cache safely ignored and rebuilt without pickle

    p_inf = info(patch_path)
    mw, mh, nm = int(m_inf["width"]), int(m_inf["height"]), int(m_inf["frames"])
    pw, ph, np_f = int(p_inf["width"]), int(p_inf["height"]), int(p_inf["frames"])
    rate = float(m_inf["rate"].split("/")[0]) / float(m_inf["rate"].split("/")[1]) if "/" in str(m_inf["rate"]) else float(m_inf["rate"])

    # 1. Coarse audio offset (lag = master_frame - patch_frame)
    coarse_off, a_peak = _audio_coarse_lag_frames(master_path, patch_path, rate)
    probe_ps = sorted({0, min(np_f - 1, 15), np_f // 3, (2 * np_f) // 3})
    cand_offs = sorted({coarse_off, 0, max(0, nm - np_f), coarse_off - 2, coarse_off + 2})
    need_m = {pk + off for pk in probe_ps for off in cand_offs if 0 <= pk + off < nm}
    # Also add sparse sweep across master in case patch has no audio and starts mid-shot
    for m_sw in np.linspace(0, nm - 1, min(16, nm), dtype=int):
        need_m.add(int(m_sw))

    p_probes = _read_sparse_bgr(patch_path, probe_ps)
    m_probes = _read_sparse_bgr(master_path, need_m)

    best_sift = None
    best_pair = (0, 0)
    for pk in probe_ps:
        if pk not in p_probes:
            continue
        for mi in sorted(m_probes.keys(), key=lambda x: abs((x - pk) - coarse_off)):
            r = _sift_register_pair(p_probes[pk], m_probes[mi])
            if r is not None and (best_sift is None or r[1] > best_sift[1]):
                best_sift = r
                best_pair = (mi, pk)
                if r[1] >= 120:
                    break
        if best_sift is not None and best_sift[1] >= 120:
            break

    if best_sift is None:
        raise ValueError(f"无法在主片与补丁 {Path(patch_path).name} 间建立空间匹配。")

    M_init = best_sift[0]
    M_ref, ecc0 = _refine_ecc_crop(p_probes[best_pair[1]], m_probes[best_pair[0]], M_init, body_only=True)

    # 2. Quarter-patch similarity matrix S[p, m]
    qw, qh = 360, 270
    M_q_to_m = np.array([
        [M_ref[0, 0] * (pw / float(qw)), M_ref[0, 1] * (ph / float(qh)), M_ref[0, 2]],
        [M_ref[1, 0] * (pw / float(qw)), M_ref[1, 1] * (ph / float(qh)), M_ref[1, 2]],
    ], dtype=np.float32)

    m_crops = _decode_all_luma_crops(master_path, M_q_to_m, qw, qh)
    p_crops = _decode_all_luma_crops(patch_path, None, qw, qh)
    nm_act, np_act = len(m_crops), len(p_crops)

    mf = _body_grad_features(m_crops, y_start_ratio=0.48)
    pf = _body_grad_features(p_crops, y_start_ratio=0.48)
    S = (pf @ mf.T).astype(np.float32)  # (np_act, nm_act)
    if float(np.median(S.max(axis=0))) < 0.42:
        mf = _body_grad_features(m_crops, y_start_ratio=0.05)
        pf = _body_grad_features(p_crops, y_start_ratio=0.05)
        S = (pf @ mf.T).astype(np.float32)

    # 3. Determine active Master frame window [m_start, m_end] for this patch!
    # In diagonal offset d_off = m - p:
    best_diag = (-1e9, 0)
    for d_off in range(-16, nm_act + 16):
        p_lo = max(0, -d_off)
        p_hi = min(np_act, nm_act - d_off)
        if p_hi - p_lo >= max(12, int(np_act * 0.55)):
            ps = np.arange(p_lo, p_hi)
            ms = ps + d_off
            val = float(np.mean(S[ps, ms]))
            # Slight audio prior if audio correlation was strong (a_peak > 0.35)
            if a_peak > 0.35 and abs(d_off - coarse_off) <= 1:
                val += 0.015
            if val > best_diag[0]:
                best_diag = (val, d_off)

    d_off = best_diag[1]
    if abs(nm_act - np_act) <= 4 and abs(d_off) <= 4:
        m_start, m_end = 0, nm_act - 1
    else:
        m_start = max(0, d_off)
        m_end = min(nm_act - 1, d_off + np_act - 1)
    m_len = m_end - m_start + 1

    # 4. Monotonic Viterbi DP inside [m_start..m_end] -> patch [0..np_act-1]
    S_sub = S[:, m_start:m_end + 1]  # (np_act, m_len)
    rad = max(20, abs(m_len - np_act) + 12)
    dp = np.full((m_len, np_act), -1e9, dtype=np.float64)
    prev = np.zeros((m_len, np_act), dtype=np.int32)
    p0_est = max(0, min(np_act - 1, m_start - d_off))
    for p in range(max(0, p0_est - 10), min(np_act, p0_est + 11)):
        dp[0, p] = float(S_sub[p, 0]) - 0.002 * abs(p - p0_est)

    step_pen = {0: -0.025, 1: 0.0, 2: -0.025, 3: -0.055}
    for i in range(1, m_len):
        pe = max(0, min(np_act - 1, (m_start + i) - d_off))
        lo, hi = max(0, pe - rad), min(np_act - 1, pe + rad)
        lo_prev = max(0, pe - 1 - rad)
        hi_prev = min(np_act - 1, pe - 1 + rad)
        for p in range(lo, hi + 1):
            bv, bq = -1e9, p
            for st, pen in step_pen.items():
                q = p - st
                if lo_prev <= q <= hi_prev:
                    v = dp[i - 1, q] + pen
                    if v > bv:
                        bv, bq = v, q
            dp[i, p] = bv + float(S_sub[p, i])
            prev[i, p] = bq

    bp = np.zeros(m_len, dtype=np.int32)
    pe_last = max(0, min(np_act - 1, m_end - d_off))
    lo_l, hi_l = max(0, pe_last - rad), min(np_act - 1, pe_last + rad)
    bp[m_len - 1] = lo_l + int(np.argmax(dp[m_len - 1, lo_l:hi_l + 1]))
    for i in range(m_len - 1, 0, -1):
        bp[i - 1] = int(prev[i, bp[i]])

    sc = np.array([float(S_sub[bp[i], i]) for i in range(m_len)], dtype=np.float32)
    med_sc = float(np.median(sc))
    drop_thr = min(med_sc - 0.08, max(0.65, med_sc * 0.90))

    plan_mode = []
    plan_p0 = bp.copy()
    plan_p1 = bp.copy()
    plan_alpha = np.zeros(m_len, dtype=np.float32)
    for i in range(m_len):
        is_drop = (0 < i < m_len - 1) and (
            (sc[i] < drop_thr and sc[i - 1] >= drop_thr and sc[i + 1] >= drop_thr)
            or (bp[i] == bp[i - 1] and bp[i + 1] == bp[i] + 1 and sc[i] < min(sc[i - 1], sc[i + 1]) - 0.045)
        )
        if is_drop:
            plan_mode.append("interp")
            plan_p0[i] = bp[i - 1]
            plan_p1[i] = min(np_act - 1, bp[i + 1])
            plan_alpha[i] = 0.5
        else:
            plan_mode.append("exact")

    # 5. Multi-checkpoint ECC test -> decide Static vs Per-Frame Dynamic ECC Tracking!
    ck_idx = sorted({int(round(x)) for x in np.linspace(0, m_len - 1, min(12, m_len))})
    m_ck = _read_sparse_bgr(master_path, [m_start + i for i in ck_idx])
    p_ck = _read_sparse_bgr(patch_path, [int(plan_p0[i]) for i in ck_idx])
    ck_mats, ck_eccs, ck_is = [], [], []
    prev_M = M_ref.copy()
    for i in ck_idx:
        mi, pi = m_start + i, int(plan_p0[i])
        if mi in m_ck and pi in p_ck:
            Mi, cci = _refine_ecc_crop(p_ck[pi], m_ck[mi], prev_M, body_only=True)
            if cci < 0.90:
                Mi2, cci2 = _refine_ecc_crop(p_ck[pi], m_ck[mi], M_ref, body_only=True)
                if cci2 > cci:
                    Mi, cci = Mi2, cci2
            if cci > 0.82:
                ck_mats.append(Mi)
                ck_eccs.append(cci)
                ck_is.append(i)
                prev_M = Mi

    med_ecc = float(np.median(ck_eccs)) if ck_eccs else ecc0
    if len(ck_mats) >= 3:
        arr_m = np.stack(ck_mats, axis=0)
        M_med = np.median(arr_m, axis=0)
        drift_px = max(float(np.ptp(arr_m[:, 0, 2])), float(np.ptp(arr_m[:, 1, 2])))
    else:
        M_med = M_ref
        drift_px = 0.0

    need_dyn = (dynamic_ecc == "on") or (dynamic_ecc == "auto" and drift_px > 2.2)
    Ms = np.repeat(M_med[None, :, :], m_len, axis=0)

    if need_dyn and m_len >= 5:
        # Dense keyframe ECC every 4 frames + Savitzky-Golay smoothing (fast & sub-pixel accurate!)
        step_k = 4 if m_len > 80 else 2
        kf_i = sorted(set(list(range(0, m_len, step_k)) + [m_len - 1]))
        m_kf = _read_sparse_bgr(master_path, [m_start + i for i in kf_i])
        p_kf = _read_sparse_bgr(patch_path, [int(plan_p0[i]) for i in kf_i])
        kf_mats = []
        cur_M = M_med.copy()
        for idx_k, i in enumerate(kf_i):
            mi, pi = m_start + i, int(plan_p0[i])
            Mi, cci = _refine_ecc_crop(p_kf[pi], m_kf[mi], cur_M, body_only=True)
            if cci < 0.90:
                Mi, cci = _refine_ecc_crop(p_kf[pi], m_kf[mi], M_med, body_only=True)
            if cci >= 0.85 and abs(Mi[0, 2] - cur_M[0, 2]) < 45.0 and abs(Mi[1, 2] - cur_M[1, 2]) < 45.0:
                cur_M = 0.75 * Mi + 0.25 * cur_M
            kf_mats.append(cur_M.copy())
            if idx_k % 20 == 0:
                progress(f"动态运镜ECC追踪({Path(patch_path).stem})", idx_k, len(kf_i))
        kf_arr = np.stack(kf_mats, axis=0)
        full_i = np.arange(m_len, dtype=np.float64)
        kf_x = np.array(kf_i, dtype=np.float64)
        for r in range(2):
            for c_i in range(3):
                interp_v = np.interp(full_i, kf_x, kf_arr[:, r, c_i])
                win = min(13, m_len if m_len % 2 == 1 else m_len - 1)
                if win >= 5:
                    interp_v = savgol_filter(interp_v, window_length=win, polyorder=2)
                Ms[:, r, c_i] = interp_v

    corners = np.array([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]], dtype=np.float64)
    all_pts = np.einsum("mij,kj->mki", Ms, corners)
    x0 = max(0, (int(np.floor(all_pts[:, :, 0].min())) - 12) // 2 * 2)
    y0 = max(0, (int(np.floor(all_pts[:, :, 1].min())) - 12) // 2 * 2)
    x1 = min(mw, (int(np.ceil(all_pts[:, :, 0].max())) + 14) // 2 * 2)
    y1 = min(mh, (int(np.ceil(all_pts[:, :, 1].max())) + 14) // 2 * 2)
    roi_box = (x0, y0, max(16, x1 - x0), max(16, y1 - y0))

    np.savez_compressed(
        str(cfile),
        m_start=np.array(m_start, dtype=np.int32),
        m_end=np.array(m_end, dtype=np.int32),
        Ms=Ms,
        roi_box=np.array(roi_box, dtype=np.int32),
        plan_mode=np.array([str(x) for x in plan_mode], dtype=str),
        plan_p0=plan_p0,
        plan_p1=plan_p1,
        plan_alpha=plan_alpha,
        scores=sc,
        is_dynamic=np.array(need_dyn),
        med_ecc=np.array(med_ecc),
    )
    return {
        "patch_path": patch_path,
        "m_start": m_start,
        "m_end": m_end,
        "Ms": Ms,
        "roi_box": roi_box,
        "plan_mode": plan_mode,
        "plan_p0": plan_p0,
        "plan_p1": plan_p1,
        "plan_alpha": plan_alpha,
        "scores": sc,
        "is_dynamic": need_dyn,
        "med_ecc": med_ecc,
    }


def _box_iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / max(1.0, float(union))


def compose_multi_patch(
    master_path,
    patch_paths,
    out_path,
    matte_mode="auto",      # "auto" | "face-hull" | "actor-union" | "sam2"
    dynamic_ecc="auto",     # "auto" | "on" | "off"
    sam2_points=None,       # optional list of (x_4k, y_4k, lbl)
    prompt=None,            # optional Chinese/English natural-language guidance
    include_boxes=None,     # optional list of [x0, y0, x1, y1] in native master coords
    exclude_boxes=None,     # optional list of [x0, y0, x1, y1] in native master coords
    feather=18.0,
    upper_ratio=0.68,
    multiband=True,
    guided_refine=True,
    roto_mask_path=None,
    proxy_4k=False,
    codec="auto",
    bitrate_mbps=None,
    cache_dir=None,
    qc_dir=None,
    preview_only=False,
    progress=lambda *a: None,
):
    """Unified v6.1 1..N Patch Compositor (Temporal Relay + Spatial Multi-Zone + Dynamic ECC + SAM2 + Prompt Guide)."""
    import hashlib
    import json
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    master_path = str(Path(master_path).resolve())
    patch_paths = [str(Path(p).resolve()) for p in patch_paths]
    if not patch_paths:
        raise ValueError("请至少提供一个补丁视频。")

    m_inf = info(master_path)
    mw, mh, nm = int(m_inf["width"]), int(m_inf["height"]), int(m_inf["frames"])
    rate_f = float(m_inf["rate"].split("/")[0]) / float(m_inf["rate"].split("/")[1]) if "/" in str(m_inf["rate"]) else float(m_inf["rate"])
    prompt_cfg = parse_compositing_prompt(prompt, fps=rate_f, total_frames=nm)
    if prompt_cfg.get("feather_override") is not None:
        feather = float(prompt_cfg["feather_override"])
    if prompt_cfg.get("upper_ratio_override") is not None:
        upper_ratio = float(prompt_cfg["upper_ratio_override"])
    if prompt_cfg.get("matte_mode") is not None and matte_mode == "auto":
        matte_mode = prompt_cfg["matte_mode"]
    if prompt_cfg.get("dynamic_ecc") is not None and dynamic_ecc == "auto":
        dynamic_ecc = prompt_cfg["dynamic_ecc"]

    # Fast path for single static face-hull patch when no SAM2/actor-union requested
    if len(patch_paths) == 1 and matte_mode in ("auto", "face-hull") and dynamic_ecc == "off" and not sam2_points:
        from compositor_v4 import compose_face_crop
        return compose_face_crop(
            master_path, patch_paths[0], out_path, codec=codec, bitrate_mbps=bitrate_mbps,
            feather=feather, upper_ratio=upper_ratio, multiband=multiband,
            guided_refine=guided_refine, roto_mask_path=roto_mask_path, proxy_4k=proxy_4k,
            prompt=prompt, include_boxes=include_boxes, exclude_boxes=exclude_boxes,
            cache_dir=cache_dir, qc_dir=qc_dir, preview_only=preview_only, progress=progress,
        )

    gpu = GpuOps()
    cdir = default_cache_dir(cache_dir)
    prune_cache_dir(cdir)

    # 1. Register every patch (temporal window + dynamic/static affine Ms + ROI)
    tracks = []
    for idx_p, pp in enumerate(patch_paths):
        progress(f"对齐补丁 {idx_p+1}/{len(patch_paths)}: {Path(pp).name}", idx_p, len(patch_paths))
        tr = _analyze_subclip_patch(master_path, pp, m_inf, cdir, dynamic_ecc=dynamic_ecc, progress=progress)
        tr["p_inf"] = info(pp)
        tracks.append(tr)

    # Sort tracks by m_start for natural temporal relay ordering
    tracks.sort(key=lambda t: (t["m_start"], t["roi_box"][0]))

    # Detect temporal-relay overlaps (same spatial zone IoU > 0.35 & overlapping Master frames!)
    # Assign per-frame blend weights & optical-flow morph windows!
    relay_pairs = []  # (idx_a, idx_b, ov_start, ov_end)
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            ta, tb = tracks[i], tracks[j]
            if _box_iou(ta["roi_box"], tb["roi_box"]) > 0.35:
                ov0 = max(ta["m_start"], tb["m_start"])
                ov1 = min(ta["m_end"], tb["m_end"])
                if ov1 >= ov0:
                    # Pick clean <=16-frame morph window near start of overlap
                    w_start = ov0 + min(2, max(0, (ov1 - ov0) // 4))
                    w_end = min(ov1, w_start + 15)
                    relay_pairs.append((i, j, w_start, w_end))

    # Decide effective matte mode if "auto":
    # Only pick "actor-union" automatically when multi-clip temporal relay exists (like 4镜 solo singer)!
    # Never switch single-patch group scenes (like 05镜 12 people) to actor-union unless user/prompt requested it!
    eff_matte = matte_mode
    if eff_matte == "auto":
        if sam2_points:
            eff_matte = "sam2"
        elif len(relay_pairs) > 0:
            eff_matte = "actor-union"
        else:
            eff_matte = "face-hull"

    # Optional SAM2 reference mask at frame 0 (in 4K master coords)
    sam2_ref_mask_4k = None
    if eff_matte == "sam2" and sam2_points:
        f0_d = _read_sparse_bgr(master_path, [0])
        if 0 in f0_d:
            sam2_u8, _ = Sam2Segmenter.instance().segment_bgr(f0_d[0], sam2_points)
            sam2_ref_mask_4k = cv.dilate(sam2_u8, cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25)))

    # 2. Sequential LRU patch readers warping directly into target ROI on GPU
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

    class _TrackPatchReader:
        def __init__(self, pp):
            self.pp = pp
            self.cp = None
            self.gen = None
            self.cur = -1
            self.buf = {}
            self._open()

        def _open(self):
            if self.cp is not None:
                self.cp.close()
            self.cp = av.open(self.pp)
            v = self.cp.streams.video[0]
            v.thread_type = "AUTO"
            self.gen = self.cp.decode(v)
            self.cur = -1

        def get_raw_bgr_t(self, p_idx):
            p_idx = max(0, int(p_idx))
            if p_idx in self.buf:
                return self.buf[p_idx]
            if hasattr(self, "raw_fr") and p_idx in self.raw_fr:
                pl_p, mat, rng = extract_planes_10bit_meta(self.raw_fr.pop(p_idx))
                pbgr, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=mat, color_range=rng)
                self.buf[p_idx] = pbgr
                return pbgr
            if not hasattr(self, "raw_fr"):
                self.raw_fr = {}
            if p_idx < self.cur:
                self._open()
                self.buf.clear()
                self.raw_fr.clear()
            while self.cur < p_idx:
                try:
                    fr = next(self.gen)
                except StopIteration:
                    if self.cur in self.buf:
                        return self.buf[self.cur]
                    if self.cur in self.raw_fr:
                        pl_p, mat, rng = extract_planes_10bit_meta(self.raw_fr.pop(self.cur))
                        pbgr, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=mat, color_range=rng)
                        self.buf[self.cur] = pbgr
                        return pbgr
                    break
                self.cur += 1
                if self.cur == p_idx:
                    pl_p, mat, rng = extract_planes_10bit_meta(fr)
                    pbgr, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=mat, color_range=rng)
                    self.buf[self.cur] = pbgr
                else:
                    self.raw_fr[self.cur] = fr
                for old in list(self.raw_fr.keys()):
                    if old < self.cur - 3:
                        del self.raw_fr[old]
                for old in list(self.buf.keys()):
                    if old < self.cur - 16:
                        del self.buf[old]
            return self.buf.get(p_idx, next(iter(self.buf.values())))

        def close(self):
            if self.cp is not None:
                self.cp.close()
                self.cp = None

    def warp_to_roi(pbgr_t, M_cur, roi_box, scale_est):
        x0, y0, rw, rh = roi_box
        _, _, ph, pw = pbgr_t.shape
        Ml = M_cur.copy()
        Ml[0, 2] -= x0
        Ml[1, 2] -= y0
        Mi = cv.invertAffineTransform(Ml)
        gx, gy = gpu._get_hw_grid(rh, rw)
        px = Mi[0, 0] * gx + Mi[0, 1] * gy + Mi[0, 2]
        py = Mi[1, 0] * gx + Mi[1, 1] * gy + Mi[1, 2]
        xs = (px + 0.5) * (2.0 / pw) - 1.0
        ys = (py + 0.5) * (2.0 / ph) - 1.0
        w_t = F.grid_sample(pbgr_t, torch.stack([xs, ys], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False).clamp_(0.0, 255.0)
        return gpu.unsharp_mtf_gpu(w_t, scale_ratio=scale_est), px, py, pw, ph

    # 3. Pass 1 (cached per track): Compute smooth color gains/biases & persistent quarter-res mattes
    cust_sig = hashlib.sha1(json.dumps({"p": prompt or "", "inc": include_boxes, "exc": exclude_boxes, "s2": sam2_points}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
    for idx_t, tr in enumerate(tracks):
        pp = tr["patch_path"]
        fp_m = file_fingerprint(master_path, pp, extra=f"v62_m_{eff_matte}_{upper_ratio:.2f}_{cust_sig}")
        m_cache = cdir / f"v6_mask_{fp_m}.npz"
        x0, y0, rw, rh = tr["roi_box"]
        sh, sw = max(32, rh // 4), max(32, rw // 4)
        m_len = tr["m_end"] - tr["m_start"] + 1
        tr["scale_est"] = float(np.hypot(tr["Ms"][0, 0, 0], tr["Ms"][0, 1, 0]))

        if m_cache.is_file():
            cd = np.load(str(m_cache))
            tr["masks_sm"] = cd["masks_sm"]
            tr["gains_sm"] = cd["gains_sm"]
            tr["biases_sm"] = cd["biases_sm"]
            tr["y_hors_sm"] = cd["y_hors_sm"]
            continue

        stride_tr = 2 if (m_len >= 24 and eff_matte != "actor-union") else 1
        diffs_q = np.zeros((m_len, sh, sw), dtype=np.float16)
        fg_union_q = np.zeros((m_len, sh, sw), dtype=np.uint8)
        gains_r = np.ones((m_len, 3), dtype=np.float32)
        biases_r = np.zeros((m_len, 3), dtype=np.float32)
        y_hors = np.full(m_len, float(tr["p_inf"]["height"]) * 0.85, dtype=np.float32)
        ref_bgr_q = None
        sampled_li = []

        rdr = _TrackPatchReader(pp)
        try:
            with AsyncFrameReader(master_path, max_queue=6, max_frames=tr["m_end"] + 1, roi_box=(x0, y0, rw, rh), frame_stride=stride_tr) as mr, torch.inference_mode():
                for m_idx, m_pl in mr:
                    if m_idx < tr["m_start"]:
                        continue
                    li = m_idx - tr["m_start"]
                    if li >= m_len:
                        break
                    m_bgr, _, _ = gpu.yuv10_to_bgr_f32(m_pl[0], m_pl[1], m_pl[2])
                    p0, p1 = int(tr["plan_p0"][li]), int(tr["plan_p1"][li])
                    if tr["plan_mode"][li] == "exact":
                        pb_raw = rdr.get_raw_bgr_t(p0)
                    else:
                        pb_raw = gpu.warp_dis_flow_gpu(dis, rdr.get_raw_bgr_t(p0), rdr.get_raw_bgr_t(p1), t_fixed=0.5)
                    p_bgr, _, _, pw_cur, ph_cur = warp_to_roi(pb_raw, tr["Ms"][li], tr["roi_box"], tr["scale_est"])

                    # Linear color transfer on stable non-changing pixels
                    from compositor_v4 import _fit_linear_color_gpu
                    g, bi = _fit_linear_color_gpu(m_bgr, p_bgr, y_start_ratio=0.45 if eff_matte == "actor-union" else 0.56)
                    gains_r[li] = g
                    biases_r[li] = bi
                    gt = torch.tensor(g, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                    bt = torch.tensor(bi, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                    p_cm = (p_bgr * gt + bt).clamp_(0.0, 255.0)

                    ms_q = F.interpolate(m_bgr, size=(sh, sw), mode="area")
                    ps_q = F.interpolate(p_cm, size=(sh, sw), mode="area")
                    if ref_bgr_q is None or abs(li - m_len // 3) <= stride_tr:
                        ref_bgr_q = ms_q[0].permute(1, 2, 0).cpu().numpy()
                    dq = torch.max(torch.abs(gpu.gaussian_blur_rep(ms_q - ps_q, 1.0)), dim=1)[0][0].cpu().numpy()
                    diffs_q[li] = dq.astype(np.float16)
                    sampled_li.append(li)

                    if eff_matte == "actor-union":
                        mq_np = ms_q[0].permute(1, 2, 0).cpu().numpy()
                        pq_np = ps_q[0].permute(1, 2, 0).cpu().numpy()
                        # Row-wise clean side-border backdrop model
                        ew_b = max(4, sw // 9)
                        sides = np.concatenate([mq_np[:, 1:ew_b], mq_np[:, sw - ew_b:sw - 1]], axis=1)
                        # Detect horizon where blue backdrop transitions to floor (or default 82% height)
                        br_prof = (sides[:, :, 0] - sides[:, :, 2]).mean(axis=1)
                        if br_prof[:sh // 2].mean() > 75.0:
                            hc = np.where((br_prof < 65.0) & (np.arange(sh) > int(sh * 0.45)))[0]
                            yh_q = int(hc[0]) if len(hc) else int(sh * 0.82)
                        else:
                            yh_q = int(sh * 0.84)
                        y_hors[li] = (yh_q / float(sh)) * ph_cur
                        bg_row = np.median(sides, axis=1)
                        if yh_q > 8:
                            bg_row[:yh_q] = cv.GaussianBlur(bg_row[:yh_q], (1, 13), 0)
                        dm = np.linalg.norm(mq_np - bg_row[:, None, :], axis=2)
                        dp_c = np.linalg.norm(pq_np - bg_row[:, None, :], axis=2)
                        fg = ((dm > 22.0) | (dp_c > 22.0) | (dq > 13.5)).astype(np.uint8)
                        fg[:2, :] = 0
                        fg[:, :max(3, sw // 22)] = 0
                        fg[:, -max(3, sw // 22):] = 0
                        if 20 < yh_q < sh:
                            ref_b = fg[max(0, yh_q - 24):max(1, yh_q - 8), :]
                            xs_l = np.where(ref_b.any(axis=0))[0]
                            if len(xs_l) > 6:
                                fg[max(0, yh_q - 8):, :max(0, int(xs_l.min()) - 3)] = 0
                                fg[max(0, yh_q - 8):, min(sw, int(xs_l.max()) + 4):] = 0
                        nl, lbls, st, _ = cv.connectedComponentsWithStats(fg, connectivity=8)
                        if nl > 1:
                            bl = 1 + int(np.argmax(st[1:, cv.CC_STAT_AREA]))
                            fg = (lbls == bl).astype(np.uint8)
                        ff = fg.copy()
                        fl = np.zeros((sh + 2, sw + 2), np.uint8)
                        cv.floodFill(ff, fl, (0, 0), 2)
                        fg_fill = (ff != 2).astype(np.uint8)
                        fg_union_q[li] = cv.dilate(fg_fill, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))) * 255

                    if li % 80 == 0:
                        progress(f"分析蒙版与色彩({Path(pp).stem})", li, m_len)
        finally:
            rdr.close()

        if stride_tr > 1 and sampled_li:
            s_arr = np.array(sampled_li, dtype=np.int32)
            for li in range(m_len):
                if li not in sampled_li:
                    pos = int(np.searchsorted(s_arr, li))
                    i0 = int(s_arr[max(0, pos - 1)])
                    i1 = int(s_arr[min(len(s_arr) - 1, pos)])
                    diffs_q[li] = ((diffs_q[i0].astype(np.float32) + diffs_q[i1].astype(np.float32)) * 0.5).astype(np.float16)
                    gains_r[li] = 0.5 * (gains_r[i0] + gains_r[i1])
                    biases_r[li] = 0.5 * (biases_r[i0] + biases_r[i1])

        if prompt_cfg.get("lock_color"):
            gains_sm = np.ones_like(gains_r)
            biases_sm = np.zeros_like(biases_r)
        else:
            gains_sm = gaussian_filter1d(gains_r, sigma=10.0, axis=0, mode="nearest").astype(np.float32)
            biases_sm = gaussian_filter1d(biases_r, sigma=10.0, axis=0, mode="nearest").astype(np.float32)
        y_hors_sm = gaussian_filter1d(y_hors, sigma=8.0, mode="nearest").astype(np.float32)

        def _to_q(boxes):
            if not boxes:
                return None
            sx_q, sy_q = sw / float(rw), sh / float(rh)
            return [((b[0] - x0) * sx_q, (b[1] - y0) * sy_q, (b[2] - x0) * sx_q, (b[3] - y0) * sy_q) for b in boxes]

        inc_q = _to_q(include_boxes)
        exc_q = _to_q(exclude_boxes)

        if eff_matte == "actor-union":
            masks_sm = np.clip(gaussian_filter1d(fg_union_q.astype(np.float32), sigma=1.6, axis=0, mode="nearest"), 0, 255).astype(np.uint8)
            if inc_q or exc_q or prompt_cfg.get("frame_range"):
                gate = np.ones((sh, sw), dtype=np.uint8)
                if inc_q:
                    gate[:] = 0
                    for bx0, by0, bx1, by1 in inc_q:
                        gate[max(0, int(min(by0, by1))):min(sh, int(max(by0, by1))), max(0, int(min(bx0, bx1))):min(sw, int(max(bx0, bx1)))] = 1
                if exc_q:
                    for bx0, by0, bx1, by1 in exc_q:
                        gate[max(0, int(min(by0, by1))):min(sh, int(max(by0, by1))), max(0, int(min(bx0, bx1))):min(sw, int(max(bx0, bx1)))] = 0
                masks_sm = masks_sm * gate[None, :, :]
                if prompt_cfg.get("frame_range"):
                    for li in range(m_len):
                        wt = temporal_window_weight(tr["m_start"] + li, prompt_cfg["frame_range"])
                        if wt < 0.999:
                            masks_sm[li] = np.clip(masks_sm[li].astype(np.float32) * wt, 0, 255).astype(np.uint8)
        elif eff_matte == "sam2" and sam2_points:
            from roto_session import Sam2VideoTracker
            # Use true bidirectional SAM 2.1 Video Memory-Bank tracking across the clip!
            pts_dict = {0: [[float(x), float(y), int(l)] for x, y, l in sam2_points]}
            tracked_all = Sam2VideoTracker.instance().track_video_roi(
                master_path, tr["roi_box"], sh, sw,
                prompts_by_frame=pts_dict, max_frames=tr["m_end"] + 1, progress=progress,
            )
            masks_sm = tracked_all[tr["m_start"]:tr["m_end"] + 1].copy()
            if exc_q:
                for bx0, by0, bx1, by1 in exc_q:
                    masks_sm[:, max(0, int(min(by0, by1))):min(sh, int(max(by0, by1))), max(0, int(min(bx0, bx1))):min(sw, int(max(bx0, bx1)))] = 0
        else:
            # Shift frame_range relative to tr["m_start"] for subclip
            sub_pcfg = dict(prompt_cfg)
            if sub_pcfg.get("frame_range"):
                fr0, fr1, fd_n = sub_pcfg["frame_range"]
                sub_pcfg["frame_range"] = (fr0 - tr["m_start"], fr1 - tr["m_start"], fd_n)
            masks_sm, _ = build_persistent_face_mattes_q(
                diffs_q,
                ref_bgr_q=ref_bgr_q,
                upper_ratio=upper_ratio,
                protect_foliage=prompt_cfg.get("protect_foliage", True),
                prompt_cfg=sub_pcfg,
                include_boxes_q=inc_q,
                exclude_boxes_q=exc_q,
            )

        np.savez_compressed(str(m_cache), masks_sm=masks_sm, gains_sm=gains_sm, biases_sm=biases_sm, y_hors_sm=y_hors_sm)
        tr["masks_sm"] = masks_sm
        tr["gains_sm"] = gains_sm
        tr["biases_sm"] = biases_sm
        tr["y_hors_sm"] = y_hors_sm

    if roto_mask_path and Path(roto_mask_path).is_file() and len(tracks) >= 1:
        from roto_session import load_compiled_roto_masks
        t0_tr = tracks[0]
        t_len = t0_tr["m_end"] - t0_tr["m_start"] + 1
        _, _, rw0, rh0 = t0_tr["roi_box"]
        full_rm = load_compiled_roto_masks(roto_mask_path, nm, max(64, rh0 // 2), max(64, rw0 // 2))
        t0_tr["masks_sm"] = full_rm[t0_tr["m_start"]:t0_tr["m_start"] + t_len]

    # 4. Single-pass 10-bit GPU streaming render (with automatic overlap morph crossfade!)
    qc_frames = sorted({0, nm // 4, nm // 2, (3 * nm) // 4, nm - 1} | {rp[2] + (rp[3] - rp[2]) // 2 for rp in relay_pairs})
    qc_set = set(qc_frames) if qc_dir else set()
    qc_rows = []
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)

    out_w, out_h = (3840, max(2, (int(round(mh * 3840.0 / mw)) // 2) * 2)) if (proxy_4k and mw > 3840) else (mw, mh)
    enc = None
    if not preview_only:
        if not out_path:
            raise ValueError("正式渲染必须提供 --out 输出路径。")
        enc = V4Encoder(
            out_path=out_path, master_path=master_path, width=out_w, height=out_h,
            rate=m_inf["rate"], codec=codec, bitrate_mbps=bitrate_mbps,
            pix_fmt="yuv420p10le", has_audio=(m_inf["audio"] > 0),
        )

    readers = [_TrackPatchReader(tr["patch_path"]) for tr in tracks]

    def get_track_warped(idx_t, m_idx, target_roi=None):
        tr = tracks[idx_t]
        li = m_idx - tr["m_start"]
        p0, p1 = int(tr["plan_p0"][li]), int(tr["plan_p1"][li])
        if tr["plan_mode"][li] == "exact":
            pb = readers[idx_t].get_raw_bgr_t(p0)
        else:
            pb = gpu.warp_dis_flow_gpu(dis, readers[idx_t].get_raw_bgr_t(p0), readers[idx_t].get_raw_bgr_t(p1), t_fixed=0.5)
        rbox = target_roi if target_roi is not None else tr["roi_box"]
        pw_t, px, py, p_w, p_h = warp_to_roi(pb, tr["Ms"][li], rbox, tr["scale_est"])
        gt = torch.tensor(tr["gains_sm"][li], device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
        bt = torch.tensor(tr["biases_sm"][li], device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
        return (pw_t * gt + bt).clamp_(0.0, 255.0), px, py, p_w, p_h, li

    def apply_one_roi(m_pl, m_idx, rbox, p_lin, a_q_np, px, py, p_w, p_h, y_hor, scale_est):
        rx0, ry0, rw, rh = rbox
        m_bgr, yt, uvt = gpu.yuv10_to_bgr_f32(
            m_pl[0][ry0:ry0 + rh, rx0:rx0 + rw],
            m_pl[1][ry0 // 2:(ry0 + rh) // 2, rx0 // 2:(rx0 + rw) // 2],
            m_pl[2][ry0 // 2:(ry0 + rh) // 2, rx0 // 2:(rx0 + rw) // 2],
        )
        aq = torch.from_numpy(a_q_np.astype(np.float32) / 255.0).to(gpu.device)[None, None]
        a_up = F.interpolate(aq, size=(rh, rw), mode="bilinear", align_corners=False)
        if eff_matte in ("face-hull", "sam2") or roto_mask_path:
            a_4k = gpu.min_error_seam_feather_gpu(m_bgr, p_lin, a_up, feather_px=float(feather), guided=bool(guided_refine))
        else:
            a_4k = gpu.gaussian_blur_rep(a_up, float(feather)).clamp_(0.0, 1.0)

        sx_f = torch.minimum(px / 22.0, (p_w - 1.0 - px) / 22.0).clamp_(0.0, 1.0)
        sy_top = (py / 22.0).clamp_(0.0, 1.0)
        if eff_matte == "actor-union":
            yt0 = float(min(y_hor - 14.0, p_h - 150.0))
            yt1 = float(min(y_hor + 120.0, p_h - 24.0))
            tb = ((py - yt0) / max(1.0, yt1 - yt0)).clamp_(0.0, 1.0)
            sy_bot = 1.0 - tb * tb * (3.0 - 2.0 * tb)
        else:
            sy_bot = ((p_h - 1.0 - py) / 22.0).clamp_(0.0, 1.0)
        a_4k = a_4k * (sx_f * sy_top * sy_bot)[None, None]

        ring_w = ((a_4k > 0.02) & (a_4k < 0.60)).to(torch.float32)
        diff_l = p_lin - m_bgr
        loc = (gpu.fast_blur_rep(diff_l * ring_w, 44.0, ds=4) / (gpu.fast_blur_rep(ring_w, 44.0, ds=4) + 0.05)).clamp_(-9.0, 9.0)
        inter = gpu.smoothstep(a_4k, 0.50, 0.92)
        p_fin = (p_lin - loc * (1.0 - 0.65 * inter)).clamp_(0.0, 255.0)
        if scale_est > 1.15:
            p_fin = gpu.apply_grain_gpu(p_fin, sigma=0.25, seed=20261209 + m_idx * 37)

        if multiband:
            comp_t = gpu.laplacian_blend_gpu(m_bgr, p_fin, a_4k, levels=3)
            delta = (comp_t - m_bgr) * (a_4k > 0.002).to(torch.float32)
        else:
            delta = (p_fin - m_bgr) * a_4k
        gpu.apply_delta_10bit_roi(m_pl, rbox, delta, yt, uvt)
        return m_bgr, (m_bgr + delta).clamp_(0.0, 255.0)

    count = 0
    sha = None
    try:
        with AsyncFrameReader(master_path, max_queue=4) as mr, torch.inference_mode():
            for m_idx, m_pl in mr:
                if preview_only and qc_set and m_idx > max(qc_set):
                    break
                if preview_only and m_idx not in qc_set:
                    continue

                handled = set()
                last_orig_comp = None

                # First handle any active temporal-relay pairs
                for ia, ib, ws, we in relay_pairs:
                    ta, tb = tracks[ia], tracks[ib]
                    if ta["m_start"] <= m_idx <= tb["m_end"]:
                        handled.add(ia)
                        handled.add(ib)
                        if m_idx < ws:
                            pl_a, px, py, pw_c, ph_c, li = get_track_warped(ia, m_idx)
                            last_orig_comp = apply_one_roi(m_pl, m_idx, ta["roi_box"], pl_a, ta["masks_sm"][li], px, py, pw_c, ph_c, ta["y_hors_sm"][li], ta["scale_est"])
                        elif m_idx > we:
                            pl_b, px, py, pw_c, ph_c, li = get_track_warped(ib, m_idx)
                            last_orig_comp = apply_one_roi(m_pl, m_idx, tb["roi_box"], pl_b, tb["masks_sm"][li], px, py, pw_c, ph_c, tb["y_hors_sm"][li], tb["scale_est"])
                        else:
                            # Optical-flow morph crossfade in union ROI!
                            ax0, ay0, aw, ah = ta["roi_box"]
                            bx0, by0, bw, bh = tb["roi_box"]
                            ux0, uy0 = min(ax0, bx0), min(ay0, by0)
                            ux1, uy1 = max(ax0 + aw, bx0 + bw), max(ay0 + ah, by0 + bh)
                            uroi = (ux0, uy0, ux1 - ux0, uy1 - uy0)
                            t_w = (m_idx - ws + 1.0) / float(we - ws + 2.0)
                            w_s = t_w * t_w * (3.0 - 2.0 * t_w)
                            pl_a, px_a, py_a, pw_c, ph_c, li_a = get_track_warped(ia, m_idx, target_roi=uroi)
                            pl_b, px_b, py_b, _, _, li_b = get_track_warped(ib, m_idx, target_roi=uroi)
                            pl_m = gpu.warp_dis_flow_gpu(dis, pl_a, pl_b, t_fixed=w_s)
                            ma = cv.resize(ta["masks_sm"][li_a], (uroi[2] // 4, uroi[3] // 4))
                            mb_m = cv.resize(tb["masks_sm"][li_b], (uroi[2] // 4, uroi[3] // 4))
                            m_bl = np.clip((1.0 - w_s) * ma + w_s * mb_m, 0, 255).astype(np.uint8)
                            yh_bl = (1.0 - w_s) * ta["y_hors_sm"][li_a] + w_s * tb["y_hors_sm"][li_b]
                            px_bl = (1.0 - w_s) * px_a + w_s * px_b
                            py_bl = (1.0 - w_s) * py_a + w_s * py_b
                            last_orig_comp = apply_one_roi(m_pl, m_idx, uroi, pl_m, m_bl, px_bl, py_bl, pw_c, ph_c, yh_bl, ta["scale_est"])

                # Composite all other active spatial patches on this frame
                for idx_t, tr in enumerate(tracks):
                    if idx_t in handled:
                        continue
                    if tr["m_start"] <= m_idx <= tr["m_end"]:
                        pl_t, px, py, pw_c, ph_c, li = get_track_warped(idx_t, m_idx)
                        last_orig_comp = apply_one_roi(m_pl, m_idx, tr["roi_box"], pl_t, tr["masks_sm"][li], px, py, pw_c, ph_c, tr["y_hors_sm"][li], tr["scale_est"])

                if m_idx in qc_set and last_orig_comp is not None:
                    o_np = last_orig_comp[0][0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                    c_np = last_orig_comp[1][0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                    sc_h = 560.0 / max(1, o_np.shape[0])
                    dw = max(64, int(round(o_np.shape[1] * sc_h)))
                    pair = np.hstack([cv.resize(o_np, (dw, 560)), cv.resize(c_np, (dw, 560))])
                    cv.putText(pair, f"f={m_idx} ORIG | MULTI-PATCH COMP ({eff_matte})", (14, 34), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                    qc_rows.append(pair)

                if enc is not None:
                    enc.write(gpu.downscale_planes_10bit(m_pl, out_w, out_h) if (out_w, out_h) != (mw, mh) else m_pl)
                if m_idx % 48 == 0 or m_idx == nm - 1:
                    progress("多补丁10-bit GPU融合", m_idx + 1, nm)
        if enc is not None:
            count, sha = enc.finish()
    except Exception:
        if enc is not None:
            enc.abort()
        raise
    finally:
        for r in readers:
            r.close()

    qc_files = []
    if qc_dir and qc_rows:
        mw_r = max(r.shape[1] for r in qc_rows)
        norm_r = [r if r.shape[1] == mw_r else cv.resize(r, (mw_r, int(round(r.shape[0] * mw_r / r.shape[1])))) for r in qc_rows]
        f_qc = Path(qc_dir) / "qc_multi_patch_1to1.jpg"
        cv.imwrite(str(f_qc), np.vstack(norm_r), [cv.IMWRITE_JPEG_QUALITY, 94])
        qc_files.append(str(f_qc))

    delivery = verify_delivery(out_path, expected_frames=nm) if (not preview_only and out_path) else None
    return {
        "mode": "multi-patch",
        "matte_mode": eff_matte,
        "patch_count": len(tracks),
        "relay_transitions": len(relay_pairs),
        "dynamic_tracks": sum(1 for t in tracks if t["is_dynamic"]),
        "proxy_4k": bool(proxy_4k),
        "output": str(Path(out_path).resolve()) if (out_path and not preview_only) else None,
        "frames": count,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "qc_files": qc_files,
        "delivery": delivery,
    }


# ==============================================================================
# MODE: screen-quad (Planar Blue/Green Screen Quad Tracker + C-inf Cinema Keyer)
# ==============================================================================
def _auto_detect_screen_quad(bgr, screen="blue"):
    """Auto-detect largest blue or green planar quadrilateral board if user didn't click 4 corners."""
    b, g, r = bgr[:, :, 0].astype(np.float32), bgr[:, :, 1].astype(np.float32), bgr[:, :, 2].astype(np.float32)
    if screen == "green":
        m = ((g - np.maximum(b, r) > 45.0) & (g > 100.0)).astype(np.uint8) * 255
    else:
        m = ((b - np.maximum(g, r) > 40.0) & (b > 95.0)).astype(np.uint8) * 255
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (25, 25)))
    cnts, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not cnts:
        h, w = bgr.shape[:2]
        return np.array([[w * 0.2, h * 0.15], [w * 0.8, h * 0.15], [w * 0.8, h * 0.65], [w * 0.2, h * 0.65]], dtype=np.float64)
    c = max(cnts, key=cv.contourArea)
    rect = cv.minAreaRect(c)
    box = cv.boxPoints(rect)
    # Order TL, TR, BR, BL
    s = box.sum(axis=1)
    diff = np.diff(box, axis=1).ravel()
    return np.array([box[np.argmin(s)], box[np.argmin(diff)], box[np.argmax(s)], box[np.argmax(diff)]], dtype=np.float64)


def compose_screen_quad(
    master_path,
    plate_path,
    out_path,
    quad_corners=None,      # list of 4 [x, y] in native master coords at ref_frame
    ref_frame=0,
    screen="blue",          # "blue" | "green"
    purple_hold=False,
    proxy_4k=False,
    codec="auto",
    bitrate_mbps=None,
    qc_dir=None,
    preview_only=False,
    progress=lambda *a: None,
):
    """Track planar blue/green board across camera motion and composite replacement plate via C-inf DeltaKeyer."""
    import torch

    t0 = time.perf_counter()
    master_path = str(Path(master_path).resolve())
    plate_path = str(Path(plate_path).resolve())
    m_inf = info(master_path)
    mw, mh, nm = int(m_inf["width"]), int(m_inf["height"]), int(m_inf["frames"])

    # Load replacement plate (image or first clean frame of empty-stage video)
    p_ext = Path(plate_path).suffix.lower()
    if p_ext in IMAGE_EXTS:
        plate_bgr = cv.imdecode(np.fromfile(plate_path, dtype=np.uint8), cv.IMREAD_COLOR)
    else:
        plate_bgr = _read_sparse_bgr(plate_path, [0])[0]
    if plate_bgr is None:
        raise ValueError(f"无法读取展板/背景素材: {plate_path}")

    ref_idx = max(0, min(nm - 1, int(ref_frame)))
    ref_bgr = _read_sparse_bgr(master_path, [ref_idx])[ref_idx]
    if quad_corners is not None and len(quad_corners) == 4:
        q_ref = np.asarray(quad_corners, dtype=np.float64).reshape(4, 2)
    else:
        q_ref = _auto_detect_screen_quad(ref_bgr, screen=screen)

    # Determine source corners on plate: if plate has same aspect/scene as master, try SIFT registration; else full plate!
    ph, pw = plate_bgr.shape[:2]
    sift_res = _sift_register_pair(plate_bgr, ref_bgr) if abs((pw / float(ph)) - (mw / float(mh))) < 0.15 else None
    if sift_res is not None and sift_res[1] >= 25:
        M_p2m = sift_res[0]
        M_m2p = cv.invertAffineTransform(M_p2m)
        pts_h = np.hstack([q_ref, np.ones((4, 1))])
        src_q = (M_m2p @ pts_h.T).T
        bg_src_f32, src_loc = build_edge_extended_source(plate_bgr, src_q)
    else:
        bg_src_f32 = plate_bgr.astype(np.float32)
        src_loc = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float64)

    # Track planar wall/bezel around quad across all frames at <=1280px grayscale (masking out screen interior & performers!)
    progress("追踪展板平面透视轨迹", 0, nm)
    ts = min(1.0, 1280.0 / mw)
    tw, th = int(round(mw * ts)), int(round(mh * ts))
    grays = []
    with av.open(master_path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for fr in c.decode(v):
            bits = fr.format.components[0].bits
            if bits == 8:
                y = np.frombuffer(fr.planes[0], dtype=np.uint8).reshape(fr.height, fr.planes[0].line_size)[:, :fr.width]
            else:
                y = (np.frombuffer(fr.planes[0], dtype=np.uint16).reshape(fr.height, fr.planes[0].line_size // 2)[:, :fr.width] >> 2).astype(np.uint8)
            grays.append(cv.resize(y, (tw, th), interpolation=cv.INTER_AREA))

    quads = np.zeros((nm, 4, 2), dtype=np.float64)
    quads[ref_idx] = q_ref * ts

    def step_track(i_from, i_to):
        q_prev = quads[i_from]
        # Track background wall features in an outer ring around q_prev (excluding interior screen & lower performers!)
        mask = np.zeros((th, tw), dtype=np.uint8)
        ctr = q_prev.mean(axis=0, keepdims=True)
        q_out = ctr + (q_prev - ctr) * 1.65
        q_in = ctr + (q_prev - ctr) * 1.04
        cv.fillConvexPoly(mask, np.round(q_out).astype(np.int32), 255)
        cv.fillConvexPoly(mask, np.round(q_in).astype(np.int32), 0)
        pts = cv.goodFeaturesToTrack(grays[i_from], maxCorners=300, qualityLevel=0.01, minDistance=7, mask=mask)
        if pts is None or len(pts) < 10:
            pts = cv.goodFeaturesToTrack(grays[i_from], maxCorners=300, qualityLevel=0.01, minDistance=9)
        if pts is None or len(pts) < 6:
            return q_prev.copy()
        nxt, st, _ = cv.calcOpticalFlowPyrLK(grays[i_from], grays[i_to], pts, None, winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1)
        if ok.sum() < 6:
            return q_prev.copy()
        H, _ = cv.findHomography(pts[ok], nxt[ok], cv.RANSAC, 2.5)
        if H is None:
            return q_prev.copy()
        qh = np.hstack([q_prev, np.ones((4, 1))])
        pr = (H @ qh.T).T
        return pr[:, :2] / pr[:, 2:3]

    for i in range(ref_idx + 1, len(grays)):
        quads[i] = step_track(i - 1, i)
    for i in range(ref_idx - 1, -1, -1):
        quads[i] = step_track(i + 1, i)
    del grays

    quads /= ts
    win = min(15, nm if nm % 2 == 1 else nm - 1)
    if win >= 5:
        for c_i in range(4):
            for xy in range(2):
                quads[:, c_i, xy] = savgol_filter(quads[:, c_i, xy], window_length=win, polyorder=2)

    gpu = GpuOps()
    tone_gain = np.ones(3, dtype=np.float32)
    tone_lift = np.zeros(3, dtype=np.float32)

    qc_set = {0, nm // 3, (2 * nm) // 3, nm - 1} if qc_dir else set()
    qc_rows = []
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)

    out_w, out_h = (3840, max(2, (int(round(mh * 3840.0 / mw)) // 2) * 2)) if (proxy_4k and mw > 3840) else (mw, mh)
    enc = None
    if not preview_only:
        if not out_path:
            raise ValueError("正式渲染必须提供 --out 输出路径。")
        enc = V4Encoder(
            out_path=out_path, master_path=master_path, width=out_w, height=out_h,
            rate=m_inf["rate"], codec=codec, bitrate_mbps=bitrate_mbps,
            pix_fmt="yuv420p10le", has_audio=(m_inf["audio"] > 0),
        )

    count = 0
    try:
        with AsyncFrameReader(master_path, max_queue=4) as mr, torch.inference_mode():
            for fi, m_pl in mr:
                if fi >= nm:
                    break
                if preview_only and qc_set and fi > max(qc_set):
                    break
                if preview_only and fi not in qc_set:
                    continue

                dst_q = quads[fi]
                if fi in qc_set:
                    rx0 = max(0, (int(dst_q[:, 0].min()) - 30) & ~1)
                    ry0 = max(0, (int(dst_q[:, 1].min()) - 30) & ~1)
                    rx1 = min(mw, (int(dst_q[:, 0].max()) + 32) & ~1)
                    ry1 = min(mh, (int(dst_q[:, 1].max()) + 32) & ~1)
                    ob_t, _, _ = gpu.yuv10_to_bgr_f32(
                        m_pl[0][ry0:ry1, rx0:rx1],
                        m_pl[1][ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2],
                        m_pl[2][ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2],
                    )
                    ob_np = ob_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)

                key_and_composite_quad_v45(
                    gpu, m_pl, bg_src_f32, src_loc, dst_q, tone_gain, tone_lift,
                    mw, mh, fi, screen=screen, has_purple_sweater=purple_hold, grain_sigma=0.25,
                )

                if fi in qc_set:
                    cb_t, _, _ = gpu.yuv10_to_bgr_f32(
                        m_pl[0][ry0:ry1, rx0:rx1],
                        m_pl[1][ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2],
                        m_pl[2][ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2],
                    )
                    cb_np = cb_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                    sh_q = 480
                    sw_q = max(80, int(round(ob_np.shape[1] * (sh_q / max(1, ob_np.shape[0])))))
                    row = np.hstack([cv.resize(ob_np, (sw_q, sh_q)), cv.resize(cb_np, (sw_q, sh_q))])
                    cv.putText(row, f"SCREEN-QUAD ({screen}) f={fi}", (14, 34), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                    qc_rows.append(row)

                if enc is not None:
                    enc.write(gpu.downscale_planes_10bit(m_pl, out_w, out_h) if (out_w, out_h) != (mw, mh) else m_pl)
                if fi % 48 == 0 or fi == nm - 1:
                    progress("10-bit蓝绿幕展板合成", fi + 1, nm)
        if enc is not None:
            count, _ = enc.finish()
    except Exception:
        if enc is not None:
            enc.abort()
        raise

    qc_files = []
    if qc_dir and qc_rows:
        mw_r = max(r.shape[1] for r in qc_rows)
        norm_r = [r if r.shape[1] == mw_r else cv.resize(r, (mw_r, int(round(r.shape[0] * mw_r / r.shape[1])))) for r in qc_rows]
        f_qc = Path(qc_dir) / "qc_screen_quad_1to1.jpg"
        cv.imwrite(str(f_qc), np.vstack(norm_r), [cv.IMWRITE_JPEG_QUALITY, 94])
        qc_files.append(str(f_qc))

    delivery = verify_delivery(out_path, expected_frames=nm) if (not preview_only and out_path) else None
    return {
        "mode": "screen-quad",
        "screen": screen,
        "output": str(Path(out_path).resolve()) if (out_path and not preview_only) else None,
        "frames": count,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "qc_files": qc_files,
        "delivery": delivery,
    }


def build_live_matte_session(
    master_path,
    patch_paths,
    out_npz,
    prompt=None,
    upper_ratio=0.68,
    include_boxes=None,
    exclude_boxes=None,
    cache_dir=None,
    progress=lambda *a: None,
):
    """Build or fast-update a lightweight full-timeline matte session (.npz) for live 60fps Studio canvas overlay!
    Caches raw quarter-ROI diffs separately so editing prompts or include/exclude boxes refreshes in <0.15s!
    """
    import torch
    import torch.nn.functional as F
    from sync_v4 import analyze_crop_and_sync

    master_path = str(Path(master_path).resolve())
    patch_path = str(Path(patch_paths[0]).resolve())
    m_inf = info(master_path)
    p_inf = info(patch_path)
    nm = int(m_inf["frames"])
    pw, ph = int(p_inf["width"]), int(p_inf["height"])
    rate_f = float(m_inf["rate"].split("/")[0]) / float(m_inf["rate"].split("/")[1]) if "/" in str(m_inf["rate"]) else float(m_inf["rate"])

    prompt_cfg = parse_compositing_prompt(prompt, fps=rate_f, total_frames=nm)
    if prompt_cfg.get("upper_ratio_override") is not None:
        upper_ratio = float(prompt_cfg["upper_ratio_override"])

    cdir = default_cache_dir(cache_dir)
    sync = analyze_crop_and_sync(master_path, patch_path, cache_dir=cdir, progress=progress)
    x0, y0, w_roi, h_roi = sync["roi_box"]
    sh, sw = max(32, h_roi // 4), max(32, w_roi // 4)

    raw_fp = file_fingerprint(master_path, patch_path, extra="rawdiff_v62")
    raw_cache = cdir / f"rawdiff_{raw_fp}.npz"
    if raw_cache.is_file():
        rd = np.load(str(raw_cache))
        diffs_q = rd["diffs_q"]
        ref_bgr_q = rd["ref_bgr_q"]
    else:
        gpu = GpuOps()
        M_local = sync["M_crop"].copy()
        M_local[0, 2] -= x0
        M_local[1, 2] -= y0
        M_inv = cv.invertAffineTransform(M_local)
        gx = torch.arange(w_roi, device=gpu.device, dtype=torch.float32)
        gy = torch.arange(h_roi, device=gpu.device, dtype=torch.float32)
        xs = (M_inv[0, 0] * gx[None, :] + M_inv[0, 1] * gy[:, None] + M_inv[0, 2] + 0.5) * (2.0 / pw) - 1.0
        ys = (M_inv[1, 0] * gx[None, :] + M_inv[1, 1] * gy[:, None] + M_inv[1, 2] + 0.5) * (2.0 / ph) - 1.0
        grid = torch.stack([xs, ys], dim=-1)[None].contiguous()

        stride_p1 = 2 if (nm >= 24 and not sync["dropped_frames"]) else 1
        diffs_q = np.zeros((nm, sh, sw), dtype=np.float16)
        gains_raw = np.ones((nm, 3), dtype=np.float32)
        biases_raw = np.zeros((nm, 3), dtype=np.float32)
        ref_bgr_q = np.zeros((sh, sw, 3), dtype=np.uint8)
        from compositor_v4 import _fit_linear_color_gpu
        cp = av.open(patch_path)
        vp = cp.streams.video[0]; vp.thread_type = "AUTO"
        p_gen = cp.decode(vp)
        p_cur, p_buf, p_raw = -1, {}, {}

        def get_p(idx):
            nonlocal p_cur
            idx = max(0, int(idx))
            if idx in p_buf:
                return p_buf[idx]
            if idx in p_raw:
                pl_p, mat, rng = extract_planes_10bit_meta(p_raw.pop(idx))
                pb, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=mat, color_range=rng)
                p_buf[idx] = F.grid_sample(pb, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp_(0.0, 255.0)
                return p_buf[idx]
            while p_cur < idx:
                try:
                    fr = next(p_gen)
                except StopIteration:
                    break
                p_cur += 1
                if p_cur == idx:
                    pl_p, mat, rng = extract_planes_10bit_meta(fr)
                    pb, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=mat, color_range=rng)
                    p_buf[p_cur] = F.grid_sample(pb, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp_(0.0, 255.0)
                else:
                    p_raw[p_cur] = fr
                for old in list(p_raw.keys()):
                    if old < p_cur - 3:
                        del p_raw[old]
                for old in list(p_buf.keys()):
                    if old < p_cur - 10:
                        del p_buf[old]
            return p_buf.get(idx, next(iter(p_buf.values())))

        try:
            with AsyncFrameReader(master_path, max_queue=6, roi_box=(x0, y0, w_roi, h_roi), frame_stride=stride_p1) as mr, torch.inference_mode():
                for m_idx, m_pl in mr:
                    if m_idx >= len(sync["plan_p0"]):
                        break
                    m_bgr, _, _ = gpu.yuv10_to_bgr_f32(m_pl[0], m_pl[1], m_pl[2])
                    p_bgr = get_p(int(sync["plan_p0"][m_idx]))
                    g, bi = _fit_linear_color_gpu(m_bgr, p_bgr)
                    gains_raw[m_idx] = g
                    biases_raw[m_idx] = bi
                    gt = torch.tensor(g, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                    bt = torch.tensor(bi, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                    ms = F.interpolate(m_bgr, size=(sh, sw), mode="area")
                    ps = F.interpolate((p_bgr * gt + bt).clamp_(0.0, 255.0), size=(sh, sw), mode="area")
                    if m_idx == 0 or abs(m_idx - nm // 3) <= stride_p1:
                        ref_bgr_q = ms[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                    diffs_q[m_idx] = torch.max(torch.abs(gpu.gaussian_blur_rep(ms - ps, 1.0)), dim=1)[0][0].cpu().numpy().astype(np.float16)
                    if m_idx % 60 == 0:
                        progress("提取实时蒙版特征", m_idx, nm)
        finally:
            cp.close()

        if stride_p1 > 1:
            for i in range(nm):
                if (i % stride_p1) != 0:
                    prev_i = i - 1
                    next_i = min(nm - 1, i + 1)
                    if (next_i % stride_p1) != 0:
                        next_i = prev_i
                    diffs_q[i] = ((diffs_q[prev_i].astype(np.float32) + diffs_q[next_i].astype(np.float32)) * 0.5).astype(np.float16)
                    gains_raw[i] = 0.5 * (gains_raw[prev_i] + gains_raw[next_i])
                    biases_raw[i] = 0.5 * (biases_raw[prev_i] + biases_raw[next_i])
        np.savez_compressed(str(raw_cache), diffs_q=diffs_q, ref_bgr_q=ref_bgr_q, gains_raw=gains_raw, biases_raw=biases_raw)

    sx_q, sy_q = sw / float(w_roi), sh / float(h_roi)
    inc_q = [((b[0] - x0) * sx_q, (b[1] - y0) * sy_q, (b[2] - x0) * sx_q, (b[3] - y0) * sy_q) for b in include_boxes] if include_boxes else None
    exc_q = [((b[0] - x0) * sx_q, (b[1] - y0) * sy_q, (b[2] - x0) * sx_q, (b[3] - y0) * sy_q) for b in exclude_boxes] if exclude_boxes else None

    masks_smooth, zones = build_persistent_face_mattes_q(
        diffs_q,
        ref_bgr_q=ref_bgr_q,
        upper_ratio=upper_ratio,
        protect_foliage=prompt_cfg.get("protect_foliage", True),
        prompt_cfg=prompt_cfg,
        include_boxes_q=inc_q,
        exclude_boxes_q=exc_q,
    )
    person_zones_master = [
        [idx + 1, int(round(x0 + z[0] / sx_q)), int(round(y0 + z[1] / sy_q)), int(round(x0 + z[2] / sx_q)), int(round(y0 + z[3] / sy_q))]
        for idx, z in enumerate(zones)
    ]
    np.savez_compressed(str(out_npz), masks_smooth=masks_smooth, roi_box=np.array([x0, y0, w_roi, h_roi], dtype=np.int32))
    return {
        "npz_path": str(out_npz),
        "roi_box": [x0, y0, w_roi, h_roi],
        "person_zones": person_zones_master,
        "prompt_summary": prompt_cfg["summary_cn"],
        "sync_type": sync["sync_type"],
        "dropped_frames": sync["dropped_frames"],
    }
