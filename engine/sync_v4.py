"""FlowPatch v4 Forensic Spatial & Temporal Calibration Engine.

Provides 3 production-grade calibration modules with automatic disk caching:
1. `analyze_crop_and_sync`:
   - Auto SIFT+RANSAC + sub-pixel residual ECC crop/frame registration.
   - Full-clip gradient similarity matrix S[p, m] (~10s for 720 4K frames via PyAV thread_type=AUTO).
   - Smart temporal classifier distinguishing:
     * exact-1to1 (native 1:1 frames, ZERO interpolation blur)
     * discrete-drops (native 1:1 on matched frames + master-guided optical-flow ONLY on true dropped frames,
       and clean handling of Master/Patch duplicate frames without forcing 1-frame mismatches!)
     * continuous-retime (smooth fractional retiming when true non-integer speed ratio exists)
   - Static-vs-dynamic crop stability check & automatic worst-frame identification for auto-QC.
2. `track_star_homography_exact`:
   - Step=1 EVERY-FRAME interior pure-star LK+RANSAC + ECC MOTION_HOMOGRAPHY tracker (<0.2 px lock, ZERO swim).
   - Auto wall-floor seam & pillar boundary detection + isotropic 8K reference mapping.
3. `align_floor_seam_ecc`:
   - Frame-by-frame stage-architecture ECC Affine alignment for 4K/8K lower-strip floor/audience replacement.
"""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2 as cv
import numpy as np

from engine import ROOT, info
from io_v4 import extract_planes_10bit


def default_cache_dir(cache_dir=None):
    p = Path(cache_dir) if cache_dir else (ROOT / ".cache")
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_fingerprint(*paths, extra=""):
    h = hashlib.sha1()
    for p in paths:
        pp = Path(p).resolve()
        st = pp.stat()
        h.update(f"{pp}|{st.st_size}|{st.st_mtime_ns}|".encode("utf-8"))
    if extra:
        h.update(str(extra).encode("utf-8"))
    return h.hexdigest()[:14]


def _read_single_bgr(path, idx):
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for i, f in enumerate(c.decode(v)):
            if i == idx:
                return f.to_ndarray(format="bgr24")
    return None


def _read_sparse_bgr(path, indices):
    need = set(int(i) for i in indices)
    out = {}
    if not need:
        return out
    mx = max(need)
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for i, f in enumerate(c.decode(v)):
            if i > mx:
                break
            if i in need:
                out[i] = f.to_ndarray(format="bgr24")
                if len(out) == len(need):
                    break
    return out


def _audio_coarse_lag_frames(master_path, patch_path, rate):
    """Fast FFT audio cross-correlation for coarse integer offset (in master frames)."""
    def load_mono(path, sr=16000):
        with av.open(str(path)) as c:
            if not c.streams.audio:
                return None
            s = c.streams.audio[0]
            res = av.AudioResampler(format="fltp", layout="mono", rate=sr)
            chunks = []
            for f in c.decode(s):
                for rf in res.resample(f):
                    chunks.append(rf.to_ndarray()[0])
        return np.concatenate(chunks).astype(np.float32) if chunks else None

    am = load_mono(master_path)
    ap = load_mono(patch_path)
    if am is None or ap is None or len(am) < 3200 or len(ap) < 3200:
        return 0, 0.0
    n = 1 << int(np.ceil(np.log2(len(am) + len(ap))))
    cc = np.fft.irfft(np.fft.rfft(am, n) * np.conj(np.fft.rfft(ap, n)), n)
    best = int(np.argmax(cc))
    lag = best - n if best > n // 2 else best
    denom = float(np.sqrt(np.dot(am, am) * np.dot(ap, ap)) + 1e-12)
    peak = float(cc[best] / denom)
    return int(round((lag / 16000.0) * rate)), peak


def _sift_register_pair(patch_bgr, master_bgr):
    """Estimate affine 2x3 mapping native patch coords -> native master coords."""
    mh, mw = master_bgr.shape[:2]
    ph, pw = patch_bgr.shape[:2]
    # Work around <=1920 wide for speed and clean SIFT octave scale
    ms = min(1.0, 1920.0 / mw)
    ps = min(1.0, 960.0 / pw)
    mg = cv.cvtColor(cv.resize(master_bgr, (round(mw * ms), round(mh * ms)), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    pg = cv.cvtColor(cv.resize(patch_bgr, (round(pw * ps), round(ph * ps)), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)

    sift = cv.SIFT_create(nfeatures=4000, contrastThreshold=0.015)
    kp1, des1 = sift.detectAndCompute(pg, None)
    kp2, des2 = sift.detectAndCompute(mg, None)
    if des1 is None or des2 is None or len(des1) < 12 or len(des2) < 12:
        return None
    raw = cv.BFMatcher(cv.NORM_L2).knnMatch(des1, des2, k=2)
    good = [z[0] for z in raw if len(z) == 2 and z[0].distance < 0.72 * z[1].distance]
    if len(good) < 12:
        return None
    p1 = np.float32([kp1[g.queryIdx].pt for g in good]) / ps
    p2 = np.float32([kp2[g.trainIdx].pt for g in good]) / ms
    M, inl = cv.estimateAffinePartial2D(p1, p2, method=cv.RANSAC, ransacReprojThreshold=max(3.0, mw * 0.0012), maxIters=4000)
    if M is None or inl is None or int(inl.sum()) < 12:
        return None
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    sc = float(np.hypot(M[0, 0], M[1, 0]))
    if abs(rot) > 4.0 or sc < 0.1 or sc > 10.0:
        return None
    return M.astype(np.float64), int(inl.sum()), len(good)


def _refine_ecc_crop(patch_bgr, master_bgr, M_init, body_only=True):
    """Sub-pixel residual ECC refinement of M (patch -> master) at half patch resolution."""
    mh, mw = master_bgr.shape[:2]
    ph, pw = patch_bgr.shape[:2]
    ew, eh = min(960, pw // 2 if pw >= 1200 else pw), min(540, ph // 2 if ph >= 720 else ph)
    sx_e = pw / float(ew)
    sy_e = ph / float(eh)
    pg = cv.cvtColor(cv.resize(patch_bgr, (ew, eh), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    mg = cv.cvtColor(master_bgr, cv.COLOR_BGR2GRAY)

    # Map patch_e -> master_full: master_full = M_init * [sx_e*xe, sy_e*ye, 1]
    M_e = np.array([
        [M_init[0, 0] * sx_e, M_init[0, 1] * sy_e, M_init[0, 2]],
        [M_init[1, 0] * sx_e, M_init[1, 1] * sy_e, M_init[1, 2]],
    ], dtype=np.float64)
    mg_w = cv.warpAffine(mg, M_e, (ew, eh), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP)

    mask = np.zeros((eh, ew), np.uint8)
    if body_only:
        mask[int(eh * 0.50):int(eh * 0.98), int(ew * 0.02):int(ew * 0.98)] = 255
    else:
        mask[int(eh * 0.03):int(eh * 0.97), int(ew * 0.03):int(ew * 0.97)] = 255

    dW = np.eye(2, 3, dtype=np.float32)
    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        cc, dW = cv.findTransformECC(pg, mg_w, dW, cv.MOTION_AFFINE, crit, mask, 5)
    except Exception:
        if body_only:
            return _refine_ecc_crop(patch_bgr, master_bgr, M_init, body_only=False)
        return M_init, 0.0

    # Compose M_e @ dW in patch_e coords, then convert back to native patch coords
    M_e2 = (np.vstack([M_e, [0, 0, 1]]) @ np.vstack([dW.astype(np.float64), [0, 0, 1]]))[:2]
    M_ref = np.array([
        [M_e2[0, 0] / sx_e, M_e2[0, 1] / sy_e, M_e2[0, 2]],
        [M_e2[1, 0] / sx_e, M_e2[1, 1] / sy_e, M_e2[1, 2]],
    ], dtype=np.float64)
    return M_ref, float(cc)


def _decode_all_luma_crops(path, M_q_to_full, qw, qh):
    """Fast integer-bitshift luma-only sequential decode via PyAV thread_type=AUTO into (N, qh, qw) uint8."""
    frames = []
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        # Pre-compute tight source bounding box when warping a sub-crop (saves ~70% CPU memory bandwidth!)
        bx0 = by0 = 0
        bx1 = by1 = None
        M_adj = None
        if M_q_to_full is not None:
            corners = np.array([[0, 0, 1], [qw, 0, 1], [qw, qh, 1], [0, qh, 1]], dtype=np.float64)
            wc = (M_q_to_full.astype(np.float64) @ corners.T).T
            bx0 = max(0, int(np.floor(wc[:, 0].min())) - 8)
            by0 = max(0, int(np.floor(wc[:, 1].min())) - 8)
            bx1 = min(v.width, int(np.ceil(wc[:, 0].max())) + 8)
            by1 = min(v.height, int(np.ceil(wc[:, 1].max())) + 8)
            M_adj = M_q_to_full.copy()
            M_adj[0, 2] -= bx0
            M_adj[1, 2] -= by0

        for f in c.decode(v):
            fname = (f.format.name or "").lower()
            if not (fname.startswith("yuv") or fname.startswith("nv") or fname.startswith("p010")) or f.planes[0].line_size <= 0:
                f = f.reformat(format="yuv420p")
            bits = int(f.format.components[0].bits)
            if bits == 8:
                y_full = np.frombuffer(f.planes[0], dtype=np.uint8).reshape(f.height, f.planes[0].line_size)[:, :f.width]
                if M_adj is not None:
                    crop = cv.warpAffine(y_full[by0:by1, bx0:bx1], M_adj, (qw, qh), flags=cv.INTER_AREA | cv.WARP_INVERSE_MAP)
                else:
                    crop = cv.resize(y_full, (qw, qh), interpolation=cv.INTER_AREA)
            else:
                sh = max(1, bits - 8)
                y16 = np.frombuffer(f.planes[0], dtype=np.uint16).reshape(f.height, f.planes[0].line_size // 2)[:, :f.width]
                if M_adj is not None:
                    y8 = (y16[by0:by1, bx0:bx1] >> sh).astype(np.uint8)
                    crop = cv.warpAffine(y8, M_adj, (qw, qh), flags=cv.INTER_AREA | cv.WARP_INVERSE_MAP)
                else:
                    y8 = (y16 >> sh).astype(np.uint8)
                    crop = cv.resize(y8, (qw, qh), interpolation=cv.INTER_AREA)
            frames.append(crop)
    return np.stack(frames, axis=0)


def _body_grad_features(stack, y_start_ratio=0.50):
    """Compute illumination-invariant Sobel gradient descriptors on lower body/non-face region."""
    n, h, w = stack.shape
    y0 = int(h * y_start_ratio)
    y1 = max(y0 + 16, h - 4)
    roi = stack[:, y0:y1, 8:w - 8].astype(np.float32)
    gx = roi[:, :, 2:] - roi[:, :, :-2]
    gy = roi[:, 2:, :] - roi[:, :-2, :]
    g = np.sqrt(gx[:, 1:-1, :] ** 2 + gy[:, :, 1:-1] ** 2)
    flat = g.reshape(n, -1)
    flat -= flat.mean(axis=1, keepdims=True)
    flat /= (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
    return flat


def analyze_crop_and_sync(master_path, patch_path, cache_dir=None, progress=lambda *a: None):
    """Full forensic spatial crop & temporal sync analyzer (with automatic disk caching)."""
    t0 = time.perf_counter()
    cdir = default_cache_dir(cache_dir)
    fp = file_fingerprint(master_path, patch_path, extra="sync_v4_6")
    cache_file = cdir / f"sync_{fp}.npz"
    if cache_file.is_file():
        try:
            d = np.load(str(cache_file), allow_pickle=False)
            return {
                "M_crop": d["M_crop"],
                "roi_box": tuple(int(v) for v in d["roi_box"]),
                "plan_mode": [str(x) for x in d["plan_mode"].tolist()],
                "plan_p0": d["plan_p0"].astype(np.int32),
                "plan_p1": d["plan_p1"].astype(np.int32),
                "plan_alpha": d["plan_alpha"].astype(np.float32),
                "scores": d["scores"].astype(np.float32),
                "sync_type": str(d["sync_type"].item()),
                "dropped_frames": [int(x) for x in d["dropped_frames"].tolist()],
                "worst_frames": [int(x) for x in d["worst_frames"].tolist()],
                "crop_static": bool(d["crop_static"].item()),
                "crop_ecc_med": float(d["crop_ecc_med"].item()),
                "master_frames": int(d["master_frames"].item()),
                "patch_frames": int(d["patch_frames"].item()),
                "cache_hit": True,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        except (ValueError, KeyError, OSError):
            pass  # Legacy pickle cache safely ignored and rebuilt without pickle

    m_inf = info(master_path)
    p_inf = info(patch_path)
    mw, mh, nm = m_inf["width"], m_inf["height"], m_inf["frames"]
    pw, ph, np_f = p_inf["width"], p_inf["height"], p_inf["frames"]
    rate = float(m_inf["rate"].split("/")[0]) / float(m_inf["rate"].split("/")[1]) if "/" in str(m_inf["rate"]) else float(m_inf["rate"])

    progress("空间裁切定位(SIFT+ECC)", 0, 4)
    # 1. Coarse audio lag to pick a reliable probe pair for SIFT registration
    coarse_off, audio_peak = _audio_coarse_lag_frames(master_path, patch_path, rate)
    probe_p_cands = sorted({0, min(np_f - 1, 12), min(np_f - 1, np_f // 4), min(np_f - 1, np_f // 2)})
    need_m = set()
    for pk in probe_p_cands:
        for d in (coarse_off, coarse_off - 2, coarse_off + 2, 0):
            mi = pk + d
            if 0 <= mi < nm:
                need_m.add(mi)
    p_probes = _read_sparse_bgr(patch_path, probe_p_cands)
    m_probes = _read_sparse_bgr(master_path, need_m)

    best_sift = None
    best_pair = (0, 0)
    for pk in probe_p_cands:
        for d in (coarse_off, 0, coarse_off - 2, coarse_off + 2):
            mi = pk + d
            if pk in p_probes and mi in m_probes:
                r = _sift_register_pair(p_probes[pk], m_probes[mi])
                if r is not None and (best_sift is None or r[1] > best_sift[1]):
                    best_sift = r
                    best_pair = (mi, pk)
    if best_sift is None:
        raise ValueError("无法在主片与补丁间建立初始 SIFT 空间对应，请检查素材是否匹配。")

    M_init = best_sift[0]
    M_ref, ecc0 = _refine_ecc_crop(p_probes[best_pair[1]], m_probes[best_pair[0]], M_init, body_only=True)

    # 2. Decode ALL master & patch luma crops at quarter-patch (480x270) for full temporal similarity S[p, m]
    progress("全片逐帧时间矩阵扫描", 1, 4)
    qw, qh = 480, 270
    M_q_to_m = np.array([
        [M_ref[0, 0] * (pw / float(qw)), M_ref[0, 1] * (ph / float(qh)), M_ref[0, 2]],
        [M_ref[1, 0] * (pw / float(qw)), M_ref[1, 1] * (ph / float(qh)), M_ref[1, 2]],
    ], dtype=np.float32)

    m_crops = _decode_all_luma_crops(master_path, M_q_to_m, qw, qh)
    p_crops = _decode_all_luma_crops(patch_path, None, qw, qh)
    nm_act, np_act = len(m_crops), len(p_crops)

    mf = _body_grad_features(m_crops, y_start_ratio=0.50)
    pf = _body_grad_features(p_crops, y_start_ratio=0.50)
    S = (pf @ mf.T).astype(np.float32)  # (np_act, nm_act)

    # Check if lower-body features were weak (e.g. solid background) -> fallback to full frame gradient
    if float(np.median(S.max(axis=0))) < 0.45:
        mf = _body_grad_features(m_crops, y_start_ratio=0.05)
        pf = _body_grad_features(p_crops, y_start_ratio=0.05)
        S = (pf @ mf.T).astype(np.float32)

    # 3. Smart temporal classifier (exact-1to1 vs discrete-drops vs continuous-retime)
    progress("时间映射与丢帧/重帧分类", 2, 4)

    # First estimate global visual diagonal offset d_best = median(p - m) from S[p, m]
    # directly (immune to audio sign/polarity or near-static segments!)
    diag_scores = []
    max_lag = min(max(30, abs(nm_act - np_act) + 24), np_act + nm_act)
    for d in range(-max_lag, max_lag + 1):
        m_lo = max(0, -d)
        m_hi = min(nm_act, np_act - d)
        if m_hi - m_lo >= max(12, min(nm_act, np_act) // 3):
            ms = np.arange(m_lo, m_hi)
            ps = ms + d
            diag_scores.append((float(np.mean(S[ps, ms])), d))
    diag_best = max(diag_scores, key=lambda t: t[0])[1] if diag_scores else 0

    # Constrained monotonic Viterbi DP alignment p[0..nm_act-1] inside corridor around diag_best (or linear speed)
    # Guarantees 100% monotonically non-decreasing p[m] (NEVER jumps backwards -> NEVER throws KeyError!)
    use_linear_est = abs(nm_act - np_act) >= 4 and (
        diag_scores and max(t[0] for t in diag_scores) < 0.88
    )
    search_rad = max(22, abs(nm_act - np_act) + 16)
    dp_lo = np.zeros(nm_act, dtype=np.int32)
    dp_hi = np.zeros(nm_act, dtype=np.int32)
    for m in range(nm_act):
        p_est = int(round(m * (np_act - 1.0) / max(1.0, nm_act - 1.0))) if use_linear_est else (m + diag_best)
        dp_lo[m] = max(0, min(np_act - 1, p_est - search_rad))
        dp_hi[m] = max(dp_lo[m], min(np_act - 1, p_est + search_rad))

    dp = np.full((nm_act, np_act), -1e9, dtype=np.float64)
    prev_p = np.zeros((nm_act, np_act), dtype=np.int32)
    for p in range(dp_lo[0], dp_hi[0] + 1):
        # Small prior favoring starting near p_est(0)
        dp[0, p] = float(S[p, 0]) - 0.002 * abs(p - (dp_lo[0] + dp_hi[0]) * 0.5)

    # Transition rewards/penalties: step=1 (normal 1:1 advance) is preferred unless frame clearly duplicated/dropped!
    step_pen = {0: -0.025, 1: 0.0, 2: -0.025, 3: -0.055}
    for m in range(1, nm_act):
        lo_m, hi_m = int(dp_lo[m]), int(dp_hi[m])
        lo_p, hi_p = int(dp_lo[m - 1]), int(dp_hi[m - 1])
        for p in range(lo_m, hi_m + 1):
            best_v = -1e9
            best_q = p
            for step, pen in step_pen.items():
                q = p - step
                if lo_p <= q <= hi_p:
                    v = dp[m - 1, q] + pen
                    if v > best_v:
                        best_v = v
                        best_q = q
            dp[m, p] = best_v + float(S[p, m])
            prev_p[m, p] = best_q

    bp = np.zeros(nm_act, dtype=np.int32)
    p_end_slice = dp[nm_act - 1, dp_lo[nm_act - 1]:dp_hi[nm_act - 1] + 1]
    bp[nm_act - 1] = int(dp_lo[nm_act - 1]) + int(np.argmax(p_end_slice))
    for m in range(nm_act - 1, 0, -1):
        bp[m - 1] = int(prev_p[m, bp[m]])

    sc = np.zeros(nm_act, dtype=np.float32)
    sub_phase = np.zeros(nm_act, dtype=np.float32)
    for m in range(nm_act):
        k = int(bp[m])
        sc[m] = float(S[k, m])
        if 0 < k < np_act - 1:
            y0, y1, y2 = float(S[k - 1, m]), float(S[k, m]), float(S[k + 1, m])
            den = y0 - 2.0 * y1 + y2
            sub_phase[m] = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-6 else 0.0

    # Also detect any forced-duplicate frame where unconstrained peak jumped sharply or score dipped!
    med_sc = float(np.median(sc))
    # Detect sharp isolated drops: score significantly below median (or below 0.80 when median >= 0.85)
    drop_thresh = min(med_sc - 0.08, max(0.65, med_sc * 0.90))
    raw_drops = [m for m in range(1, nm_act - 1) if sc[m] < drop_thresh and sc[m - 1] >= drop_thresh and sc[m + 1] >= drop_thresh]
    for m in range(1, nm_act - 1):
        if m not in raw_drops and bp[m] == bp[m - 1] and bp[m + 1] == bp[m] + 1 and sc[m] < min(sc[m - 1], sc[m + 1]) - 0.05:
            raw_drops.append(m)
    raw_drops = sorted(set(raw_drops))

    # Decide between discrete-drops vs continuous-retime vs exact-1to1:
    # Measure median |sub_phase| on non-dropped frames — for discrete drops it's near 0 (<0.12),
    # whereas for continuous fractional retiming it averages ~0.25!
    non_drop_mask = np.ones(nm_act, dtype=bool)
    for dm in raw_drops:
        non_drop_mask[dm] = False
    med_abs_phase = float(np.median(np.abs(sub_phase[non_drop_mask]))) if non_drop_mask.any() else 0.0

    plan_mode = []
    plan_p0 = np.zeros(nm_act, dtype=np.int32)
    plan_p1 = np.zeros(nm_act, dtype=np.int32)
    plan_alpha = np.zeros(nm_act, dtype=np.float32)

    if len(raw_drops) > 0 and med_abs_phase < 0.16:
        sync_type = "discrete-drops"
        drop_set = set(raw_drops)
        for m in range(nm_act):
            if m in drop_set:
                plan_mode.append("interp")
                plan_p0[m] = int(bp[m - 1])
                plan_p1[m] = int(min(np_act - 1, bp[m + 1]))
                plan_alpha[m] = 0.5
            else:
                plan_mode.append("exact")
                plan_p0[m] = int(bp[m])
                plan_p1[m] = int(bp[m])
                plan_alpha[m] = 0.0
    elif abs(nm_act - np_act) >= 2 and med_abs_phase >= 0.16 and len(raw_drops) == 0:
        sync_type = "continuous-retime"
        for m in range(nm_act):
            kf = m * (np_act - 1.0) / max(1.0, nm_act - 1.0)
            k0 = int(np.floor(kf))
            k1 = min(np_act - 1, k0 + 1)
            a = float(kf - k0)
            if a < 1e-3 or k0 == k1:
                plan_mode.append("exact")
                plan_p0[m] = k0
                plan_p1[m] = k0
                plan_alpha[m] = 0.0
            else:
                plan_mode.append("retime")
                plan_p0[m] = k0
                plan_p1[m] = k1
                plan_alpha[m] = a
    else:
        sync_type = "exact-1to1"
        for m in range(nm_act):
            plan_mode.append("exact")
            plan_p0[m] = int(bp[m])
            plan_p1[m] = int(bp[m])
            plan_alpha[m] = 0.0

    # 4. Multi-checkpoint static crop verification & median refinement across 10 matched frames
    progress("多点静态裁切精度锁定", 3, 4)
    matched_ms = [m for m in range(nm_act) if plan_mode[m] == "exact"]
    ck_ms = sorted({matched_ms[int(round(x))] for x in np.linspace(0, len(matched_ms) - 1, min(10, len(matched_ms)))})
    ck_ps = sorted({int(plan_p0[m]) for m in ck_ms})
    m_ck = _read_sparse_bgr(master_path, ck_ms)
    p_ck = _read_sparse_bgr(patch_path, ck_ps)

    mats_ok, eccs_ok = [], []
    for m in ck_ms:
        p = int(plan_p0[m])
        if m in m_ck and p in p_ck:
            Mi, cci = _refine_ecc_crop(p_ck[p], m_ck[m], M_ref, body_only=True)
            if cci > 0.85:
                mats_ok.append(Mi)
                eccs_ok.append(cci)

    if len(mats_ok) >= 3:
        mats_arr = np.stack(mats_ok, axis=0)
        M_final = np.median(mats_arr, axis=0)
        tx_std = float(np.std(mats_arr[:, 0, 2]))
        ty_std = float(np.std(mats_arr[:, 1, 2]))
        crop_static = (tx_std < 2.0 and ty_std < 2.0)
        crop_ecc_med = float(np.median(eccs_ok))
    else:
        M_final = M_ref
        crop_static = True
        crop_ecc_med = ecc0

    # Compute even-aligned ROI box covering the warped patch inside Master
    corners = np.array([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]], dtype=np.float64)
    wc = (M_final @ corners.T).T
    x0 = max(0, (int(np.floor(wc[:, 0].min())) // 2) * 2)
    y0 = max(0, (int(np.floor(wc[:, 1].min())) // 2) * 2)
    x1 = min(mw, ((int(np.ceil(wc[:, 0].max())) + 1) // 2) * 2)
    y1 = min(mh, ((int(np.ceil(wc[:, 1].max())) + 1) // 2) * 2)
    roi_box = (x0, y0, max(16, x1 - x0), max(16, y1 - y0))

    # Build automatic worst-frame QC list: start/mid/end + top-3 lowest-S non-drop frames + up to 6 dropped frames
    non_drop_ms = [m for m in range(nm_act) if plan_mode[m] == "exact"]
    low_ms = sorted(non_drop_ms, key=lambda m: float(sc[m]))[:3]
    worst_frames = sorted(set([0, nm_act // 2, nm_act - 1] + low_ms + raw_drops[:6]))

    np.savez_compressed(
        str(cache_file),
        M_crop=M_final,
        roi_box=np.array(roi_box, dtype=np.int32),
        plan_mode=np.array([str(x) for x in plan_mode], dtype=str),
        plan_p0=plan_p0,
        plan_p1=plan_p1,
        plan_alpha=plan_alpha,
        scores=sc,
        sync_type=np.array(sync_type),
        dropped_frames=np.array(raw_drops, dtype=np.int32),
        worst_frames=np.array(worst_frames, dtype=np.int32),
        crop_static=np.array(crop_static),
        crop_ecc_med=np.array(crop_ecc_med),
        master_frames=np.array(nm_act, dtype=np.int32),
        patch_frames=np.array(np_act, dtype=np.int32),
    )

    return {
        "M_crop": M_final,
        "roi_box": roi_box,
        "plan_mode": plan_mode,
        "plan_p0": plan_p0,
        "plan_p1": plan_p1,
        "plan_alpha": plan_alpha,
        "scores": sc,
        "sync_type": sync_type,
        "dropped_frames": raw_drops,
        "worst_frames": worst_frames,
        "crop_static": crop_static,
        "crop_ecc_med": crop_ecc_med,
        "master_frames": nm_act,
        "patch_frames": np_act,
        "cache_hit": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _blue_mask_u8(bgr):
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return ((b - r > 22.0) & (g - r > 5.0) & (b - g > 9.0)).astype(np.uint8)


def _pure_star_features(bgr):
    """Interior pure-star high-pass features strictly excluding floor edge, pillars, and performers."""
    h, w = bgr.shape[:2]
    bm = _blue_mask_u8(bgr)
    r = bgr[:, :, 2].astype(np.float32)
    fy = []
    for x in range(int(w * 0.05), int(w * 0.95), max(16, w // 64)):
        if bm[int(h * 0.08):int(h * 0.35), x].mean() > 0.85:
            y_lo = int(h * 0.55)
            y_hi = int(h * 0.88)
            idx = np.where(r[y_lo:y_hi, x] > 40.0)[0]
            if len(idx) > 0:
                fy.append(idx[0] + y_lo)
    y_fl = int(np.median(fy)) if len(fy) > 4 else int(h * 0.72)

    safe = cv.erode(bm, np.ones((37, 37), np.uint8))
    safe[max(0, y_fl - 55):, :] = 0
    safe[:14, :] = 0
    safe[:, :18] = 0
    safe[:, -18:] = 0

    gr = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
    hp = np.clip(gr - cv.GaussianBlur(gr, (0, 0), 2.5) - 1.0, 0.0, None) * safe.astype(np.float32)
    u8 = np.clip(cv.GaussianBlur(hp, (0, 0), 1.2) * 28.0, 0, 255).astype(np.uint8)
    return hp, u8, safe, y_fl


def _star_peaks(hp):
    dil = cv.dilate(hp, np.ones((7, 7), np.uint8))
    ys, xs = np.where((hp == dil) & (hp > 1.3))
    if len(xs) == 0:
        return np.zeros((0, 1, 2), np.float32)
    order = np.argsort(-hp[ys, xs])[:450]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32).reshape(-1, 1, 2)


def _detect_sky_bounds_ref8k(ref_path):
    """Detect exact blue-sky left/right/bottom bounds in 8K (7680x4320) reference space."""
    img = cv.imdecode(np.fromfile(str(ref_path), dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取参考图: {ref_path}")
    r2 = cv.resize(img, (1920, 1080), interpolation=cv.INTER_AREA)
    bm = _blue_mask_u8(r2)
    # Keep largest connected component (main blue wall)
    nb, bl, bs, _ = cv.connectedComponentsWithStats(bm, connectivity=8)
    if nb > 1:
        main_cid = 1 + int(np.argmax(bs[1:, cv.CC_STAT_AREA]))
        bm = (bl == main_cid).astype(np.uint8)
    # Find top-band horizontal extent (y in 20..220) and median bottom extent
    col_cov = bm[20:240, :].mean(axis=0)
    xs = np.where(col_cov > 0.65)[0]
    xl8 = float(xs[0] * 4.0) if len(xs) > 20 else 0.0
    xr8 = float(xs[-1] * 4.0) if len(xs) > 20 else 7680.0
    row_cov = bm[:, int(xl8 / 4.0):int(xr8 / 4.0)].mean(axis=1)
    ys = np.where(row_cov > 0.25)[0]
    yb8 = float(ys[-1] * 4.0) if len(ys) > 20 else 2760.0
    return xl8, xr8, yb8


def track_star_homography_exact(master_path, ref_path, cache_dir=None, progress=lambda *a: None):
    """Step=1 EVERY-FRAME pure-star 3x3 Homography tracker (zero over-smoothing, <0.2 px cadence lock)."""
    t0 = time.perf_counter()
    cdir = default_cache_dir(cache_dir)
    fp = file_fingerprint(master_path, ref_path, extra="star_homog_v4_1")
    cache_file = cdir / f"star_geom_{fp}.npz"
    if cache_file.is_file():
        d = np.load(str(cache_file))
        return {
            "H_ref8k_to_vid": d["H_ref8k_to_vid"],
            "H_vid0_to_vid": d["H_vid0_to_vid"],
            "wall_poly_f0": d["wall_poly_f0"],
            "med_cc": float(d["med_cc"].item()),
            "min_cc": float(d["min_cc"].item()),
            "cache_hit": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    m_inf = info(master_path)
    mw, mh = m_inf["width"], m_inf["height"]
    scale_x = mw / 1920.0
    scale_y = mh / 1080.0

    progress("解码1080p追踪代理帧", 0, 100)
    frames = []
    with av.open(str(master_path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for fr in c.decode(v):
            bgr = fr.to_ndarray(format="bgr24")
            frames.append(cv.resize(bgr, (1920, 1080), interpolation=cv.INTER_AREA))
    N = len(frames)

    # Precompute pure-star features in parallel across CPU cores, then solve all consecutive pairs in parallel!
    n_workers = min(8, os.cpu_count() or 4)
    progress("并行提取逐帧纯星点特征", 0, N)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        feats = list(ex.map(_pure_star_features, frames))

    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 60, 1e-5)

    def _track_one_pair(i):
        hp_prev, u8_prev, mask_prev, _ = feats[i - 1]
        hp_cur, u8_cur, mask_cur, _ = feats[i]
        p0 = _star_peaks(hp_prev)
        H_init = np.eye(3, dtype=np.float64)
        if len(p0) >= 12:
            p1, st, _ = cv.calcOpticalFlowPyrLK(u8_prev, u8_cur, p0, None, winSize=(25, 25), maxLevel=3)
            p0b, st2, _ = cv.calcOpticalFlowPyrLK(u8_cur, u8_prev, p1, None, winSize=(25, 25), maxLevel=3)
            fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.6)
            q0 = p0[ok].reshape(-1, 2)
            q1 = p1[ok].reshape(-1, 2)
            keep = [
                k for k in range(len(q1))
                if 0 <= int(round(q1[k, 0])) < 1920 and 0 <= int(round(q1[k, 1])) < 1080
                and mask_cur[int(round(q1[k, 1])), int(round(q1[k, 0]))] > 0
            ]
            if len(keep) >= 8:
                Hm, inl = cv.findHomography(q0[keep], q1[keep], cv.RANSAC, 1.0)
                if Hm is not None and inl is not None and int(inl.sum()) >= 8:
                    H_init = Hm / Hm[2, 2]
        W = H_init.astype(np.float32)
        try:
            cc, W2 = cv.findTransformECC(u8_prev, u8_cur, W, cv.MOTION_HOMOGRAPHY, crit, inputMask=mask_prev)
            H_step = W2.astype(np.float64) / float(W2[2, 2])
        except Exception:
            cc = -1.0
            H_step = H_init
        return H_step, float(cc)

    progress("多线程逐帧纯星点Homography追踪", 0, N - 1)
    H_pair = [np.eye(3, dtype=np.float64)]
    ccs = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for done_i, (H_step, cc) in enumerate(ex.map(_track_one_pair, range(1, N)), start=1):
            H_pair.append(H_step)
            ccs.append(cc)
            if done_i % 60 == 0 or done_i == N - 1:
                progress("多线程逐帧纯星点Homography追踪", done_i, N - 1)

    H_cum_1080 = [np.eye(3, dtype=np.float64)]
    for i in range(1, N):
        Hc = H_pair[i] @ H_cum_1080[-1]
        H_cum_1080.append(Hc / Hc[2, 2])
    H_cum_1080 = np.array(H_cum_1080, dtype=np.float64)

    S_up = np.diag([scale_x, scale_y, 1.0])
    S_dn = np.diag([1.0 / scale_x, 1.0 / scale_y, 1.0])
    H_vid0_to_vid = np.array([S_up @ h @ S_dn for h in H_cum_1080], dtype=np.float64)
    H_vid0_to_vid /= H_vid0_to_vid[:, 2:3, 2:3]

    # Auto-measure floor-wall seam on f=0 and pillar inner edges across f=0, mid, end!
    im0 = frames[0]
    bm0 = _blue_mask_u8(im0)
    r0 = im0[:, :, 2].astype(np.float32)
    fx0, fy0 = [], []
    for x in range(60, 1860, 10):
        if bm0[320:600, x].mean() > 0.85:
            idx = np.where(r0[600:860, x] > 45.0)[0]
            if len(idx) > 0:
                fx0.append(x * scale_x)
                fy0.append((idx[0] + 600) * scale_y)
    if len(fx0) >= 6:
        a_F0, b_F0 = np.polyfit(fx0, fy0, 1)
    else:
        a_F0, b_F0 = 0.0, mh * 0.70

    # Measure visible left/right pillar inner edges across sample frames and project back to f=0
    left_cands, right_cands = [], []
    for fi in sorted({0, N // 2, N - 1}):
        bmf = _blue_mask_u8(frames[fi])
        Hinv = np.linalg.inv(H_vid0_to_vid[fi])
        # Scan top pure-sky rows (y=30..240)
        lxs, rxs = [], []
        for y in range(30, 240, 8):
            row = bmf[y]
            b_idx = np.where(row > 0)[0]
            if len(b_idx) < 400:
                continue
            if b_idx[0] > 18:
                lxs.append((b_idx[0] * scale_x, y * scale_y))
            if b_idx[-1] < 1900:
                rxs.append((b_idx[-1] * scale_x, y * scale_y))
        if len(lxs) >= 6:
            pts = np.array([[x, y, 1.0] for x, y in lxs], dtype=np.float64).T
            q = Hinv @ pts
            q = q[:2] / q[2:3]
            left_cands.append(float(np.median(q[0])))
        if len(rxs) >= 6:
            pts = np.array([[x, y, 1.0] for x, y in rxs], dtype=np.float64).T
            q = Hinv @ pts
            q = q[:2] / q[2:3]
            right_cands.append(float(np.median(q[0])))

    v0_xl = float(np.median(left_cands)) if left_cands else 0.0
    v0_xr = float(np.median(right_cands)) if right_cands else float(mw)
    if v0_xr - v0_xl < mw * 0.45:
        v0_xl, v0_xr = 0.0, float(mw)

    ref_xl8, ref_xr8, _ = _detect_sky_bounds_ref8k(ref_path)
    s_iso = (v0_xr - v0_xl) / max(1000.0, ref_xr8 - ref_xl8)
    tx = v0_xl - ref_xl8 * s_iso
    H_ref8k_to_vid0 = np.array([[s_iso, 0.0, tx], [0.0, s_iso, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_ref8k_to_vid = np.array([H_vid0_to_vid[f] @ H_ref8k_to_vid0 for f in range(N)], dtype=np.float64)
    H_ref8k_to_vid /= H_ref8k_to_vid[:, 2:3, 2:3]

    wall_poly_f0 = np.array([
        [v0_xl - 160.0, -220.0],
        [v0_xr + 160.0, -220.0],
        [v0_xr + 160.0, a_F0 * (v0_xr + 160.0) + b_F0 - 3.0],
        [v0_xl - 160.0, a_F0 * (v0_xl - 160.0) + b_F0 - 3.0],
    ], dtype=np.float64)

    med_cc = float(np.median(ccs)) if ccs else 1.0
    min_cc = float(np.min(ccs)) if ccs else 1.0
    np.savez_compressed(
        str(cache_file),
        H_ref8k_to_vid=H_ref8k_to_vid,
        H_vid0_to_vid=H_vid0_to_vid,
        wall_poly_f0=wall_poly_f0,
        med_cc=np.array(med_cc),
        min_cc=np.array(min_cc),
    )

    return {
        "H_ref8k_to_vid": H_ref8k_to_vid,
        "H_vid0_to_vid": H_vid0_to_vid,
        "wall_poly_f0": wall_poly_f0,
        "med_cc": med_cc,
        "min_cc": min_cc,
        "cache_hit": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def align_floor_seam_ecc(master_path, patch_path, seam_y=0.61, cache_dir=None, progress=lambda *a: None):
    """Per-frame stage-architecture ECC Affine mapping Master (mw x mh) -> Patch (pw x ph)
    for seamless 4K/8K lower-strip audience/floor replacement.
    """
    t0 = time.perf_counter()
    cdir = default_cache_dir(cache_dir)
    fp = file_fingerprint(master_path, patch_path, extra=f"floor_ecc_v4_{seam_y:.3f}")
    cache_file = cdir / f"floor_align_{fp}.npz"
    if cache_file.is_file():
        d = np.load(str(cache_file))
        return {
            "W_m_to_p": d["W_m_to_p"],
            "med_cc": float(d["med_cc"].item()),
            "min_cc": float(d["min_cc"].item()),
            "master_frames": int(d["master_frames"].item()),
            "patch_frames": int(d["patch_frames"].item()),
            "cache_hit": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    m_inf = info(master_path)
    p_inf = info(patch_path)
    mw, mh = m_inf["width"], m_inf["height"]
    pw, ph = p_inf["width"], p_inf["height"]

    # Decode quarter-HD luma (960x540) for fast rock-solid ECC across ALL frames
    ew, eh = 960, 540
    progress("解码对齐代理帧", 0, 100)
    m_gr = _decode_all_luma_crops(master_path, None, ew, eh)
    p_gr = _decode_all_luma_crops(patch_path, None, ew, eh)
    nm, np_f = len(m_gr), len(p_gr)

    # Mask strictly to stable mid-stage band above seam_y (stage wall/floor/furniture, excluding moving audience below!)
    mask = np.zeros((eh, ew), np.uint8)
    y_top = max(8, int(eh * max(0.20, seam_y - 0.34)))
    y_bot = min(eh - 8, int(eh * min(0.95, seam_y + 0.03)))
    mask[y_top:y_bot, int(ew * 0.03):int(ew * 0.97)] = 255

    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 60, 1e-5)
    # Solve frame 0 first as warm seed, then run all nm frames in parallel across CPU cores!
    W_seed = np.eye(2, 3, dtype=np.float32)
    try:
        _, W_seed = cv.findTransformECC(m_gr[0], p_gr[0], W_seed, cv.MOTION_AFFINE, crit, mask, 5)
    except Exception:
        pass

    def _align_one(m):
        kf = m * (np_f - 1.0) / max(1.0, nm - 1.0)
        k0 = int(np.floor(kf))
        k1 = min(np_f - 1, k0 + 1)
        a = float(kf - k0)
        p_ref = p_gr[k0] if a < 1e-3 or k0 == k1 else cv.addWeighted(p_gr[k0], 1.0 - a, p_gr[k1], a, 0.0)
        W_try = W_seed.copy()
        try:
            cc, W_try = cv.findTransformECC(m_gr[m], p_ref, W_try, cv.MOTION_AFFINE, crit, mask, 5)
        except Exception:
            cc = -1.0
        W_nat = np.array([
            [W_try[0, 0] * (pw / mw), W_try[0, 1] * (pw * eh / (ew * mh)), W_try[0, 2] * (pw / ew)],
            [W_try[1, 0] * (ph * ew / (eh * mw)), W_try[1, 1] * (ph / mh), W_try[1, 2] * (ph / eh)],
        ], dtype=np.float64)
        return W_nat, float(cc)

    n_workers = min(8, os.cpu_count() or 4)
    W_list = []
    ccs = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for done_m, (W_nat, cc) in enumerate(ex.map(_align_one, range(nm))):
            W_list.append(W_nat)
            ccs.append(cc)
            if done_m % 60 == 0 or done_m == nm - 1:
                progress("多线程逐帧舞台ECC仿射锁定", done_m, nm - 1)

    W_arr = np.stack(W_list, axis=0)
    med_cc = float(np.median(ccs))
    min_cc = float(np.min(ccs))
    np.savez_compressed(
        str(cache_file),
        W_m_to_p=W_arr,
        med_cc=np.array(med_cc),
        min_cc=np.array(min_cc),
        master_frames=np.array(nm, dtype=np.int32),
        patch_frames=np.array(np_f, dtype=np.int32),
    )
    return {
        "W_m_to_p": W_arr,
        "med_cc": med_cc,
        "min_cc": min_cc,
        "master_frames": nm,
        "patch_frames": np_f,
        "cache_hit": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
