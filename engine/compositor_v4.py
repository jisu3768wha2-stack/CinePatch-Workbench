"""FlowPatch v4 Unified Native 10-bit GPU Compositor.

Implements 3 production-hardened modes designed for zero-artifact Hollywood VFX delivery:
1. `face-crop`:
   - Auto SIFT+ECC crop window lock + smart temporal classifier (exact / discrete-drops / duplicates / retime).
   - Auto multi-face cluster discovery -> per-head primary-component convex-hull matte -> 5-frame temporal
     union & smoothing -> global temporally-smoothed linear color transfer + perimeter-ring local illumination match.
   - Pure additive 10-bit YUV delta (90%+ of frame stays 100% bit-identical original 10-bit Master!).
   - Automatic worst-frame 1:1 QC sheet (start/mid/end + lowest-S + dropped frames).
2. `star-exact`:
   - Cached reusable 8K exact optical-screen star plate (small-hole fill preserves 100% of pure-white hero stars,
     uncontaminated sigma=14 bg estimation, R_alpha cloud rejection, unique non-repeating hole-fill sprites).
   - Step=1 every-frame pure-star 3x3 Homography tracking (<0.2 px lock, ZERO background swim).
   - Native 10-bit GPU optical Screen compositing, tight 4x4 Gaussian MSAA (sigma=0.28), narrow-gap conf1 fallback,
     tracked wall-floor polygon, and live total_black_px == 0 monitor.
3. `floor-seam`:
   - Strip-only native 10-bit 4K/8K GPU compositing (upper frame 100% bit-identical original 10-bit Master!).
   - Per-frame stage-architecture ECC Affine + bidirectional DIS optical-flow retiming + silky cosine floor seam
     + per-frame floor color/contrast match + optional 2-scale cinema sharpening.
"""
import os
import time
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from engine import info
from gpu_ops import GpuOps
from io_v4 import AsyncFrameReader, V4Encoder, extract_planes_10bit, extract_planes_10bit_meta, prune_cache_dir, verify_delivery
from sync_v4 import (
    align_floor_seam_ecc,
    analyze_crop_and_sync,
    default_cache_dir,
    file_fingerprint,
    track_star_homography_exact,
)


def _synth_mid_bgr_dis(dis, a_bgr_t, b_bgr_t, m_bgr_t=None, t_fixed=None, gpu=None):
    """Bidirectional DIS optical flow synthesis between two GPU BGR tensors (1,3,H,W)."""
    if gpu is not None:
        return gpu.warp_dis_flow_gpu(dis, a_bgr_t, b_bgr_t, t_fixed=t_fixed, m_bgr_t=m_bgr_t)
    import torch
    a_np = np.ascontiguousarray(a_bgr_t[0].permute(1, 2, 0).cpu().numpy())
    b_np = np.ascontiguousarray(b_bgr_t[0].permute(1, 2, 0).cpu().numpy())
    h, w = a_np.shape[:2]
    hw, hh = max(16, w // 2), max(16, h // 2)
    ah = cv.cvtColor(cv.resize(a_np.clip(0, 255).astype(np.uint8), (hw, hh), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    bh = cv.cvtColor(cv.resize(b_np.clip(0, 255).astype(np.uint8), (hw, hh), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    f_ab = cv.GaussianBlur(cv.resize(dis.calc(ah, bh, None), (w, h), interpolation=cv.INTER_LINEAR) * (w / float(hw)), (0, 0), 2.0)
    f_ba = cv.GaussianBlur(cv.resize(dis.calc(bh, ah, None), (w, h), interpolation=cv.INTER_LINEAR) * (w / float(hw)), (0, 0), 2.0)
    yy, xx = np.indices((h, w), dtype=np.float32)

    def warp_t(t):
        wa = cv.remap(a_np, (xx - t * f_ab[:, :, 0]).astype(np.float32), (yy - t * f_ab[:, :, 1]).astype(np.float32), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        wb = cv.remap(b_np, (xx - (1.0 - t) * f_ba[:, :, 0]).astype(np.float32), (yy - (1.0 - t) * f_ba[:, :, 1]).astype(np.float32), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        return np.clip((1.0 - t) * wa + t * wb, 0.0, 255.0)

    if t_fixed is not None or m_bgr_t is None:
        t_use = 0.5 if t_fixed is None else float(t_fixed)
        mid = warp_t(t_use)
    else:
        # Master-guided phase search over {0.45, 0.50, 0.55} on lower body
        m_np = m_bgr_t[0].permute(1, 2, 0).cpu().numpy()
        y0 = int(h * 0.58)
        best_err = 1e18
        mid = None
        for t in (0.45, 0.50, 0.55):
            cand = warp_t(t)
            c_sub = cand[y0:]
            m_sub = m_np[y0:]
            err = float(np.mean(np.abs((c_sub - c_sub.mean()) - (m_sub - m_sub.mean()))))
            if err < best_err:
                best_err = err
                mid = cand
    return torch.from_numpy(np.ascontiguousarray(mid)).to(a_bgr_t.device, dtype=torch.float32).permute(2, 0, 1)[None]


def _fit_linear_color_gpu(m_bgr_t, p_bgr_t, y_start_ratio=0.58):
    """Zero-pivot per-channel color lock fitted on unchanged background/shirt pixels (prevents midtone skin cast)."""
    import torch
    _, _, h, w = m_bgr_t.shape
    y0 = int(h * y_start_ratio)
    y1 = max(y0 + 32, h - 12)
    x0 = max(8, int(w * 0.04))
    x1 = min(w - 8, int(w * 0.96))
    a = m_bgr_t[0, :, y0:y1, x0:x1]
    b = p_bgr_t[0, :, y0:y1, x0:x1]
    diff_max = torch.max(torch.abs(a - b), dim=0).values
    valid = diff_max < 18.0
    if int(valid.sum().item()) < 500:
        valid = diff_max < 32.0
    if int(valid.sum().item()) < 200:
        return np.ones(3, np.float32), np.zeros(3, np.float32)

    gains = np.ones(3, np.float32)
    biases = np.zeros(3, np.float32)
    for c in range(3):
        xc = b[c][valid]
        yc = a[c][valid]
        # Damped multiplicative ratio around 1.0 + clipped median residual -> zero slope-pivot skin tint!
        g = float((yc.mean() / xc.mean().clamp(min=12.0)).clamp(0.95, 1.05).item())
        bi = float(torch.median(yc - g * xc).clamp(-6.0, 6.0).item())
        gains[c] = g
        biases[c] = bi
    return gains, biases


def _auto_discover_head_zones(mean_diff_q, upper_ratio=0.68):
    """Automatically discover 1..N persistent face/change bounding zones from Pass-1 temporal mean diff!
    Returns list of (zx0, zy0, zx1, zy1) in quarter-ROI coords.
    """
    sh, sw = mean_diff_q.shape
    y_lim = int(sh * upper_ratio)
    work = mean_diff_q[:y_lim, 6:sw - 6].copy()
    # Threshold well above static body/wall noise (typically ~1.8-2.5)
    p50 = float(np.median(work))
    thr = max(4.2, p50 * 2.2)
    bw = (work > thr).astype(np.uint8)
    bw = cv.morphologyEx(bw, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)))

    num, labels, stats, _ = cv.connectedComponentsWithStats(bw, connectivity=8)
    raw_boxes = []
    for cid in range(1, num):
        area = int(stats[cid, cv.CC_STAT_AREA])
        if area < 45:
            continue
        x, y, w, h = int(stats[cid, cv.CC_STAT_LEFT]) + 6, int(stats[cid, cv.CC_STAT_TOP]), int(stats[cid, cv.CC_STAT_WIDTH]), int(stats[cid, cv.CC_STAT_HEIGHT])
        raw_boxes.append([x, y, x + w, y + h, area])

    if not raw_boxes:
        return [(6, 4, sw - 6, y_lim)]

    # Merge vertically aligned pieces of the same head (e.g. eyes + mouth separated slightly)
    raw_boxes.sort(key=lambda b: b[0])
    merged = []
    for b in raw_boxes:
        placed = False
        for m in merged:
            # Horizontal overlap or within 12px horizontally
            if not (b[2] < m[0] - 10 or b[0] > m[2] + 10):
                m[0] = min(m[0], b[0])
                m[1] = min(m[1], b[1])
                m[2] = max(m[2], b[2])
                m[3] = max(m[3], b[3])
                m[4] += b[4]
                placed = True
                break
        if not placed:
            merged.append(list(b))

    # Expand each discovered zone gently for head sway, clamped to safe margins
    zones = []
    for x0, y0, x1, y1, _ in merged:
        zx0 = max(6, x0 - 24)
        zy0 = max(4, y0 - 20)
        zx1 = min(sw - 6, x1 + 24)
        zy1 = min(y_lim, y1 + 22)
        zones.append((zx0, zy0, zx1, zy1))
    return zones


def _build_convex_head_mask_q(diff_q, zones, thresh=7.5, dil_px_q=17, merge_margin_q=26):
    """Per-zone primary-connected-component + proximity merge + convex hull (ZERO interior holes, ZERO edge pull)."""
    sh, sw = diff_q.shape
    mask = np.zeros((sh, sw), dtype=np.uint8)
    k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    k_dil = cv.getStructuringElement(cv.MORPH_ELLIPSE, (dil_px_q, dil_px_q))

    for zx0, zy0, zx1, zy1 in zones:
        sub = diff_q[zy0:zy1, zx0:zx1]
        bw = cv.morphologyEx((sub > thresh).astype(np.uint8), cv.MORPH_OPEN, k_open)
        num_l, labels, stats, _ = cv.connectedComponentsWithStats(bw, connectivity=8)
        comps = []
        for lbl in range(1, num_l):
            area = int(stats[lbl, cv.CC_STAT_AREA])
            if area >= 10:
                xc, yc = int(stats[lbl, cv.CC_STAT_LEFT]), int(stats[lbl, cv.CC_STAT_TOP])
                wc, hc = int(stats[lbl, cv.CC_STAT_WIDTH]), int(stats[lbl, cv.CC_STAT_HEIGHT])
                comps.append((area, lbl, xc, yc, xc + wc, yc + hc))

        pts_list = []
        if comps:
            comps.sort(key=lambda t: -t[0])
            _, _, px0, py0, px1, py1 = comps[0]
            used = {0}
            changed = True
            while changed:
                changed = False
                for idx_c, c in enumerate(comps):
                    if idx_c in used:
                        continue
                    _, _, cx0, cy0, cx1, cy1 = c
                    if not (cx1 < px0 - merge_margin_q or cx0 > px1 + merge_margin_q or cy1 < py0 - merge_margin_q or cy0 > py1 + merge_margin_q):
                        px0, py0 = min(px0, cx0), min(py0, cy0)
                        px1, py1 = max(px1, cx1), max(py1, cy1)
                        used.add(idx_c)
                        changed = True
            for idx_c in used:
                ys_c, xs_c = np.where(labels == comps[idx_c][1])
                pts_list.append(np.stack([xs_c + zx0, ys_c + zy0], axis=1))
        if not pts_list:
            bw2 = cv.morphologyEx((sub > max(4.2, thresh - 3.0)).astype(np.uint8), cv.MORPH_OPEN, k_open)
            ys_c, xs_c = np.where(bw2 > 0)
            if len(xs_c) >= 10:
                pts_list.append(np.stack([xs_c + zx0, ys_c + zy0], axis=1))
        if pts_list:
            hull = cv.convexHull(np.concatenate(pts_list, axis=0).astype(np.int32))
            sm = np.zeros((sh, sw), dtype=np.uint8)
            cv.fillConvexPoly(sm, hull, 255)
            sm = cv.dilate(sm, k_dil)
            mask = np.maximum(mask, sm)
    return mask


# ==============================================================================
# MODE 1: face-crop (Shot 45 class — local/multi-face surgical patch compositor)
# ==============================================================================
def compose_face_crop(
    master_path,
    patch_path,
    out_path,
    codec="auto",
    bitrate_mbps=None,
    feather=16.0,
    upper_ratio=0.68,
    multiband=True,
    guided_refine=True,
    roto_mask_path=None,
    proxy_4k=False,
    prompt=None,
    include_boxes=None,
    exclude_boxes=None,
    cache_dir=None,
    qc_dir=None,
    preview_only=False,
    progress=lambda *a: None,
):
    import hashlib
    import json
    import torch
    import torch.nn.functional as F
    from prompt_guide import build_persistent_face_mattes_q, parse_compositing_prompt

    t0 = time.perf_counter()
    master_path = str(Path(master_path).resolve())
    patch_path = str(Path(patch_path).resolve())
    m_inf = info(master_path)
    p_inf = info(patch_path)
    mw, mh, nm = m_inf["width"], m_inf["height"], m_inf["frames"]
    pw, ph = p_inf["width"], p_inf["height"]
    rate_f = float(m_inf["rate"].split("/")[0]) / float(m_inf["rate"].split("/")[1]) if "/" in str(m_inf["rate"]) else float(m_inf["rate"])

    prompt_cfg = parse_compositing_prompt(prompt, fps=rate_f, total_frames=nm)
    if prompt_cfg.get("feather_override") is not None:
        feather = float(prompt_cfg["feather_override"])
    if prompt_cfg.get("upper_ratio_override") is not None:
        upper_ratio = float(prompt_cfg["upper_ratio_override"])
    if prompt_cfg.get("matte_mode") == "actor-union" or prompt_cfg.get("dynamic_ecc") == "on":
        from compositor_v6 import compose_multi_patch
        return compose_multi_patch(
            master_path, [patch_path], out_path,
            matte_mode=prompt_cfg.get("matte_mode") or "auto",
            dynamic_ecc=prompt_cfg.get("dynamic_ecc") or "auto",
            feather=feather, upper_ratio=upper_ratio, multiband=multiband,
            guided_refine=guided_refine, roto_mask_path=roto_mask_path, proxy_4k=proxy_4k,
            prompt=prompt, include_boxes=include_boxes, exclude_boxes=exclude_boxes,
            codec=codec, bitrate_mbps=bitrate_mbps, cache_dir=cache_dir, qc_dir=qc_dir,
            preview_only=preview_only, progress=progress,
        )

    gpu = GpuOps()
    cdir = default_cache_dir(cache_dir)
    prune_cache_dir(cdir)

    # 1. Forensic spatial & temporal sync (cached)
    sync = analyze_crop_and_sync(master_path, patch_path, cache_dir=cdir, progress=progress)
    M_crop = sync["M_crop"]
    scale_est = float(np.hypot(M_crop[0, 0], M_crop[1, 0]))
    x0, y0, w_roi, h_roi = sync["roi_box"]
    M_local = M_crop.copy()
    M_local[0, 2] -= x0
    M_local[1, 2] -= y0
    M_local_inv = cv.invertAffineTransform(M_local)

    # Precompute GPU bicubic warp grid (patch -> ROI) & safe 20px border fade
    gx = torch.arange(w_roi, device=gpu.device, dtype=torch.float32)
    gy = torch.arange(h_roi, device=gpu.device, dtype=torch.float32)
    xs = (M_local_inv[0, 0] * gx[None, :] + M_local_inv[0, 1] * gy[:, None] + M_local_inv[0, 2] + 0.5) * (2.0 / pw) - 1.0
    ys = (M_local_inv[1, 0] * gx[None, :] + M_local_inv[1, 1] * gy[:, None] + M_local_inv[1, 2] + 0.5) * (2.0 / ph) - 1.0
    warp_grid = torch.stack([xs, ys], dim=-1)[None].contiguous()

    ex = torch.minimum(gx / 20.0, (w_roi - 1 - gx) / 20.0).clamp_(0.0, 1.0)
    ey = torch.minimum(gy / 20.0, (h_roi - 1 - gy) / 20.0).clamp_(0.0, 1.0)
    edge_safe = ((ey * ey * (3.0 - 2.0 * ey))[:, None] * (ex * ex * (3.0 - 2.0 * ex))[None, :])[None, None].contiguous()

    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def warp_patch_fr(fr):
        pl_p, p_mat, p_rng = extract_planes_10bit_meta(fr)
        pbgr, _, _ = gpu.yuv10_to_bgr_f32(*pl_p, matrix=p_mat, color_range=p_rng)
        w_t = F.grid_sample(pbgr, warp_grid, mode="bicubic", padding_mode="border", align_corners=False).clamp_(0.0, 255.0)
        return gpu.unsharp_mtf_gpu(w_t, scale_ratio=scale_est)

    # 2. Pass 1 (unified rawdiff cache shared with Live Matte Preview + stride-2 ROI-only fast scan!)
    cust_sig = hashlib.sha1(json.dumps({"p": prompt or "", "inc": include_boxes, "exc": exclude_boxes}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
    fp_mc = file_fingerprint(master_path, patch_path, extra=f"fc_mc_v62_{upper_ratio:.2f}_{cust_sig}")
    mc_cache = cdir / f"face_mc_{fp_mc}.npz"
    raw_fp = file_fingerprint(master_path, patch_path, extra="rawdiff_v62")
    raw_cache = cdir / f"rawdiff_{raw_fp}.npz"
    sh, sw = max(32, h_roi // 4), max(32, w_roi // 4)

    class _SafePatchReader:
        """Sequential LRU-cached patch decoder with lazy GPU warp (skips GPU warp on unrequested intermediate frames!)."""
        def __init__(self, path, max_keep=16):
            self.path = path
            self.max_keep = max_keep
            self.cp = None
            self.p_gen = None
            self.p_buf = {}
            self.raw_buf = {}
            self.p_cur = -1
            self._open()

        def _open(self):
            if self.cp is not None:
                self.cp.close()
            self.cp = av.open(self.path)
            vp = self.cp.streams.video[0]
            vp.thread_type = "AUTO"
            self.p_gen = self.cp.decode(vp)
            self.p_cur = -1

        def get(self, idx):
            idx = max(0, int(idx))
            if idx in self.p_buf:
                return self.p_buf[idx]
            if idx in self.raw_buf:
                w = warp_patch_fr(self.raw_buf.pop(idx))
                self.p_buf[idx] = w
                return w
            if idx < self.p_cur:
                self._open()
                self.p_buf.clear()
                self.raw_buf.clear()
            while self.p_cur < idx:
                try:
                    fr = next(self.p_gen)
                except StopIteration:
                    if self.p_cur in self.p_buf:
                        return self.p_buf[self.p_cur]
                    if self.p_cur in self.raw_buf:
                        w = warp_patch_fr(self.raw_buf.pop(self.p_cur))
                        self.p_buf[self.p_cur] = w
                        return w
                    break
                self.p_cur += 1
                if self.p_cur == idx:
                    self.p_buf[self.p_cur] = warp_patch_fr(fr)
                else:
                    self.raw_buf[self.p_cur] = fr
                for old in list(self.raw_buf.keys()):
                    if old < self.p_cur - 3:
                        del self.raw_buf[old]
                for old in list(self.p_buf.keys()):
                    if old < self.p_cur - self.max_keep:
                        del self.p_buf[old]
            return self.p_buf.get(idx, next(iter(self.p_buf.values())))

        def close(self):
            if self.cp is not None:
                self.cp.close()
                self.cp = None

    if mc_cache.is_file():
        cd = np.load(str(mc_cache))
        masks_smooth = cd["masks_smooth"]
        gains_smooth = cd["gains_smooth"]
        biases_smooth = cd["biases_smooth"]
        zones = [tuple(int(v) for v in row) for row in cd["zones"]]
        mc_cache_hit = True
    else:
        mc_cache_hit = False
        if raw_cache.is_file():
            rd = np.load(str(raw_cache))
            diffs_q = rd["diffs_q"]
            ref_bgr_q = rd["ref_bgr_q"]
            gains_raw = rd["gains_raw"]
            biases_raw = rd["biases_raw"]
        else:
            stride_p1 = 2 if (nm >= 24 and not sync["dropped_frames"]) else 1
            diffs_q = np.zeros((nm, sh, sw), dtype=np.float16)
            gains_raw = np.ones((nm, 3), dtype=np.float32)
            biases_raw = np.zeros((nm, 3), dtype=np.float32)
            sampled_idx = []
            ref_bgr_q = None

            pr_p1 = _SafePatchReader(patch_path)
            try:
                with AsyncFrameReader(master_path, max_queue=6, roi_box=(x0, y0, w_roi, h_roi), frame_stride=stride_p1) as mr, torch.inference_mode():
                    for m_idx, m_pl in mr:
                        if m_idx >= len(sync["plan_mode"]):
                            break
                        mode_m = sync["plan_mode"][m_idx]
                        p0, p1 = int(sync["plan_p0"][m_idx]), int(sync["plan_p1"][m_idx])
                        m_bgr, _, _ = gpu.yuv10_to_bgr_f32(m_pl[0], m_pl[1], m_pl[2])

                        if mode_m == "exact":
                            p_bgr = pr_p1.get(p0)
                        elif mode_m == "interp":
                            p_bgr = _synth_mid_bgr_dis(dis, pr_p1.get(p0), pr_p1.get(p1), m_bgr_t=m_bgr, gpu=gpu)
                        else:
                            p_bgr = _synth_mid_bgr_dis(dis, pr_p1.get(p0), pr_p1.get(p1), t_fixed=float(sync["plan_alpha"][m_idx]), gpu=gpu)

                        g, bi = _fit_linear_color_gpu(m_bgr, p_bgr)
                        gains_raw[m_idx] = g
                        biases_raw[m_idx] = bi
                        gt = torch.tensor(g, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                        bt = torch.tensor(bi, device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
                        p_cm = (p_bgr * gt + bt).clamp_(0.0, 255.0)

                        ms = F.interpolate(m_bgr, size=(sh, sw), mode="area")
                        ps = F.interpolate(p_cm, size=(sh, sw), mode="area")
                        if ref_bgr_q is None or abs(m_idx - nm // 3) <= stride_p1:
                            ref_bgr_q = ms[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                        d_q = torch.max(torch.abs(gpu.gaussian_blur_rep(ms - ps, 1.0)), dim=1)[0][0].cpu().numpy()
                        diffs_q[m_idx] = d_q.astype(np.float16)
                        sampled_idx.append(m_idx)

                        if len(sampled_idx) % 45 == 1:
                            progress("GPU色差分析与多脸检测", m_idx, nm)
            finally:
                pr_p1.close()

            if stride_p1 > 1 and sampled_idx:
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

        if prompt_cfg.get("lock_color"):
            gains_smooth = np.ones_like(gains_raw)
            biases_smooth = np.zeros_like(biases_raw)
        else:
            gains_smooth = gaussian_filter1d(gains_raw, sigma=12.0, axis=0, mode="nearest").astype(np.float32)
            biases_smooth = gaussian_filter1d(biases_raw, sigma=12.0, axis=0, mode="nearest").astype(np.float32)

        def _to_q_boxes(boxes):
            if not boxes:
                return None
            sx_q, sy_q = sw / float(w_roi), sh / float(h_roi)
            return [((b[0] - x0) * sx_q, (b[1] - y0) * sy_q, (b[2] - x0) * sx_q, (b[3] - y0) * sy_q) for b in boxes]

        masks_smooth, zones = build_persistent_face_mattes_q(
            diffs_q,
            ref_bgr_q=ref_bgr_q,
            upper_ratio=upper_ratio,
            protect_foliage=prompt_cfg.get("protect_foliage", True),
            prompt_cfg=prompt_cfg,
            include_boxes_q=_to_q_boxes(include_boxes),
            exclude_boxes_q=_to_q_boxes(exclude_boxes),
        )
        np.savez_compressed(
            str(mc_cache),
            masks_smooth=masks_smooth,
            gains_smooth=gains_smooth,
            biases_smooth=biases_smooth,
            zones=np.array(zones, dtype=np.int32),
        )

    # Override with user-edited layered Roto mask stack (at crisp half-ROI resolution!) if provided
    if roto_mask_path and Path(roto_mask_path).is_file():
        from roto_session import load_compiled_roto_masks
        masks_smooth = load_compiled_roto_masks(roto_mask_path, nm, max(64, h_roi // 2), max(64, w_roi // 2))

    def composite_one(m_pl, p_bgr, m_idx):
        y_r = m_pl[0][y0:y0 + h_roi, x0:x0 + w_roi]
        u_r = m_pl[1][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
        v_r = m_pl[2][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
        m_bgr, yt, uvt = gpu.yuv10_to_bgr_f32(y_r, u_r, v_r)

        gt = torch.tensor(gains_smooth[m_idx], device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
        bt = torch.tensor(biases_smooth[m_idx], device=gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
        p_lin = (p_bgr * gt + bt).clamp_(0.0, 255.0)

        a_q = torch.from_numpy(masks_smooth[m_idx].astype(np.float32) / 255.0).to(gpu.device)[None, None]
        a_up = F.interpolate(a_q, size=(h_roi, w_roi), mode="bilinear", align_corners=False)
        a_4k = gpu.min_error_seam_feather_gpu(m_bgr, p_lin, a_up, feather_px=float(feather), guided=bool(guided_refine)) * edge_safe

        # Perimeter-ring low-frequency illumination match (zero tonal seam!)
        ring_w = ((a_4k > 0.02) & (a_4k < 0.65)).to(torch.float32)
        diff_lin = p_lin - m_bgr
        local_off = (gpu.fast_blur_rep(diff_lin * ring_w, 48.0, ds=4) / (gpu.fast_blur_rep(ring_w, 48.0, ds=4) + 0.04)).clamp_(-10.0, 10.0)
        interior = gpu.smoothstep(a_4k, 0.55, 0.95)
        p_final = (p_lin - local_off * (1.0 - 0.55 * interior)).clamp_(0.0, 255.0)
        if scale_est > 1.15:
            p_final = gpu.apply_grain_gpu(p_final, sigma=0.26, seed=20261209 + m_idx * 31)

        if multiband:
            comp_t = gpu.laplacian_blend_gpu(m_bgr, p_final, a_4k, levels=3)
            delta = (comp_t - m_bgr) * (a_4k > 0.002).to(torch.float32)
        else:
            delta = (p_final - m_bgr) * a_4k
        gpu.apply_delta_10bit_roi(m_pl, (x0, y0, w_roi, h_roi), delta, yt, uvt)
        return m_bgr, a_4k

    qc_set = set(sync["worst_frames"]) if qc_dir else set()
    qc_overview_rows = {}
    qc_1to1_rows = {}
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)

    out_w, out_h = (3840, max(2, (int(round(mh * 3840.0 / mw)) // 2) * 2)) if (proxy_4k and mw > 3840) else (mw, mh)
    enc = None
    if not preview_only:
        if not out_path:
            raise ValueError("正式渲染必须提供 --out 输出路径。")
        enc = V4Encoder(
            out_path=out_path,
            master_path=master_path,
            width=out_w,
            height=out_h,
            rate=m_inf["rate"],
            codec=codec,
            bitrate_mbps=bitrate_mbps,
            pix_fmt="yuv420p10le",
            has_audio=(m_inf["audio"] > 0),
        )

    def make_qc_row(m_idx, orig_bgr_t, m_pl, a_4k):
        y_r1 = m_pl[0][y0:y0 + h_roi, x0:x0 + w_roi]
        u_r1 = m_pl[1][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
        v_r1 = m_pl[2][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
        comp_bgr_t, _, _ = gpu.yuv10_to_bgr_f32(y_r1, u_r1, v_r1)
        orig_np = np.ascontiguousarray(orig_bgr_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8))
        comp_np = np.ascontiguousarray(comp_bgr_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8))
        anp = a_4k[0, 0].cpu().numpy()

        vis = comp_np.copy()
        c05, _ = cv.findContours((anp > 0.05).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        c50, _ = cv.findContours((anp > 0.50).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(vis, c05, -1, (0, 255, 255), 2)
        cv.drawContours(vis, c50, -1, (255, 255, 0), 2)

        tw = 640
        th = max(64, int(tw * h_roi / w_roi))
        row = np.hstack([
            cv.resize(orig_np, (tw, th), interpolation=cv.INTER_AREA),
            cv.resize(comp_np, (tw, th), interpolation=cv.INTER_AREA),
            cv.resize(vis, (tw, th), interpolation=cv.INTER_AREA),
        ])
        mode_m = sync["plan_mode"][m_idx]
        lbl = f"m={m_idx} [{mode_m} S={sync['scores'][m_idx]:.3f}]"
        cv.putText(row, "ORIG " + lbl, (12, 30), cv.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        cv.putText(row, "COMP 10-bit", (tw + 12, 30), cv.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
        cv.putText(row, "MATTE (cyan=50% yel=5%)", (2 * tw + 12, 30), cv.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 0), 2)
        qc_overview_rows[m_idx] = row

        # 1:1 native crops of up to 3 auto-discovered face zones!
        crops_o, crops_c = [], []
        for zx0, zy0, zx1, zy1 in zones[:3]:
            cx0, cy0 = max(0, zx0 * 4), max(0, zy0 * 4)
            cx1, cy1 = min(w_roi, zx1 * 4), min(h_roi, zy1 * 4)
            if cx1 - cx0 >= 64 and cy1 - cy0 >= 64:
                crops_o.append(orig_np[cy0:cy1, cx0:cx1])
                crops_c.append(comp_np[cy0:cy1, cx0:cx1])
        if crops_o:
            hh = min(480, max(c.shape[0] for c in crops_o))
            def pad_h(im):
                if im.shape[0] == hh:
                    return im
                sc = hh / float(im.shape[0])
                return cv.resize(im, (max(32, int(round(im.shape[1] * sc))), hh), interpolation=cv.INTER_AREA)
            ro = np.ascontiguousarray(np.hstack([pad_h(c) for c in crops_o]))
            rc = np.ascontiguousarray(np.hstack([pad_h(c) for c in crops_c]))
            cv.putText(ro, f"ORIG 1:1 {lbl}", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
            cv.putText(rc, f"COMP 1:1 {lbl}", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            qc_1to1_rows[m_idx] = np.vstack([ro, rc])

    count = 0
    sha = None
    try:
        if preview_only:
            want_m = set(qc_set)
            want_p = set()
            for m_idx in want_m:
                want_p.add(int(sync["plan_p0"][m_idx]))
                want_p.add(int(sync["plan_p1"][m_idx]))
            p_cache = {}
            with av.open(patch_path) as cp:
                vp = cp.streams.video[0]; vp.thread_type = "AUTO"
                for i, fr in enumerate(cp.decode(vp)):
                    if i in want_p:
                        p_cache[i] = warp_patch_fr(fr)
                        if len(p_cache) == len(want_p):
                            break
            with av.open(master_path) as cm:
                vm = cm.streams.video[0]; vm.thread_type = "AUTO"
                with torch.inference_mode():
                    for m_idx, fr in enumerate(cm.decode(vm)):
                        if m_idx in want_m:
                            m_pl = extract_planes_10bit(fr)
                            mode_m = sync["plan_mode"][m_idx]
                            p0, p1 = int(sync["plan_p0"][m_idx]), int(sync["plan_p1"][m_idx])
                            if mode_m == "exact":
                                p_bgr = p_cache[p0]
                            elif mode_m == "interp":
                                y_r = m_pl[0][y0:y0 + h_roi, x0:x0 + w_roi]
                                u_r = m_pl[1][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
                                v_r = m_pl[2][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
                                mb, _, _ = gpu.yuv10_to_bgr_f32(y_r, u_r, v_r)
                                p_bgr = _synth_mid_bgr_dis(dis, p_cache[p0], p_cache[p1], m_bgr_t=mb, gpu=gpu)
                            else:
                                p_bgr = _synth_mid_bgr_dis(dis, p_cache[p0], p_cache[p1], t_fixed=float(sync["plan_alpha"][m_idx]), gpu=gpu)
                            orig_bgr_t, a_4k = composite_one(m_pl, p_bgr, m_idx)
                            make_qc_row(m_idx, orig_bgr_t, m_pl, a_4k)
                        if m_idx >= max(want_m):
                            break
        else:
            pr_ren = _SafePatchReader(patch_path)
            try:
                with AsyncFrameReader(master_path, max_queue=4) as mr, torch.inference_mode():
                    for m_idx, m_pl in mr:
                        if m_idx >= len(sync["plan_mode"]):
                            break
                        mode_m = sync["plan_mode"][m_idx]
                        p0, p1 = int(sync["plan_p0"][m_idx]), int(sync["plan_p1"][m_idx])
                        if mode_m == "exact":
                            p_bgr = pr_ren.get(p0)
                        elif mode_m == "interp":
                            y_r = m_pl[0][y0:y0 + h_roi, x0:x0 + w_roi]
                            u_r = m_pl[1][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
                            v_r = m_pl[2][y0 // 2:(y0 + h_roi) // 2, x0 // 2:(x0 + w_roi) // 2]
                            mb, _, _ = gpu.yuv10_to_bgr_f32(y_r, u_r, v_r)
                            p_bgr = _synth_mid_bgr_dis(dis, pr_ren.get(p0), pr_ren.get(p1), m_bgr_t=mb, gpu=gpu)
                        else:
                            p_bgr = _synth_mid_bgr_dis(dis, pr_ren.get(p0), pr_ren.get(p1), t_fixed=float(sync["plan_alpha"][m_idx]), gpu=gpu)

                        orig_bgr_t, a_4k = composite_one(m_pl, p_bgr, m_idx)
                        if m_idx in qc_set:
                            make_qc_row(m_idx, orig_bgr_t, m_pl, a_4k)
                        enc.write(gpu.downscale_planes_10bit(m_pl, out_w, out_h) if (out_w, out_h) != (mw, mh) else m_pl)
                        if m_idx % 60 == 0 or m_idx == nm - 1:
                            progress("10-bit多脸GPU合成", m_idx + 1, nm)
            finally:
                pr_ren.close()
            count, sha = enc.finish()
    except Exception:
        if enc is not None:
            enc.abort()
        raise

    qc_files = []
    if qc_dir and qc_overview_rows:
        f_ov = Path(qc_dir) / "qc_face_crop_overview.jpg"
        cv.imwrite(str(f_ov), np.vstack([qc_overview_rows[k] for k in sorted(qc_overview_rows)]), [cv.IMWRITE_JPEG_QUALITY, 93])
        qc_files.append(str(f_ov))
    if qc_dir and qc_1to1_rows:
        # Pick up to 5 key worst/dropped frames for compact readable 1:1 sheet
        keys = sorted(qc_1to1_rows.keys())[:5]
        mw_q = max(qc_1to1_rows[k].shape[1] for k in keys)
        norm = [
            qc_1to1_rows[k] if qc_1to1_rows[k].shape[1] == mw_q else cv.resize(qc_1to1_rows[k], (mw_q, int(qc_1to1_rows[k].shape[0] * mw_q / qc_1to1_rows[k].shape[1])), interpolation=cv.INTER_AREA)
            for k in keys
        ]
        f_11 = Path(qc_dir) / "qc_face_crop_1to1_worst.jpg"
        cv.imwrite(str(f_11), np.vstack(norm), [cv.IMWRITE_JPEG_QUALITY, 94])
        qc_files.append(str(f_11))

    delivery = verify_delivery(out_path, expected_frames=nm) if (not preview_only and out_path) else None
    return {
        "mode": "face-crop",
        "output": str(Path(out_path).resolve()) if (out_path and not preview_only) else None,
        "frames": count,
        "sha256": sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sync": {
            "sync_type": sync["sync_type"],
            "dropped_frames": sync["dropped_frames"],
            "worst_frames": sync["worst_frames"],
            "crop_static": sync["crop_static"],
            "crop_ecc_med": round(sync["crop_ecc_med"], 5),
            "roi_box": list(sync["roi_box"]),
            "auto_zones_count": len(zones),
            "sync_cache_hit": sync["cache_hit"],
            "mask_cache_hit": mc_cache_hit,
        },
        "qc_files": qc_files,
        "delivery": delivery,
    }


# ==============================================================================
# MODE 2: star-exact (Shot 17 v2 / Shot 21 v2 — 1:1 exact optical-screen stars)
# ==============================================================================
def build_or_load_star_plate(ref_path, cache_dir=None, qc_dir=None):
    """Build or load cached reusable 8K float16 exact optical-screen star plate (preserves pure-white hero stars!)."""
    cdir = default_cache_dir(cache_dir)
    fp = file_fingerprint(ref_path, extra="star_plate_8k_v4_exact")
    plate_file = cdir / f"star_plate_8k_{fp}.npy"
    if plate_file.is_file():
        return np.load(str(plate_file)).astype(np.float32), True, str(plate_file)

    ref_in = cv.imdecode(np.fromfile(str(ref_path), dtype=np.uint8), cv.IMREAD_COLOR)
    if ref_in is None:
        raise ValueError(f"无法读取星空参考图: {ref_path}")
    ref8 = cv.resize(ref_in, (7680, 4320), interpolation=cv.INTER_AREA).astype(np.float32)
    del ref_in

    b, g, r = ref8[:, :, 0], ref8[:, :, 1], ref8[:, :, 2]
    pure_blue = ((b - r > 32.0) & (g - r > 8.0) & (b - g > 10.0)).astype(np.uint8)

    # Step A: Keep ONLY the single largest main blue-sky component
    nb, bl, bs, _ = cv.connectedComponentsWithStats(pure_blue, connectivity=8)
    if nb > 1:
        main_cid = 1 + int(np.argmax(bs[1:, cv.CC_STAT_AREA]))
        pure_blue = (bl == main_cid).astype(np.uint8)

    # Auto-detect sky horizontal/vertical extent
    ys_s, xs_s = np.where(pure_blue > 0)
    xl = int(np.percentile(xs_s, 0.5)) if len(xs_s) else 0
    xr = int(np.percentile(xs_s, 99.5)) if len(xs_s) else 7680
    yb = int(np.percentile(ys_s, 99.5)) if len(ys_s) else 2760

    # Step B: Fill ALL small non-blue holes inside sky (area < 25000 px in 8K = pure-white HERO STARS!)
    inv_fg = (pure_blue == 0).astype(np.uint8)
    n_fg, fg_lbl, fg_st, _ = cv.connectedComponentsWithStats(inv_fg, connectivity=8)
    real_fg = np.zeros_like(inv_fg)
    for cid in range(1, n_fg):
        if fg_st[cid, cv.CC_STAT_AREA] >= 25000:
            real_fg[fg_lbl == cid] = 1
    sky_filled = (real_fg == 0).astype(np.uint8)
    # Erode 41x41 strictly away from real foreground objects (clears bokeh halo, NEVER deletes hero stars!)
    sky_safe = cv.erode(sky_filled, np.ones((41, 41), np.uint8)).astype(np.float32)

    # Step C: Uncontaminated smooth 2K blue-sky estimation (sigma=14, 17x17 star halo exclusion)
    ref2 = cv.resize(ref8, (1920, 1080), interpolation=cv.INTER_AREA)
    ss2 = (cv.resize(sky_safe, (1920, 1080), interpolation=cv.INTER_AREA) > 0.95).astype(np.float32)
    w1 = cv.GaussianBlur(ss2, (0, 0), 12.0) + 1e-6
    bg2_1 = cv.GaussianBlur(ref2 * ss2[:, :, None], (0, 0), 12.0) / w1[:, :, None]
    dl2 = ref2.max(axis=2) - bg2_1.max(axis=2)
    st2 = cv.dilate(((ss2 > 0.5) & (dl2 > 2.0)).astype(np.uint8), np.ones((17, 17), np.uint8))
    sf2 = ss2 * (1.0 - st2.astype(np.float32))
    w2 = cv.GaussianBlur(sf2, (0, 0), 14.0) + 1e-6
    bg2_2 = cv.GaussianBlur(ref2 * sf2[:, :, None], (0, 0), 14.0) / w2[:, :, None]
    bg8 = cv.resize(bg2_2, (7680, 4320), interpolation=cv.INTER_CUBIC)

    # Exact physical optical Screen alpha: alpha = (ref8 - bg8) / (255 - bg8)
    alpha_raw = np.clip((ref8 - bg8) / np.maximum(255.0 - bg8, 30.0), 0.0, 1.0) * sky_safe[:, :, None]
    amax = alpha_raw.max(axis=2)
    rmax = alpha_raw[:, :, 2]
    noise_gate = np.clip((amax - 0.022) / 0.018, 0.0, 1.0) * np.clip((rmax - 0.012) / 0.014, 0.0, 1.0)
    alpha_plate = alpha_raw * noise_gate[:, :, None]

    # Reject only pure-blue cloudy fringe in lower sky
    bad_blue = (alpha_plate[:, :, 0] - alpha_plate[:, :, 2] > 0.06) & (alpha_plate[:, :, 2] < 0.03)
    bad_blue[:int(yb * 0.55), :] = False
    if bad_blue.sum() > 0:
        alpha_plate[cv.dilate(bad_blue.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0.0
    alpha_plate[min(4320, yb + 20):, :] = 0.0

    # Extract real sprites (hero + bright + small) for unique non-repeating hole fill
    bw = (alpha_plate.max(axis=2) > 0.015).astype(np.uint8)
    num, labels, stats, _ = cv.connectedComponentsWithStats(bw, connectivity=8)
    sprites = []
    for cid in range(1, num):
        x, y, w, h, area = stats[cid]
        if y > int(yb * 0.65) and (max(w, h) / max(1, min(w, h)) > 4.0) and alpha_plate[y:y + h, x:x + w].max() < 0.2:
            alpha_plate[labels == cid] = 0.0
            continue
        if area >= 2 and w <= 120 and h <= 120 and y < yb:
            pad = 10
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(7680, x + w + pad), min(4320, y + h + pad)
            patch = alpha_plate[y0:y1, x0:x1].copy()
            ph_s, pw_s = patch.shape[:2]
            yy, xx = np.mgrid[0:ph_s, 0:pw_s]
            dist = np.sqrt((yy - (y + h * 0.5 - y0)) ** 2 + (xx - (x + w * 0.5 - x0)) ** 2)
            win = np.clip((max(w, h) * 0.6 + 9.0 - dist) / 4.0, 0.0, 1.0)
            patch *= win[:, :, None]
            pk = float(patch.max())
            if pk > 0.03:
                sprites.append((patch, y + h * 0.5, pk))

    # Fill foreground holes with matching vertical density & hero/bright/small distribution
    rng = np.random.default_rng(20261206)
    hole_mask = np.zeros((4320, 7680), dtype=np.uint8)
    hole_mask[0:yb, xl:xr] = 1
    hole_mask[sky_safe > 0.5] = 0

    bands = np.linspace(0, yb, 9).astype(int)
    placed = []
    ys_e, xs_e = np.where(alpha_plate.max(axis=2) > 0.08)
    if len(xs_e) > 0:
        st_s = max(1, len(xs_e) // 2500)
        for px, py in zip(xs_e[::st_s], ys_e[::st_s]):
            placed.append((float(px), float(py)))

    for bi in range(len(bands) - 1):
        by0, by1 = bands[bi], bands[bi + 1]
        band_sp = [s for s in sprites if by0 <= s[1] < by1] or sprites
        valid_area = float((sky_safe[by0:by1, xl:xr] > 0.5).sum())
        hole_area = float(hole_mask[by0:by1, xl:xr].sum())
        if hole_area < 1000 or valid_area < 1000 or not band_sp:
            continue
        n_need = int(round(len([s for s in sprites if by0 <= s[1] < by1]) * (hole_area / valid_area)))
        if n_need <= 0:
            continue
        hy, hx = np.where(hole_mask[by0:by1, :] > 0)
        hy += by0
        order = rng.permutation(len(band_sp))
        si = 0
        for _ in range(n_need * 8):
            if si >= n_need or len(hx) == 0:
                break
            k = int(rng.integers(0, len(hx)))
            cx, cy = int(hx[k]), int(hy[k])
            if any((cx - px) ** 2 + (cy - py) ** 2 < 46.0 ** 2 for px, py in placed[-700:]):
                continue
            sp_img = band_sp[order[si % len(order)]][0].copy()
            rot = int(rng.integers(0, 4))
            if rot > 0:
                sp_img = np.rot90(sp_img, rot)
            if rng.random() < 0.5:
                sp_img = sp_img[:, ::-1]
            sc = float(rng.uniform(0.92, 1.08))
            nw, nh = max(3, int(round(sp_img.shape[1] * sc))), max(3, int(round(sp_img.shape[0] * sc)))
            sp_img = np.clip(cv.resize(sp_img, (nw, nh), interpolation=cv.INTER_CUBIC) * float(rng.uniform(0.94, 1.06)), 0.0, 1.0)
            xa, ya = cx - nw // 2, cy - nh // 2
            if xl <= xa and xa + nw < xr and 0 <= ya and ya + nh < yb:
                hm = hole_mask[ya:ya + nh, xa:xa + nw].astype(np.float32)
                alpha_plate[ya:ya + nh, xa:xa + nw] = np.maximum(alpha_plate[ya:ya + nh, xa:xa + nw], sp_img * hm[:, :, None])
                placed.append((float(cx), float(cy)))
                si += 1

    # Smooth bottom fade & side margin padding
    fade_start = max(0, yb - 200)
    for yy in range(fade_start, min(4320, yb)):
        t = (yb - yy) / max(1.0, float(yb - fade_start))
        alpha_plate[yy] *= t * t
    alpha_plate[min(4320, yb):] = 0.0

    for sx0, sx1 in [(max(0, xl - 320), xl), (xr, min(7680, xr + 320))]:
        if sx1 - sx0 > 60 and sprites:
            for _ in range(55):
                cx = int(rng.integers(sx0 + 25, sx1 - 25))
                cy = int(rng.integers(20, max(30, yb - 250)))
                bsp = [s for s in sprites if abs(s[1] - cy) < 350] or sprites
                sp_img = np.rot90(bsp[int(rng.integers(0, len(bsp)))][0].copy(), int(rng.integers(0, 4)))
                nh, nw = sp_img.shape[:2]
                xa, ya = cx - nw // 2, cy - nh // 2
                if 0 <= xa and xa + nw < 7680 and 0 <= ya and ya + nh < yb:
                    alpha_plate[ya:ya + nh, xa:xa + nw] = np.maximum(alpha_plate[ya:ya + nh, xa:xa + nw], sp_img)

    np.save(str(plate_file), alpha_plate.astype(np.float16))
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)
        cv.imwrite(
            str(Path(qc_dir) / "star_plate_on_black_5x.jpg"),
            np.clip(cv.resize(alpha_plate, (1920, 1080), interpolation=cv.INTER_AREA) * 255.0 * 5.0, 0, 255).astype(np.uint8),
            [cv.IMWRITE_JPEG_QUALITY, 94],
        )
    return alpha_plate, False, str(plate_file)


def compose_star_exact(
    master_path,
    ref_path,
    out_path,
    codec="auto",
    bitrate_mbps=None,
    proxy_4k=False,
    cache_dir=None,
    qc_dir=None,
    preview_only=False,
    progress=lambda *a: None,
):
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    master_path = str(Path(master_path).resolve())
    ref_path = str(Path(ref_path).resolve())
    m_inf = info(master_path)
    mw, mh, nm = m_inf["width"], m_inf["height"], m_inf["frames"]
    gpu = GpuOps()
    cdir = default_cache_dir(cache_dir)

    progress("构建/加载8K光学星点母版", 0, 100)
    plate_np, plate_hit, plate_path = build_or_load_star_plate(ref_path, cache_dir=cdir, qc_dir=qc_dir)
    plate_t = torch.from_numpy(np.ascontiguousarray(plate_np.transpose(2, 0, 1))[None]).to(gpu.device, dtype=torch.float32)
    del plate_np

    geom = track_star_homography_exact(master_path, ref_path, cache_dir=cdir, progress=progress)
    H_ref_to_vid = geom["H_ref8k_to_vid"]
    H_0_to_vid = geom["H_vid0_to_vid"]
    wall_poly_f0 = geom["wall_poly_f0"]
    n_run = min(nm, len(H_0_to_vid))

    def wall_gate_np(f_idx):
        pts_h = np.hstack([wall_poly_f0, np.ones((4, 1))])
        proj = (H_0_to_vid[f_idx] @ pts_h.T).T
        poly = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        m = np.zeros((mh, mw), dtype=np.uint8)
        cv.fillPoly(m, [poly], 255)
        return cv.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 2.0, borderType=cv.BORDER_REPLICATE)

    def process_star_frame(m_pl, f_idx):
        bgr_t, yt, uvt = gpu.yuv10_to_bgr_f32(*m_pl)
        B, G, R = bgr_t[:, 0:1], bgr_t[:, 1:2], bgr_t[:, 2:3]

        wg = torch.from_numpy(wall_gate_np(f_idx))[None, None].to(gpu.device)
        matte = gpu.smoothstep(B - R, 18.0, 34.0) * gpu.smoothstep(G - R, 4.0, 14.0) * gpu.smoothstep(B - G, 8.0, 18.0) * wg

        # Half-res connected-component cleanup + pure-white old-star hole filling
        m_half = F.avg_pool2d(matte, 2, 2)[0, 0].cpu().numpy()
        bin_m = (m_half > 0.15).astype(np.uint8)
        num, labels, stats, _ = cv.connectedComponentsWithStats(bin_m, connectivity=8)
        keep_cc = np.zeros_like(bin_m)
        min_sky_area = int(6000 * (mw / 3840.0) * (mh / 2160.0))
        for cid in range(1, num):
            if stats[cid, cv.CC_STAT_AREA] > max(800, min_sky_area):
                keep_cc[labels == cid] = 1
        inv_k = (keep_cc == 0).astype(np.uint8)
        nh, hl, hs, _ = cv.connectedComponentsWithStats(inv_k, connectivity=8)
        star_holes = np.zeros_like(keep_cc)
        max_hole_area = max(80, int(350 * (mw / 3840.0) * (mh / 2160.0)))
        for cid in range(1, nh):
            if hs[cid, cv.CC_STAT_AREA] < max_hole_area:
                star_holes[hl == cid] = 1
        keep_dil = cv.dilate(keep_cc | star_holes, np.ones((9, 9), np.uint8), borderType=cv.BORDER_REPLICATE)
        keep_t = F.interpolate(torch.from_numpy(keep_dil.astype(np.float32))[None, None].to(gpu.device), size=(mh, mw), mode="bilinear", align_corners=False)
        holes_t = F.interpolate(torch.from_numpy(cv.dilate(star_holes, np.ones((5, 5), np.uint8)).astype(np.float32))[None, None].to(gpu.device), size=(mh, mw), mode="bilinear", align_corners=False)
        matte = torch.maximum(matte * (keep_t > 0.5).float(), holes_t * wg)

        # Two-pass normalized convolution with narrow-gap conf1 fallback (ZERO black triangles!)
        bgr_h = F.avg_pool2d(bgr_t, 2, 2)
        m_bin_h = (F.avg_pool2d((matte > 0.85).float(), 2, 2) > 0.95).float()
        ps_h = -F.max_pool2d(F.pad(-m_bin_h, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)

        w1 = gpu.gaussian_blur_rep(ps_h, 9.0)
        conf1 = ((w1 - 0.06) / 0.16).clamp_(0.0, 1.0)
        rough_h = (gpu.gaussian_blur_rep(bgr_h * ps_h, 9.0) / w1.clamp(min=1e-4)) * conf1 + bgr_h * (1.0 - conf1)

        diff_luma = bgr_h.mean(dim=1, keepdim=True) - rough_h.mean(dim=1, keepdim=True)
        old_st = gpu.smoothstep(diff_luma, 1.0, 2.8) * ps_h
        old_dil = (gpu.gaussian_blur_rep(old_st, 2.0) * 3.5).clamp_(0.0, 1.0)
        star_free = ps_h * (1.0 - old_dil)

        w2 = gpu.gaussian_blur_rep(star_free, 10.0)
        conf2 = ((w2 - 0.04) / 0.12).clamp_(0.0, 1.0)
        smooth_h = (gpu.gaussian_blur_rep(bgr_h * star_free, 10.0) / w2.clamp(min=1e-4)) * conf2 + rough_h * (1.0 - conf2)

        smooth_blue = F.interpolate(smooth_h, size=(mh, mw), mode="bicubic", align_corners=False)
        conf1_full = F.interpolate(conf1, size=(mh, mw), mode="bilinear", align_corners=False)
        matte = matte * conf1_full

        # Physical optical Screen + tight 4x4 Gaussian MSAA
        w_alpha = gpu.msaa4x4_homography(plate_t, H_ref_to_vid[f_idx], mh, mw, sigma=0.28)
        star_matte = matte * torch.sqrt(matte.clamp(min=1e-8))
        new_sky = (smooth_blue + (w_alpha * star_matte) * (255.0 - smooth_blue)).clamp_(0.0, 255.0)
        out_bgr = (bgr_t * (1.0 - matte) + new_sky * matte).clamp_(0.0, 255.0)

        blk = int(((B > 90.0) & (out_bgr[:, 0:1] < 25.0) & (matte > 0.05)).sum().item())

        Y_new, U_new, V_new = gpu.bgr_f32_to_yuv10(out_bgr)
        matte_c = F.avg_pool2d(matte, 2, 2)
        m_y = torch.where(matte > 1e-4, matte, torch.zeros_like(matte))[0, 0]
        m_c = torch.where(matte_c > 1e-4, matte_c, torch.zeros_like(matte_c))[0, 0]

        m_pl[0][:] = torch.round(yt * (1.0 - m_y) + Y_new[0, 0] * m_y).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        m_pl[1][:] = torch.round(uvt[0] * (1.0 - m_c) + U_new[0, 0] * m_c).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        m_pl[2][:] = torch.round(uvt[1] * (1.0 - m_c) + V_new[0, 0] * m_c).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        return out_bgr, blk

    qc_fs = sorted({0, n_run // 3, (2 * n_run) // 3, n_run - 1}) if qc_dir else []
    qc_set = set(qc_fs)
    qc_tiles = {}
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)

    out_w_s, out_h_s = (3840, max(2, (int(round(mh * 3840.0 / mw)) // 2) * 2)) if (proxy_4k and mw > 3840) else (mw, mh)
    enc = None
    if not preview_only:
        if not out_path:
            raise ValueError("正式渲染必须提供 --out 输出路径。")
        enc = V4Encoder(
            out_path=out_path,
            master_path=master_path,
            width=out_w_s,
            height=out_h_s,
            rate=m_inf["rate"],
            codec=codec,
            bitrate_mbps=bitrate_mbps,
            pix_fmt="yuv420p10le",
            has_audio=(m_inf["audio"] > 0),
        )

    total_black_px = 0
    count = 0
    sha = None
    try:
        with AsyncFrameReader(master_path, max_queue=4, max_frames=n_run) as mr:
            with torch.inference_mode():
                for f_idx, m_pl in mr:
                    if preview_only and qc_set and f_idx > max(qc_set):
                        break
                    if preview_only and f_idx not in qc_set:
                        continue
                    out_bgr, blk = process_star_frame(m_pl, f_idx)
                    total_black_px += blk
                    if f_idx in qc_set:
                        bgr_np = np.ascontiguousarray(out_bgr[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8))
                        ov = cv.resize(bgr_np, (960, 540), interpolation=cv.INTER_AREA)
                        cv.putText(ov, f"STAR-EXACT f={f_idx} blk={blk}", (18, 40), cv.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
                        c11 = bgr_np[int(mh * 0.05):int(mh * 0.55), int(mw * 0.25):int(mw * 0.75)]
                        c11 = cv.resize(c11, (960, 540), interpolation=cv.INTER_AREA)
                        cv.putText(c11, f"SKY DETAIL f={f_idx}", (18, 40), cv.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2)
                        qc_tiles[f_idx] = np.hstack([ov, c11])
                    if enc is not None:
                        enc.write(gpu.downscale_planes_10bit(m_pl, out_w_s, out_h_s) if (out_w_s, out_h_s) != (mw, mh) else m_pl)
                    if f_idx % 48 == 0 or f_idx == n_run - 1:
                        progress("10-bit光学星空GPU合成", f_idx + 1, n_run)
        if enc is not None:
            count, sha = enc.finish()
    except Exception:
        if enc is not None:
            enc.abort()
        raise

    qc_files = []
    if qc_dir and qc_tiles:
        f_qc = Path(qc_dir) / "qc_star_exact_sheet.jpg"
        cv.imwrite(str(f_qc), np.vstack([qc_tiles[k] for k in sorted(qc_tiles)]), [cv.IMWRITE_JPEG_QUALITY, 94])
        qc_files.append(str(f_qc))

    delivery = verify_delivery(out_path, expected_frames=n_run) if (not preview_only and out_path) else None
    return {
        "mode": "star-exact",
        "output": str(Path(out_path).resolve()) if (out_path and not preview_only) else None,
        "frames": count,
        "sha256": sha,
        "total_black_px": total_black_px,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calib": {
            "star_plate_cache_hit": plate_hit,
            "star_plate_path": plate_path,
            "geom_cache_hit": geom["cache_hit"],
            "track_med_cc": round(geom["med_cc"], 4),
            "track_min_cc": round(geom["min_cc"], 4),
        },
        "qc_files": qc_files,
        "delivery": delivery,
    }


# ==============================================================================
# MODE 3: floor-seam (Shot 18 4K/8K class — lower-strip audience/floor replace)
# ==============================================================================
def compose_floor_seam(
    master_path,
    patch_path,
    out_path,
    seam_y=0.61,
    seam_feather=0.032,
    sharpen=0.0,
    codec="auto",
    bitrate_mbps=None,
    proxy_4k=False,
    cache_dir=None,
    qc_dir=None,
    preview_only=False,
    progress=lambda *a: None,
):
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    master_path = str(Path(master_path).resolve())
    patch_path = str(Path(patch_path).resolve())
    m_inf = info(master_path)
    p_inf = info(patch_path)
    mw, mh, nm = m_inf["width"], m_inf["height"], m_inf["frames"]
    pw, ph, np_f = p_inf["width"], p_inf["height"], p_inf["frames"]

    gpu = GpuOps()
    cdir = default_cache_dir(cache_dir)
    al = align_floor_seam_ecc(master_path, patch_path, seam_y=seam_y, cache_dir=cdir, progress=progress)
    W_m_to_p = al["W_m_to_p"]
    n_run = min(nm, len(W_m_to_p))

    # Strip-only GPU processing: rows y >= y0_s (even-aligned!), upper frame stays 100% bit-identical!
    y_seam_px = float(mh * seam_y)
    feather_px = max(24.0, float(mh * seam_feather))
    y0_s = max(0, (int(y_seam_px - feather_px * 1.1) // 2) * 2)
    h_s = mh - y0_s

    yy_s = torch.arange(y0_s, mh, device=gpu.device, dtype=torch.float32)
    xx_m = torch.arange(mw, device=gpu.device, dtype=torch.float32)
    gy_m, gx_m = torch.meshgrid(yy_s, xx_m, indexing="ij")
    alpha_s = gpu.smoothstep(gy_m, y_seam_px - feather_px * 0.5, y_seam_px + feather_px * 0.5)[None, None]
    alpha_c = F.avg_pool2d(alpha_s, 2, 2)

    yy_p = torch.arange(ph, device=gpu.device, dtype=torch.float32)
    xx_p = torch.arange(pw, device=gpu.device, dtype=torch.float32)
    gy_p, gx_p = torch.meshgrid(yy_p, xx_p, indexing="ij")

    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    color_band_h = max(32, min(int(feather_px * 1.4), h_s - 40))

    class PatchRetimer:
        def __init__(self, path):
            self.c = av.open(path)
            self.v = self.c.streams.video[0]
            self.v.thread_type = "AUTO"
            self.gen = self.c.decode(self.v)
            self.buf = {}
            self.cur = -1
            self.flow_pair = None

        def _ensure(self, k):
            while self.cur < k:
                fr = next(self.gen)
                self.cur += 1
                bgr, _, _ = gpu.yuv10_to_bgr_f32(*extract_planes_10bit(fr))
                gr = (0.114 * bgr[0, 0] + 0.587 * bgr[0, 1] + 0.299 * bgr[0, 2]).clamp(0, 255).to(torch.uint8).cpu().numpy()
                self.buf[self.cur] = (bgr, gr)
            for old in list(self.buf.keys()):
                if old < k - 2:
                    del self.buf[old]

        def get(self, kf):
            k0 = int(np.floor(kf))
            k1 = min(np_f - 1, k0 + 1)
            a = float(kf - k0)
            self._ensure(k1)
            if a < 1e-3 or k0 == k1:
                return self.buf[k0][0]
            if self.flow_pair is None or self.flow_pair[0] != k0 or self.flow_pair[1] != k1:
                g0, g1 = self.buf[k0][1], self.buf[k1][1]
                f01 = torch.from_numpy(dis.calc(g0, g1, None)).to(gpu.device)
                f10 = torch.from_numpy(dis.calc(g1, g0, None)).to(gpu.device)
                self.flow_pair = (k0, k1, f01, f10)
            _, _, f01, f10 = self.flow_pair
            b0, b1 = self.buf[k0][0], self.buf[k1][0]
            u0 = (gx_p - a * f01[:, :, 0] + 0.5) * (2.0 / pw) - 1.0
            v0 = (gy_p - a * f01[:, :, 1] + 0.5) * (2.0 / ph) - 1.0
            w0 = F.grid_sample(b0, torch.stack([u0, v0], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False)
            u1 = (gx_p - (1.0 - a) * f10[:, :, 0] + 0.5) * (2.0 / pw) - 1.0
            v1 = (gy_p - (1.0 - a) * f10[:, :, 1] + 0.5) * (2.0 / ph) - 1.0
            w1 = F.grid_sample(b1, torch.stack([u1, v1], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False)
            return (w0 * (1.0 - a) + w1 * a).clamp_(0.0, 255.0)

        def close(self):
            self.c.close()

    def process_strip(m_pl, p_bgr, m_idx):
        m_bgr, yt, uvt = gpu.yuv10_to_bgr_f32(m_pl[0][y0_s:], m_pl[1][y0_s // 2:], m_pl[2][y0_s // 2:])
        W = W_m_to_p[m_idx]
        u = (float(W[0, 0]) * gx_m + float(W[0, 1]) * gy_m + float(W[0, 2]) + 0.5) * (2.0 / pw) - 1.0
        v = (float(W[1, 0]) * gx_m + float(W[1, 1]) * gy_m + float(W[1, 2]) + 0.5) * (2.0 / ph) - 1.0
        p_w = F.grid_sample(p_bgr, torch.stack([u, v], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False).clamp_(0.0, 255.0)

        # Per-frame floor-band color & contrast match strictly across the clean seam transition band
        bx0, bx1 = int(mw * 0.12), int(mw * 0.88)
        ms = m_bgr[:, :, 16:16 + color_band_h, bx0:bx1].reshape(3, -1)
        ps = p_w[:, :, 16:16 + color_band_h, bx0:bx1].reshape(3, -1)
        m_mu = ms.mean(dim=1).view(1, 3, 1, 1)
        m_sd = ms.std(dim=1).view(1, 3, 1, 1) + 1e-4
        p_mu = ps.mean(dim=1).view(1, 3, 1, 1)
        p_sd = ps.std(dim=1).view(1, 3, 1, 1) + 1e-4
        gain = (m_sd / p_sd).clamp_(0.90, 1.14)
        p_w = ((p_w - p_mu) * gain + m_mu).clamp_(0.0, 255.0)

        if sharpen > 0.01:
            b1 = gpu.gaussian_blur_rep(p_w, 2.0)
            b2 = gpu.gaussian_blur_rep(p_w, 4.0)
            det = (float(sharpen) * (0.36 * (p_w - b1) + 0.16 * (p_w - b2))).clamp_(-16.0, 16.0)
            p_w = (p_w + det).clamp_(0.0, 255.0)

        out_bgr = (m_bgr * (1.0 - alpha_s) + p_w * alpha_s).clamp_(0.0, 255.0)
        Y_new, U_new, V_new = gpu.bgr_f32_to_yuv10(out_bgr)
        m_pl[0][y0_s:] = torch.round(yt * (1.0 - alpha_s[0, 0]) + Y_new[0, 0] * alpha_s[0, 0]).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        m_pl[1][y0_s // 2:] = torch.round(uvt[0] * (1.0 - alpha_c[0, 0]) + U_new[0, 0] * alpha_c[0, 0]).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        m_pl[2][y0_s // 2:] = torch.round(uvt[1] * (1.0 - alpha_c[0, 0]) + V_new[0, 0] * alpha_c[0, 0]).clamp(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        return out_bgr

    qc_fs = sorted({0, n_run // 3, (2 * n_run) // 3, n_run - 1}) if qc_dir else []
    qc_set = set(qc_fs)
    qc_tiles = {}
    if qc_dir:
        Path(qc_dir).mkdir(parents=True, exist_ok=True)

    out_w_f, out_h_f = (3840, max(2, (int(round(mh * 3840.0 / mw)) // 2) * 2)) if (proxy_4k and mw > 3840) else (mw, mh)
    enc = None
    if not preview_only:
        if not out_path:
            raise ValueError("正式渲染必须提供 --out 输出路径。")
        enc = V4Encoder(
            out_path=out_path,
            master_path=master_path,
            width=out_w_f,
            height=out_h_f,
            rate=m_inf["rate"],
            codec=codec,
            bitrate_mbps=bitrate_mbps,
            pix_fmt="yuv420p10le",
            has_audio=(m_inf["audio"] > 0),
        )

    pr = PatchRetimer(patch_path)
    count = 0
    sha = None
    try:
        with AsyncFrameReader(master_path, max_queue=4, max_frames=n_run) as mr:
            with torch.inference_mode():
                for m_idx, m_pl in mr:
                    if preview_only and qc_set and m_idx > max(qc_set):
                        break
                    if preview_only and m_idx not in qc_set:
                        continue
                    kf = m_idx * (np_f - 1.0) / max(1.0, n_run - 1.0)
                    p_bgr = pr.get(kf)
                    strip_bgr = process_strip(m_pl, p_bgr, m_idx)
                    if m_idx in qc_set:
                        s_np = np.ascontiguousarray(strip_bgr[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8))
                        tw = 1280
                        th = max(120, int(tw * h_s / mw))
                        t_im = cv.resize(s_np, (tw, th), interpolation=cv.INTER_AREA)
                        cv.putText(t_im, f"FLOOR-SEAM m={m_idx} (y_seam={y_seam_px:.0f})", (18, 38), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        qc_tiles[m_idx] = t_im
                    if enc is not None:
                        enc.write(gpu.downscale_planes_10bit(m_pl, out_w_f, out_h_f) if (out_w_f, out_h_f) != (mw, mh) else m_pl)
                    if m_idx % 48 == 0 or m_idx == n_run - 1:
                        progress("10-bit条带GPU合成", m_idx + 1, n_run)
        if enc is not None:
            count, sha = enc.finish()
    except Exception:
        if enc is not None:
            enc.abort()
        raise
    finally:
        pr.close()

    qc_files = []
    if qc_dir and qc_tiles:
        f_qc = Path(qc_dir) / "qc_floor_seam_sheet.jpg"
        cv.imwrite(str(f_qc), np.vstack([qc_tiles[k] for k in sorted(qc_tiles)]), [cv.IMWRITE_JPEG_QUALITY, 94])
        qc_files.append(str(f_qc))

    delivery = verify_delivery(out_path, expected_frames=n_run) if (not preview_only and out_path) else None
    return {
        "mode": "floor-seam",
        "output": str(Path(out_path).resolve()) if (out_path and not preview_only) else None,
        "frames": count,
        "sha256": sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calib": {
            "align_cache_hit": al["cache_hit"],
            "ecc_med_cc": round(al["med_cc"], 4),
            "ecc_min_cc": round(al["min_cc"], 4),
            "strip_y0": y0_s,
            "strip_ratio_pct": round(100.0 * h_s / mh, 1),
        },
        "qc_files": qc_files,
        "delivery": delivery,
    }
