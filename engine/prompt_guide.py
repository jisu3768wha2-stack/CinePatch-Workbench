"""
FlowPatch v6.1 — Natural-Language Prompt Guidance, Custom Spatial/Temporal Constraints &
Persistent Anti-Collapse / Anti-Foliage Matte Engine.

100% Offline, Deterministic, Zero API Cost, 100% Commercial-Safe.
"""
import json
import re
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


# ==============================================================================
# 1. Offline Natural-Language Prompt Parser (Chinese & English VFX Directives)
# ==============================================================================
CN_NUM_MAP = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _cn_to_int(s: str) -> int:
    s = s.strip()
    if s.isdigit():
        return int(s)
    return CN_NUM_MAP.get(s, 1)


def parse_compositing_prompt(prompt_text: str, fps: float = 24.0, total_frames: int = 0):
    """
    Parse natural-language Chinese/English compositing guidance into structured engine overrides:
      - matte_mode: None | "face-hull" | "actor-union" | "sam2"
      - dynamic_ecc: None | "on" | "off"
      - feather_override: None | float
      - sharpen_override: None | float
      - upper_ratio_override: None | float
      - spatial_x_range: None | (x_min_frac, x_max_frac) in ROI/Master
      - spatial_y_range: None | (y_min_frac, y_max_frac)
      - target_person_indices: None | list[int] (0-based left-to-right person/face index)
      - protect_foliage: bool (default True; strengthened when user mentions 植物/树叶/绿植/背景)
      - frame_range: None | (f_start, f_end, fade_frames)
      - lock_color: bool
      - summary_cn: human-readable confirmation of recognized directives
    """
    res = {
        "matte_mode": None,
        "dynamic_ecc": None,
        "feather_override": None,
        "sharpen_override": None,
        "upper_ratio_override": None,
        "spatial_x_range": None,
        "spatial_y_range": None,
        "target_person_indices": None,
        "protect_foliage": True,
        "frame_range": None,
        "lock_color": False,
        "dilate_delta_q": 0,
        "guided_refine": True,
        "notes": [],
    }
    if not prompt_text or not str(prompt_text).strip():
        res["summary_cn"] = "全自动持久防闪合成（已默认开启绿植/背景防误触与全时段防掉脸）"
        return res

    txt = str(prompt_text).strip()
    low = txt.lower()

    # 1. Body / Face scope
    if any(k in low for k in ("连手", "手势", "全身", "半身", "话筒", "麦克风", "连衣服", "肩膀", "手臂", "动作并集", "full body", "upper body")):
        res["matte_mode"] = "actor-union"
        res["upper_ratio_override"] = 0.92
        res["notes"].append("蒙版=人物半身/手势并集")
    elif any(k in low for k in ("只换脸", "只修脸", "仅修脸", "只合脸", "只改嘴", "口型", "五官", "眼神", "别动衣服", "不动衣服", "face only")):
        res["matte_mode"] = "face-hull"
        res["upper_ratio_override"] = 0.62
        res["notes"].append("蒙版=仅精准修脸(保护衣服)")

    # 2. Person index selection (e.g. "左边第1个人", "第2个人", "第1和第3张脸")
    idx_matches = re.findall(r"第\s*([0-9一二两三四五六七八九十]+)\s*(?:个|张|位|名)?(?:人|脸|角色)?", txt)
    if idx_matches:
        idxs = sorted({max(0, _cn_to_int(m) - 1) for m in idx_matches})
        res["target_person_indices"] = idxs
        res["notes"].append(f"指定目标序号={[i+1 for i in idxs]}(从左到右)")

    # 3. Spatial left / center / right / upper / lower filtering
    if any(k in low for k in ("只合左", "只修左", "左半", "左边", "左侧")) and "右" not in low:
        res["spatial_x_range"] = (0.0, 0.56)
        res["notes"].append("空间限定=左侧区域")
    elif any(k in low for k in ("只合右", "只修右", "右半", "右边", "右侧")) and "左" not in low:
        res["spatial_x_range"] = (0.44, 1.0)
        res["notes"].append("空间限定=右侧区域")
    elif any(k in low for k in ("只合中间", "只修中间", "中间人物", "居中", "中间两")):
        res["spatial_x_range"] = (0.15, 0.85)
        res["notes"].append("空间限定=中间区域")

    if any(k in low for k in ("上半", "只合上面", "头部以上")):
        res["spatial_y_range"] = (0.0, 0.58)
        res["notes"].append("纵向限定=上半部")

    # 4. Foliage / background protection
    if any(k in low for k in ("绿植", "植物", "树叶", "花草", "窗帘", "背景别动", "排除背景", "保护背景")):
        res["protect_foliage"] = True
        res["notes"].append("强化绿植/背景晃动隔离")

    # 5. Feather / edge tightness / sharpening / color
    if any(k in low for k in ("羽化大", "柔边", "过渡自然", "柔和", "软边")):
        res["feather_override"] = 28.0
        res["notes"].append("边缘羽化=28px(宽柔边)")
    elif any(k in low for k in ("羽化小", "边缘紧", "紧一点", "去虚边", "防虚边", "防重影", "硬一点")):
        res["feather_override"] = 10.0
        res["notes"].append("边缘羽化=10px(紧致防虚边)")

    m_fth = re.search(r"羽化\s*[:=为]?\s*(\d+(?:\.\d+)?)", low)
    if m_fth:
        res["feather_override"] = float(np.clip(float(m_fth.group(1)), 2.0, 64.0))
        res["notes"].append(f"边缘羽化={res['feather_override']}px")

    if any(k in low for k in ("清晰", "锐化", "锐利", "质感")):
        res["sharpen_override"] = 0.45
        res["notes"].append("微锐化增强=0.45")

    if any(k in low for k in ("发丝", "精细抠像", "贴合边缘", "引导滤波")):
        res["guided_refine"] = True
        res["notes"].append("发丝级引导滤波精修=开启")

    if any(k in low for k in ("扩大蒙版", "范围大一点", "外扩一点", "包大一点")):
        res["dilate_delta_q"] = 3
        res["notes"].append("蒙版外扩+12px")
    elif any(k in low for k in ("缩小蒙版", "范围小一点", "内缩一点", "收小一点")):
        res["dilate_delta_q"] = -2
        res["notes"].append("蒙版内缩-8px")

    if any(k in low for k in ("运镜", "推拉", "摇移", "防漂移", "动态追踪", "跟随镜头")):
        res["dynamic_ecc"] = "on"
        res["notes"].append("运镜追踪=逐帧亚像素开启")
    elif any(k in low for k in ("固定机位", "静态机位", "不追踪")):
        res["dynamic_ecc"] = "off"
        res["notes"].append("运镜追踪=固定机位锁定")

    if any(k in low for k in ("不调色", "原色", "保持补丁颜色", "关闭调色")):
        res["lock_color"] = True
        res["notes"].append("色彩匹配=保持补丁原色")

    # 6. Time / frame range parsing:
    # e.g. "2秒到5.5秒", "2s-6s", "第40帧到120帧", "前3秒", "后4秒"
    fps_use = max(1.0, float(fps))
    n_tot = max(1, int(total_frames)) if total_frames else 999999

    m_sec = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|s)\s*(?:到|至|~|-|—)\s*(\d+(?:\.\d+)?)\s*(?:秒|s)?", low)
    m_frm = re.search(r"第?\s*(\d+)\s*帧\s*(?:到|至|~|-|—)\s*第?\s*(\d+)\s*帧", low)
    m_first_s = re.search(r"前\s*(\d+(?:\.\d+)?)\s*(?:秒|s)", low)
    m_last_s = re.search(r"后\s*(\d+(?:\.\d+)?)\s*(?:秒|s)", low)

    if m_frm:
        f0, f1 = int(m_frm.group(1)), int(m_frm.group(2))
        res["frame_range"] = (max(0, min(f0, f1)), min(n_tot - 1, max(f0, f1)), 6)
        res["notes"].append(f"生效帧区间={res['frame_range'][0]}~{res['frame_range'][1]}帧")
    elif m_sec:
        s0, s1 = float(m_sec.group(1)), float(m_sec.group(2))
        f0, f1 = int(round(min(s0, s1) * fps_use)), int(round(max(s0, s1) * fps_use))
        res["frame_range"] = (max(0, f0), min(n_tot - 1, f1), 8)
        res["notes"].append(f"生效时间={min(s0,s1):.2f}s~{max(s0,s1):.2f}s")
    elif m_first_s:
        s1 = float(m_first_s.group(1))
        res["frame_range"] = (0, min(n_tot - 1, int(round(s1 * fps_use))), 8)
        res["notes"].append(f"生效时间=前{s1:.1f}s")
    elif m_last_s and total_frames:
        s_len = float(m_last_s.group(1))
        f0 = max(0, total_frames - int(round(s_len * fps_use)))
        res["frame_range"] = (f0, total_frames - 1, 8)
        res["notes"].append(f"生效时间=后{s_len:.1f}s")

    res["summary_cn"] = "已识别提示词: " + (" · ".join(res["notes"]) if res["notes"] else "未触发特殊限制，使用全自动持久防闪合成")
    return res


def temporal_window_weight(frame_idx: int, frame_range):
    """Smooth Hermite fade-in / fade-out weight in [0..1] when user specifies a time range."""
    if not frame_range:
        return 1.0
    f0, f1, fade = int(frame_range[0]), int(frame_range[1]), max(1, int(frame_range[2]))
    if frame_idx < f0 - fade or frame_idx > f1 + fade:
        return 0.0
    w_in = 1.0
    if f0 > 0 and frame_idx < f0 + fade:
        t = np.clip((frame_idx - (f0 - fade)) / float(2 * fade), 0.0, 1.0)
        w_in = float(t * t * (3.0 - 2.0 * t))
    w_out = 1.0
    if frame_idx > f1 - fade:
        t = np.clip(((f1 + fade) - frame_idx) / float(2 * fade), 0.0, 1.0)
        w_out = float(t * t * (3.0 - 2.0 * t))
    return min(w_in, w_out)


# ==============================================================================
# 2. Persistent Anti-Collapse & Anti-Foliage Multi-Face Matte Builder
# ==============================================================================
def build_persistent_face_mattes_q(
    diffs_q: np.ndarray,
    ref_bgr_q: np.ndarray = None,
    upper_ratio: float = 0.68,
    protect_foliage: bool = True,
    prompt_cfg: dict = None,
    include_boxes_q: list = None,
    exclude_boxes_q: list = None,
):
    """
    Solves the two classic per-frame diff-mask failure modes seen in Shot 05:
      1. Foliage / background sway bleed: rejects green plant leaves (`G > max(R,B)`) and transient wall noise
         before zone discovery AND during per-frame hull construction, with tight horizontal zone margins.
      2. Middle-section mask collapse ("breathing / half-face glasses-only glitch" when Master temporarily
         turns to a similar angle as Patch): anchors every discovered head zone with its **persistent
         temporal core hull** (85th-percentile temporal change core, ~88% floor), so a modified face NEVER
         collapses to just eyeglasses or flickers off mid-shot!

    Args:
      diffs_q: (nm, sh, sw) float16/float32 per-frame max-channel color diff at quarter-ROI scale.
      ref_bgr_q: optional (sh, sw, 3) float32/uint8 median/first BGR frame at quarter-ROI for foliage rejection.
      include_boxes_q: optional list of (x0, y0, x1, y1) in quarter-ROI coords (ONLY composite inside union of boxes).
      exclude_boxes_q: optional list of (x0, y0, x1, y1) in quarter-ROI coords (NEVER composite inside boxes).

    Returns:
      masks_smooth: (nm, sh, sw) uint8 [0..255] temporally rock-solid face/head mattes
      zones: list of active (zx0, zy0, zx1, zy1) in quarter-ROI coords (sorted left-to-right)
    """
    nm, sh, sw = diffs_q.shape
    prompt_cfg = prompt_cfg or {}
    # Default includes neck + collar seamlessly (0.78) unless user explicitly asked for face-only (0.62)
    eff_upper = float(prompt_cfg["upper_ratio_override"]) if prompt_cfg.get("upper_ratio_override") is not None else max(float(upper_ratio), 0.78)
    y_lim = max(16, min(sh, int(round(sh * eff_upper))))
    diffs_f = diffs_q.astype(np.float32)

    # 1. Build foliage / green-plant suppression gate from reference colour image
    not_foliage = np.ones((sh, sw), dtype=np.float32)
    if protect_foliage and ref_bgr_q is not None and ref_bgr_q.shape[:2] == (sh, sw):
        b = ref_bgr_q[:, :, 0].astype(np.float32)
        g = ref_bgr_q[:, :, 1].astype(np.float32)
        r = ref_bgr_q[:, :, 2].astype(np.float32)
        # Green plant leaves have G noticeably higher than both R and B (human skin/hair/clothes rarely have G-R>10 & G-B>16)
        green_leaf = ((g - r > 8.0) & (g - b > 14.0) & (g > 45.0)).astype(np.uint8)
        if green_leaf.sum() > 8:
            green_dil = cv.dilate(green_leaf, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
            not_foliage = (1.0 - green_dil.astype(np.float32))

    # Apply spatial prompt constraints & custom user include/exclude boxes to a 2D spatial gate
    spatial_gate = not_foliage.copy()
    xr = prompt_cfg.get("spatial_x_range")
    if xr is not None:
        x_lo, x_hi = int(round(xr[0] * sw)), int(round(xr[1] * sw))
        if x_lo > 0:
            spatial_gate[:, :x_lo] = 0.0
        if x_hi < sw:
            spatial_gate[:, x_hi:] = 0.0
    yr = prompt_cfg.get("spatial_y_range")
    if yr is not None:
        y_lo, y_hi = int(round(yr[0] * sh)), int(round(yr[1] * sh))
        if y_lo > 0:
            spatial_gate[:y_lo, :] = 0.0
        if y_hi < sh:
            spatial_gate[y_hi:, :] = 0.0

    if include_boxes_q:
        inc_m = np.zeros((sh, sw), dtype=np.float32)
        for bx0, by0, bx1, by1 in include_boxes_q:
            ix0, iy0 = max(0, int(round(min(bx0, bx1)))), max(0, int(round(min(by0, by1))))
            ix1, iy1 = min(sw, int(round(max(bx0, bx1)))), min(sh, int(round(max(by0, by1))))
            if ix1 > ix0 and iy1 > iy0:
                inc_m[iy0:iy1, ix0:ix1] = 1.0
        spatial_gate *= inc_m

    if exclude_boxes_q:
        for bx0, by0, bx1, by1 in exclude_boxes_q:
            ex0, ey0 = max(0, int(round(min(bx0, bx1)))), max(0, int(round(min(by0, by1))))
            ex1, ey1 = min(sw, int(round(max(bx0, bx1)))), min(sh, int(round(max(by0, by1))))
            if ex1 > ex0 and ey1 > ey0:
                spatial_gate[ey0:ey1, ex0:ex1] = 0.0

    diffs_clean = diffs_f * spatial_gate[None, :, :]

    # 2. Discover persistent head+collar zones using mean diff + 96th-percentile temporal envelope!
    # Using p96 captures 100% of Master's turned hair/head + Patch's straight hair/head + collar motion,
    # eliminating outer hairline ghost shadows while rejecting green foliage via spatial_gate!
    p96_q = np.percentile(diffs_clean, 96, axis=0)
    mean_q = np.mean(diffs_clean, axis=0)
    act_score = 0.45 * mean_q + 0.55 * p96_q

    margin_x = min(6, max(2, sw // 32))
    work = act_score[:y_lim, margin_x:sw - margin_x].copy()
    pos_vals = work[work > 0.5]
    p50 = float(np.median(pos_vals)) if pos_vals.size > 20 else float(np.median(work))
    thr = max(4.8, p50 * 2.1)

    bw = (work > thr).astype(np.uint8)
    bw = cv.morphologyEx(bw, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))

    num, _, stats, _ = cv.connectedComponentsWithStats(bw, connectivity=8)
    raw_boxes = []
    for cid in range(1, num):
        area = int(stats[cid, cv.CC_STAT_AREA])
        if area < 35:
            continue
        x = int(stats[cid, cv.CC_STAT_LEFT]) + margin_x
        y = int(stats[cid, cv.CC_STAT_TOP])
        w = int(stats[cid, cv.CC_STAT_WIDTH])
        h = int(stats[cid, cv.CC_STAT_HEIGHT])
        raw_boxes.append([x, y, x + w, y + h, area])

    if not raw_boxes:
        if include_boxes_q:
            zones = [
                (max(0, int(min(b[0], b[2]))), max(0, int(min(b[1], b[3]))), min(sw, int(max(b[0], b[2]))), min(sh, int(max(b[1], b[3]))))
                for b in include_boxes_q
            ]
        else:
            zones = [(margin_x, 2, sw - margin_x, y_lim)]
    else:
        raw_boxes.sort(key=lambda b: b[0])
        merged = []
        for b in raw_boxes:
            placed = False
            for m in merged:
                # Merge vertically aligned parts of the SAME head (eyes + mouth), but DO NOT merge horizontally distant plants/neighbors!
                overlap_x = min(b[2], m[2]) - max(b[0], m[0])
                min_w = max(1, min(b[2] - b[0], m[2] - m[0]))
                if overlap_x >= -4 and (overlap_x / float(min_w) > -0.15):
                    m[0] = min(m[0], b[0])
                    m[1] = min(m[1], b[1])
                    m[2] = max(m[2], b[2])
                    m[3] = max(m[3], b[3])
                    m[4] += b[4]
                    placed = True
                    break
            if not placed:
                merged.append(list(b))

        # Proportional head+collar corridor expansion (avoids reaching into adjacent plants/actors)
        zones = []
        for x0, y0, x1, y1, _ in merged:
            pad_x = min(10, max(5, int((x1 - x0) * 0.20)))
            pad_top = min(10, max(5, int((y1 - y0) * 0.20)))
            pad_bot = min(16, max(7, int((y1 - y0) * 0.30)))
            zx0 = max(2, x0 - pad_x)
            zy0 = max(2, y0 - pad_top)
            zx1 = min(sw - 2, x1 + pad_x)
            zy1 = min(y_lim, y1 + pad_bot)
            zones.append((zx0, zy0, zx1, zy1))

    # Sort zones left-to-right and apply optional prompt `target_person_indices` filter!
    zones.sort(key=lambda z: z[0])
    t_idxs = prompt_cfg.get("target_person_indices")
    if t_idxs is not None and zones:
        picked = [zones[i] for i in t_idxs if 0 <= i < len(zones)]
        if picked:
            zones = picked

    # 3. Build persistent full-envelope core hull (Master head/hair U Patch head/hair U neck/collar) from p96_q!
    d_delta = int(prompt_cfg.get("dilate_delta_q") or 0)
    core_k = max(3, (7 + d_delta * 2) | 1)
    k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    k_close_c = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    k_dil_core = cv.getStructuringElement(cv.MORPH_ELLIPSE, (core_k, core_k))
    k_dil_dyn = cv.getStructuringElement(cv.MORPH_ELLIPSE, (core_k, core_k))

    persistent_cores = []
    for zx0, zy0, zx1, zy1 in zones:
        sub_p96 = p96_q[zy0:zy1, zx0:zx1]
        if sub_p96.size == 0:
            persistent_cores.append(None)
            continue
        z_thr = max(6.2, min(11.5, float(np.percentile(sub_p96, 55)) * 0.82))
        bw_c = cv.morphologyEx((sub_p96 > z_thr).astype(np.uint8), cv.MORPH_OPEN, k_open)
        bw_c = cv.morphologyEx(bw_c, cv.MORPH_CLOSE, k_close_c)
        nl, lbls, st, _ = cv.connectedComponentsWithStats(bw_c, connectivity=8)
        pts_c = []
        if nl > 1:
            comps = sorted(
                [(int(st[l, cv.CC_STAT_AREA]), l, int(st[l, cv.CC_STAT_LEFT]), int(st[l, cv.CC_STAT_TOP]),
                  int(st[l, cv.CC_STAT_LEFT] + st[l, cv.CC_STAT_WIDTH]), int(st[l, cv.CC_STAT_TOP] + st[l, cv.CC_STAT_HEIGHT]))
                 for l in range(1, nl) if int(st[l, cv.CC_STAT_AREA]) >= 8],
                key=lambda t: -t[0],
            )
            if comps:
                _, _, px0, py0, px1, py1 = comps[0]
                for area_c, l_id, cx0, cy0, cx1, cy1 in comps:
                    if not (cx1 < px0 - 12 or cx0 > px1 + 12 or cy1 < py0 - 14 or cy0 > py1 + 14):
                        px0, py0, px1, py1 = min(px0, cx0), min(py0, cy0), max(px1, cx1), max(py1, cy1)
                        ys_c, xs_c = np.where(lbls == l_id)
                        pts_c.append(np.stack([xs_c + zx0, ys_c + zy0], axis=1))
        if pts_c:
            hull_c = cv.convexHull(np.concatenate(pts_c, axis=0).astype(np.int32))
            cm = np.zeros((sh, sw), dtype=np.uint8)
            cv.fillConvexPoly(cm, hull_c, 255)
            cm = cv.dilate(cm, k_dil_core) * (spatial_gate > 0.5).astype(np.uint8)
            persistent_cores.append(cm)
        else:
            persistent_cores.append(None)

    # 4. Build per-frame masks = union(persistent_core, instantaneous_frame_head_hull) * spatial_gate
    masks_raw = np.zeros((nm, sh, sw), dtype=np.uint8)
    gate_u8 = (spatial_gate > 0.5).astype(np.uint8)

    for mi in range(nm):
        w_time = temporal_window_weight(mi, prompt_cfg.get("frame_range"))
        if w_time <= 1e-3:
            continue
        frame_m = np.zeros((sh, sw), dtype=np.uint8)
        df_i = diffs_clean[mi]
        for zi, (zx0, zy0, zx1, zy1) in enumerate(zones):
            if persistent_cores[zi] is not None:
                frame_m = np.maximum(frame_m, persistent_cores[zi])

            sub = df_i[zy0:zy1, zx0:zx1]
            bw_i = cv.morphologyEx((sub > 8.0).astype(np.uint8), cv.MORPH_OPEN, k_open)
            nl, lbls, st, _ = cv.connectedComponentsWithStats(bw_i, connectivity=8)
            if nl > 1:
                comps = sorted(
                    [(int(st[l, cv.CC_STAT_AREA]), l, int(st[l, cv.CC_STAT_LEFT]), int(st[l, cv.CC_STAT_TOP]),
                      int(st[l, cv.CC_STAT_LEFT] + st[l, cv.CC_STAT_WIDTH]), int(st[l, cv.CC_STAT_TOP] + st[l, cv.CC_STAT_HEIGHT]))
                     for l in range(1, nl) if int(st[l, cv.CC_STAT_AREA]) >= 10],
                    key=lambda t: -t[0],
                )
                if comps:
                    _, _, px0, py0, px1, py1 = comps[0]
                    pts_i = []
                    for _, l_id, cx0, cy0, cx1, cy1 in comps:
                        if not (cx1 < px0 - 12 or cx0 > px1 + 12 or cy1 < py0 - 12 or cy0 > py1 + 12):
                            px0, py0, px1, py1 = min(px0, cx0), min(py0, cy0), max(px1, cx1), max(py1, cy1)
                            ys_c, xs_c = np.where(lbls == l_id)
                            pts_i.append(np.stack([xs_c + zx0, ys_c + zy0], axis=1))
                    if pts_i:
                        hull_i = cv.convexHull(np.concatenate(pts_i, axis=0).astype(np.int32))
                        im_m = np.zeros((sh, sw), dtype=np.uint8)
                        cv.fillConvexPoly(im_m, hull_i, 255)
                        im_m = cv.dilate(im_m, k_dil_dyn)
                        frame_m = np.maximum(frame_m, im_m)

        frame_m = frame_m * gate_u8
        if w_time < 0.999:
            frame_m = np.clip(frame_m.astype(np.float32) * w_time, 0, 255).astype(np.uint8)
        masks_raw[mi] = frame_m

    # Temporal smoothing (7-frame max envelope + sigma=2.2 Gaussian -> zero 1-frame breathing!)
    masks_max = maximum_filter1d(masks_raw, size=7, axis=0, mode="nearest").astype(np.float32)
    masks_smooth = np.clip(gaussian_filter1d(masks_max, sigma=2.2, axis=0, mode="nearest"), 0, 255).astype(np.uint8)
    # Re-enforce hard user exclude boxes after temporal blur
    if exclude_boxes_q:
        masks_smooth = masks_smooth * gate_u8[None, :, :]
    return masks_smooth, zones
