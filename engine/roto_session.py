"""
FlowPatch v7.0 — Interactive Layered Roto & Mask Editor, Optical-Flow Brush Propagator,
Offline SAM 2.1 Video Memory Tracker (Apache 2.0), and Resident <25ms WYSIWYG Live Compositor.

100% Commercial-Safe Open Source Stack (Apache 2.0 / MIT / BSD-3).
"""
from collections import OrderedDict
import copy
import json
import os
import time
from pathlib import Path

import av
import cv2 as cv
import numpy as np

from engine import ROOT, info
from gpu_ops import GpuOps

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


# ==============================================================================
# 1. Layered Non-Destructive Editable Mask Stack (Auto + SAM2 + Polygons + Brush + Boxes)
# ==============================================================================
class LayeredMaskStack:
    """
    4-Layer non-destructive roto stack operating at crisp half-ROI resolution (mh, mw):
      final = Clamp((max(auto_base, sam2_layer, poly_add) + brush_add - brush_erase - poly_erase) * box_gate)
    Supports 25-step Undo/Redo, movable/resizable Include & Exclude boxes, keyframed polygons,
    and 4 brush temporal scopes: 'current', 'window', 'all', 'flow' (DIS optical flow tracking).
    """

    HANDLE_NAMES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")

    def __init__(self, num_frames: int, roi_box: tuple, mh: int = None, mw: int = None):
        self.nm = max(1, int(num_frames))
        self.roi_box = tuple(int(v) for v in roi_box)  # (x0, y0, w_roi, h_roi) in Master coords
        x0, y0, w_roi, h_roi = self.roi_box
        self.mh = int(mh) if mh else max(64, h_roi // 2)
        self.mw = int(mw) if mw else max(64, w_roi // 2)

        self.auto_base = np.zeros((self.nm, self.mh, self.mw), dtype=np.uint8)
        self.suppress_auto_base = False
        self.sam2_layer = None  # optional (nm, mh, mw) uint8
        self.brush_add = np.zeros((self.nm, self.mh, self.mw), dtype=np.uint8)
        self.brush_erase = np.zeros((self.nm, self.mh, self.mw), dtype=np.uint8)
        self.polygons = []  # [{"id": int, "mode": "add"|"erase", "keyframes": {int_f: [[nx, ny], ...]}}]
        self.boxes = []     # [{"id": int, "mode": "include"|"exclude", "rect": [x0, y0, x1, y1] (Master coords)}]
        self.sam2_prompts = {}  # {int_frame: [[x_master, y_master, lbl_1_or_0], ...]}
        self._next_id = 1

        self._undo_stack = []
        self._redo_stack = []

    def set_auto_base_from_q(self, masks_q: np.ndarray):
        """Upsample quarter-res auto masks (nm_q, sh, sw) into half-ROI auto_base."""
        n_src = min(self.nm, len(masks_q))
        for i in range(n_src):
            self.auto_base[i] = cv.resize(masks_q[i], (self.mw, self.mh), interpolation=cv.INTER_LINEAR)
        if n_src < self.nm and n_src > 0:
            self.auto_base[n_src:] = self.auto_base[n_src - 1]

    def has_user_edits(self) -> bool:
        return bool(
            self.suppress_auto_base
            or self.sam2_layer is not None
            or self.polygons
            or self.boxes
            or np.any(self.brush_add > 0)
            or np.any(self.brush_erase > 0)
        )

    # ---- Undo / Redo ----
    def _snapshot(self):
        return {
            "sup_auto": bool(self.suppress_auto_base),
            "sam2": None if self.sam2_layer is None else self.sam2_layer.copy(),
            "b_add": self.brush_add.copy(),
            "b_rem": self.brush_erase.copy(),
            "polys": copy.deepcopy(self.polygons),
            "boxes": copy.deepcopy(self.boxes),
            "s2_pts": copy.deepcopy(self.sam2_prompts),
        }

    def _restore(self, snap):
        self.suppress_auto_base = bool(snap.get("sup_auto", False))
        self.sam2_layer = None if snap["sam2"] is None else snap["sam2"].copy()
        np.copyto(self.brush_add, snap["b_add"])
        np.copyto(self.brush_erase, snap["b_rem"])
        self.polygons = copy.deepcopy(snap["polys"])
        self.boxes = copy.deepcopy(snap["boxes"])
        self.sam2_prompts = copy.deepcopy(snap["s2_pts"])

    def push_undo(self):
        self._undo_stack.append(self._snapshot())
        if len(self._undo_stack) > 25:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._snapshot())
        self._restore(self._undo_stack.pop())
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._snapshot())
        self._restore(self._redo_stack.pop())
        return True

    def clear_manual_edits(self):
        self.push_undo()
        self.suppress_auto_base = False
        self.sam2_layer = None
        self.brush_add.fill(0)
        self.brush_erase.fill(0)
        self.polygons.clear()
        self.boxes.clear()
        self.sam2_prompts.clear()

    # ---- Coordinate Helpers (Master <-> Mask Grid) ----
    def master_to_grid(self, xm: float, ym: float):
        x0, y0, rw, rh = self.roi_box
        gx = (float(xm) - x0) * (self.mw / max(1.0, float(rw)))
        gy = (float(ym) - y0) * (self.mh / max(1.0, float(rh)))
        return gx, gy

    def grid_to_master(self, gx: float, gy: float):
        x0, y0, rw, rh = self.roi_box
        xm = x0 + float(gx) * (float(rw) / max(1.0, float(self.mw)))
        ym = y0 + float(gy) * (float(rh) / max(1.0, float(self.mh)))
        return xm, ym

    # ---- Interactive Boxes (Select, Move, 8-Handle Resize, Single Delete) ----
    def add_box(self, mode: str, x0: float, y0: float, x1: float, y1: float, record_undo: bool = True) -> dict:
        if record_undo:
            self.push_undo()
        bx = {
            "id": self._next_id,
            "mode": "include" if mode == "include" else "exclude",
            "rect": [round(min(x0, x1), 1), round(min(y0, y1), 1), round(max(x0, x1), 1), round(max(y0, y1), 1)],
        }
        self._next_id += 1
        self.boxes.append(bx)
        return bx

    def delete_box(self, box_id: int) -> bool:
        for i, b in enumerate(self.boxes):
            if b["id"] == box_id:
                self.push_undo()
                self.boxes.pop(i)
                return True
        return False

    @staticmethod
    def box_handles(rect):
        x0, y0, x1, y1 = rect
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        return {
            "nw": (x0, y0), "n": (mx, y0), "ne": (x1, y0),
            "e": (x1, my), "se": (x1, y1), "s": (mx, y1),
            "sw": (x0, y1), "w": (x0, my),
        }

    def hit_test_box(self, xm: float, ym: float, tol_master: float = 14.0):
        """Returns (box_dict, 'handle:<name>' | 'move') or (None, None)."""
        for b in reversed(self.boxes):
            for hname, (hx, hy) in self.box_handles(b["rect"]).items():
                if abs(xm - hx) <= tol_master and abs(ym - hy) <= tol_master:
                    return b, f"handle:{hname}"
            x0, y0, x1, y1 = b["rect"]
            if x0 <= xm <= x1 and y0 <= ym <= y1:
                return b, "move"
        return None, None

    @staticmethod
    def apply_box_handle_drag(orig_rect, handle_name: str, dx: float, dy: float, min_size: float = 16.0):
        x0, y0, x1, y1 = orig_rect
        if handle_name == "move":
            return [round(x0 + dx, 1), round(y0 + dy, 1), round(x1 + dx, 1), round(y1 + dy, 1)]
        h = handle_name.replace("handle:", "")
        if "w" in h:
            x0 = min(x1 - min_size, x0 + dx)
        if "e" in h:
            x1 = max(x0 + min_size, x1 + dx)
        if "n" in h:
            y0 = min(y1 - min_size, y0 + dy)
        if "s" in h:
            y1 = max(y0 + min_size, y1 + dy)
        return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]

    def include_boxes_list(self):
        return [list(b["rect"]) for b in self.boxes if b["mode"] == "include"]

    def exclude_boxes_list(self):
        return [list(b["rect"]) for b in self.boxes if b["mode"] == "exclude"]

    # ---- Editable Polygons (Keyframe Interpolation + Auto-Contour Extraction) ----
    def add_polygon(self, frame_idx: int, pts_master: list, mode: str = "add", record_undo: bool = True) -> dict:
        if len(pts_master) < 3:
            raise ValueError("多边形至少需要 3 个顶点。")
        if record_undo:
            self.push_undo()
        norm_pts = []
        for xm, ym in pts_master:
            gx, gy = self.master_to_grid(xm, ym)
            norm_pts.append([round(gx / self.mw, 5), round(gy / self.mh, 5)])
        poly = {"id": self._next_id, "mode": mode, "keyframes": {int(frame_idx): norm_pts}}
        self._next_id += 1
        self.polygons.append(poly)
        return poly

    def convert_current_mask_to_polygons(self, frame_idx: int, max_vertices: int = 18) -> int:
        """Convert current active mask contours on frame_idx into editable draggable polygons!"""
        cur = self.compose_alpha_u8(frame_idx)
        cnts, _ = cv.findContours((cur > 127).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        valid = [c for c in cnts if cv.contourArea(c) >= 45]
        if not valid:
            return 0
        self.push_undo()
        self.suppress_auto_base = True
        created = 0
        for c in valid:
            peri = cv.arcLength(c, True)
            eps = max(1.5, 0.012 * peri)
            approx = cv.approxPolyDP(c, eps, True)
            while len(approx) > max_vertices and eps < 0.08 * peri:
                eps *= 1.25
                approx = cv.approxPolyDP(c, eps, True)
            if len(approx) >= 3:
                pts_m = [self.grid_to_master(float(pt[0][0]), float(pt[0][1])) for pt in approx]
                self.add_polygon(frame_idx, pts_m, mode="add", record_undo=False)
                created += 1
        return created

    def get_polygon_pts_grid(self, poly: dict, frame_idx: int) -> np.ndarray:
        kfs = sorted(int(k) for k in poly["keyframes"].keys())
        if not kfs:
            return np.zeros((0, 2), dtype=np.float32)
        fi = int(frame_idx)
        if fi <= kfs[0]:
            pts = np.array(poly["keyframes"][kfs[0]], dtype=np.float32)
        elif fi >= kfs[-1]:
            pts = np.array(poly["keyframes"][kfs[-1]], dtype=np.float32)
        else:
            pos = int(np.searchsorted(kfs, fi))
            if kfs[pos] == fi:
                pts = np.array(poly["keyframes"][fi], dtype=np.float32)
            else:
                k0, k1 = kfs[pos - 1], kfs[pos]
                p0 = np.array(poly["keyframes"][k0], dtype=np.float32)
                p1 = np.array(poly["keyframes"][k1], dtype=np.float32)
                if p0.shape == p1.shape:
                    t = (fi - k0) / float(max(1, k1 - k0))
                    t_s = t * t * (3.0 - 2.0 * t)
                    pts = (1.0 - t_s) * p0 + t_s * p1
                else:
                    pts = p0
        out = np.empty_like(pts)
        out[:, 0] = pts[:, 0] * self.mw
        out[:, 1] = pts[:, 1] * self.mh
        return out

    def get_polygon_pts_master(self, poly: dict, frame_idx: int) -> list:
        g_pts = self.get_polygon_pts_grid(poly, frame_idx)
        return [self.grid_to_master(gx, gy) for gx, gy in g_pts]

    def move_polygon_vertex(self, poly_id: int, vertex_idx: int, frame_idx: int, new_xm: float, new_ym: float):
        for p in self.polygons:
            if p["id"] == poly_id:
                fi = int(frame_idx)
                if fi not in p["keyframes"]:
                    cur_g = self.get_polygon_pts_grid(p, fi)
                    p["keyframes"][fi] = [[round(float(gx) / self.mw, 5), round(float(gy) / self.mh, 5)] for gx, gy in cur_g]
                gx, gy = self.master_to_grid(new_xm, new_ym)
                if 0 <= vertex_idx < len(p["keyframes"][fi]):
                    p["keyframes"][fi][vertex_idx] = [
                        round(float(np.clip(gx / self.mw, 0.0, 1.0)), 5),
                        round(float(np.clip(gy / self.mh, 0.0, 1.0)), 5),
                    ]
                return

    def delete_polygon(self, poly_id: int) -> bool:
        for i, p in enumerate(self.polygons):
            if p["id"] == poly_id:
                self.push_undo()
                self.polygons.pop(i)
                return True
        return False

    def add_sam2_point(self, frame_idx: int, xm: float, ym: float, lbl: int = 1, record_undo: bool = True) -> list:
        """Record a positive (1) or negative (0) SAM2 prompt point on frame_idx in Master coordinates."""
        if record_undo:
            self.push_undo()
        fi = int(np.clip(int(frame_idx), 0, self.nm - 1))
        pt = [round(float(xm), 1), round(float(ym), 1), 1 if int(lbl) else 0]
        self.sam2_prompts.setdefault(fi, []).append(pt)
        return pt

    # ---- Brush & Eraser with Instant / Window / All / Optical-Flow Propagation ----
    def _rasterize_stroke_grid(self, pts_master: list, radius_master: float, hardness: float = 0.72) -> np.ndarray:
        _, _, rw, _ = self.roi_box
        scale_g = self.mw / max(1.0, float(rw))
        rad_g = max(1.5, float(radius_master) * scale_g)
        dab = np.zeros((self.mh, self.mw), dtype=np.float32)

        g_pts = [self.master_to_grid(xm, ym) for xm, ym in pts_master]
        core_r = max(1, int(round(rad_g * float(np.clip(hardness, 0.15, 0.98)))))
        if len(g_pts) == 1:
            p0 = (int(round(g_pts[0][0])), int(round(g_pts[0][1])))
            cv.circle(dab, p0, core_r, 1.0, -1, lineType=cv.LINE_AA)
        else:
            arr = np.array([[int(round(x)), int(round(y))] for x, y in g_pts], dtype=np.int32)
            cv.polylines(dab, [arr], False, 1.0, thickness=max(1, core_r * 2), lineType=cv.LINE_AA)

        soft_sigma = max(0.6, (rad_g - core_r) * 0.55 + 0.6)
        dab = cv.GaussianBlur(dab, (0, 0), sigmaX=soft_sigma, sigmaY=soft_sigma)
        if dab.max() > 1e-4:
            dab = np.clip(dab / min(1.0, max(0.35, float(dab.max()))), 0.0, 1.0)
        return (dab * 255.0).astype(np.uint8)

    def apply_brush_stroke(
        self,
        frame_idx: int,
        pts_master: list,
        radius_master: float = 28.0,
        mode: str = "add",
        hardness: float = 0.72,
        scope: str = "window",
        window_frames: int = 24,
        roi_luma_stack: np.ndarray = None,
        record_undo: bool = True,
    ):
        """Apply add/erase brush stroke at frame_idx and optionally propagate across time!"""
        if not pts_master:
            return
        if record_undo:
            self.push_undo()

        fi = int(np.clip(frame_idx, 0, self.nm - 1))
        stroke_u8 = self._rasterize_stroke_grid(pts_master, radius_master, hardness=hardness)
        target_layer = self.brush_add if mode == "add" else self.brush_erase
        opposite_layer = self.brush_erase if mode == "add" else self.brush_add

        def _stamp(f_i: int, mask_u8: np.ndarray, weight: float = 1.0):
            if weight < 0.999:
                m_w = np.clip(mask_u8.astype(np.float32) * weight, 0, 255).astype(np.uint8)
            else:
                m_w = mask_u8
            target_layer[f_i] = np.maximum(target_layer[f_i], m_w)
            # Subtract from opposite brush layer so user can freely erase previously painted areas & vice versa!
            opposite_layer[f_i] = np.clip(opposite_layer[f_i].astype(np.int16) - m_w.astype(np.int16), 0, 255).astype(np.uint8)
            # If erasing and auto_base/sam2 exists, brush_erase naturally subtracts during compose_alpha_u8!

        if scope == "current" or self.nm == 1:
            _stamp(fi, stroke_u8, 1.0)
        elif scope == "all":
            for k in range(self.nm):
                _stamp(k, stroke_u8, 1.0)
        elif scope == "flow" and roi_luma_stack is not None and len(roi_luma_stack) == self.nm:
            # Bidirectional DIS optical flow propagation along real actor motion!
            dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            gx_base, gy_base = np.meshgrid(np.arange(self.mw, dtype=np.float32), np.arange(self.mh, dtype=np.float32))
            _stamp(fi, stroke_u8, 1.0)

            # Forward fi -> min(nm-1, fi + window_frames*3)
            max_span = max(36, int(window_frames) * 3)
            cur_m = stroke_u8.astype(np.float32)
            for k in range(fi + 1, min(self.nm, fi + max_span + 1)):
                flow = dis.calc(roi_luma_stack[k], roi_luma_stack[k - 1], None)  # dst(k) -> src(k-1)
                cur_m = cv.remap(cur_m, gx_base + flow[:, :, 0], gy_base + flow[:, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
                fade = 1.0 if (k - fi) <= max_span - 8 else max(0.0, (fi + max_span + 1 - k) / 9.0)
                _stamp(k, np.clip(cur_m, 0, 255).astype(np.uint8), fade)

            # Backward fi -> max(0, fi - window_frames*3)
            cur_m = stroke_u8.astype(np.float32)
            for k in range(fi - 1, max(-1, fi - max_span - 1), -1):
                flow = dis.calc(roi_luma_stack[k], roi_luma_stack[k + 1], None)
                cur_m = cv.remap(cur_m, gx_base + flow[:, :, 0], gy_base + flow[:, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
                fade = 1.0 if (fi - k) <= max_span - 8 else max(0.0, (k - (fi - max_span - 1)) / 9.0)
                _stamp(k, np.clip(cur_m, 0, 255).astype(np.uint8), fade)
        else:
            # Smooth temporal window [fi - W .. fi + W] with 6-frame cosine taper
            w_rad = max(1, int(window_frames))
            fade_n = min(8, max(2, w_rad // 3))
            f0 = max(0, fi - w_rad)
            f1 = min(self.nm - 1, fi + w_rad)
            for k in range(f0, f1 + 1):
                dist = abs(k - fi)
                if dist <= w_rad - fade_n:
                    wt = 1.0
                else:
                    t = (w_rad + 1 - dist) / float(fade_n + 1)
                    wt = float(t * t * (3.0 - 2.0 * t))
                _stamp(k, stroke_u8, wt)

    # ---- Fast Final Alpha Evaluation ----
    def _box_gate_grid(self) -> np.ndarray:
        inc_boxes = [b["rect"] for b in self.boxes if b["mode"] == "include"]
        exc_boxes = [b["rect"] for b in self.boxes if b["mode"] == "exclude"]
        if not inc_boxes and not exc_boxes:
            return None
        gate = np.zeros((self.mh, self.mw), dtype=np.uint8) if inc_boxes else np.ones((self.mh, self.mw), dtype=np.uint8)
        for x0, y0, x1, y1 in inc_boxes:
            gx0, gy0 = self.master_to_grid(x0, y0)
            gx1, gy1 = self.master_to_grid(x1, y1)
            gate[max(0, int(round(gy0))):min(self.mh, int(round(gy1))), max(0, int(round(gx0))):min(self.mw, int(round(gx1)))] = 1
        for x0, y0, x1, y1 in exc_boxes:
            gx0, gy0 = self.master_to_grid(x0, y0)
            gx1, gy1 = self.master_to_grid(x1, y1)
            gate[max(0, int(round(gy0))):min(self.mh, int(round(gy1))), max(0, int(round(gx0))):min(self.mw, int(round(gx1)))] = 0
        return gate

    def compose_alpha_u8(self, frame_idx: int, gate_override: np.ndarray = None) -> np.ndarray:
        fi = int(np.clip(frame_idx, 0, self.nm - 1))
        if self.suppress_auto_base:
            base = np.zeros((self.mh, self.mw), dtype=np.int16)
        else:
            base = self.auto_base[fi].astype(np.int16)
        if self.sam2_layer is not None:
            # When SAM2 tracking layer is active, it acts as primary object mask if auto_base was cleared or unioned
            base = np.maximum(base, self.sam2_layer[fi].astype(np.int16))

        if self.polygons:
            p_add = np.zeros((self.mh, self.mw), dtype=np.uint8)
            p_rem = np.zeros((self.mh, self.mw), dtype=np.uint8)
            for poly in self.polygons:
                pts_g = self.get_polygon_pts_grid(poly, fi)
                if len(pts_g) >= 3:
                    ip = np.round(pts_g).astype(np.int32)
                    if poly.get("mode", "add") == "add":
                        cv.fillPoly(p_add, [ip], 255, lineType=cv.LINE_AA)
                    else:
                        cv.fillPoly(p_rem, [ip], 255, lineType=cv.LINE_AA)
            base = np.maximum(base, p_add.astype(np.int16)) - p_rem.astype(np.int16)

        val = np.clip(base + self.brush_add[fi].astype(np.int16) - self.brush_erase[fi].astype(np.int16), 0, 255).astype(np.uint8)
        gate = gate_override if gate_override is not None else self._box_gate_grid()
        if gate is not None:
            val = val * gate
        return val

    def compose_all_u8(self) -> np.ndarray:
        gate = self._box_gate_grid()
        out = np.empty((self.nm, self.mh, self.mw), dtype=np.uint8)
        for i in range(self.nm):
            out[i] = self.compose_alpha_u8(i, gate_override=gate)
        return out

    def save_npz(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "nm": self.nm,
            "roi_box": list(self.roi_box),
            "mh": self.mh,
            "mw": self.mw,
            "suppress_auto_base": bool(self.suppress_auto_base),
            "polygons": self.polygons,
            "boxes": self.boxes,
            "sam2_prompts": {str(k): v for k, v in self.sam2_prompts.items()},
            "next_id": self._next_id,
        }
        save_kw = {
            "meta_json": np.array(json.dumps(meta, ensure_ascii=False)),
            "final_masks_u8": self.compose_all_u8(),
            "auto_base": self.auto_base,
            "brush_add": self.brush_add,
            "brush_erase": self.brush_erase,
        }
        if self.sam2_layer is not None:
            save_kw["sam2_layer"] = self.sam2_layer
        np.savez_compressed(str(path), **save_kw)
        return str(path)

    @classmethod
    def load_npz(cls, path) -> "LayeredMaskStack":
        d = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(d["meta_json"].item()))
        inst = cls(meta["nm"], tuple(meta["roi_box"]), mh=meta["mh"], mw=meta["mw"])
        np.copyto(inst.auto_base, d["auto_base"])
        np.copyto(inst.brush_add, d["brush_add"])
        np.copyto(inst.brush_erase, d["brush_erase"])
        if "sam2_layer" in d:
            inst.sam2_layer = d["sam2_layer"].copy()
        inst.suppress_auto_base = bool(meta.get("suppress_auto_base", False))
        inst.polygons = [{**p, "keyframes": {int(k): v for k, v in p["keyframes"].items()}} for p in meta.get("polygons", [])]
        inst.boxes = meta.get("boxes", [])
        inst.sam2_prompts = {int(k): v for k, v in meta.get("sam2_prompts", {}).items()}
        inst._next_id = int(meta.get("next_id", 100))
        return inst


def load_compiled_roto_masks(roto_npz_path, target_nm: int, target_h: int, target_w: int) -> np.ndarray:
    """Fast loader used by compositor_v4 & compositor_v6 to pull user-edited roto masks into 10-bit render."""
    d = np.load(str(roto_npz_path), allow_pickle=False)
    arr = d["final_masks_u8"]
    out = np.zeros((target_nm, target_h, target_w), dtype=np.uint8)
    n_copy = min(target_nm, len(arr))
    for i in range(n_copy):
        if arr[i].shape == (target_h, target_w):
            out[i] = arr[i]
        else:
            out[i] = cv.resize(arr[i], (target_w, target_h), interpolation=cv.INTER_LINEAR)
    if n_copy < target_nm and n_copy > 0:
        out[n_copy:] = out[n_copy - 1]
    return out


# ==============================================================================
# 2. Offline SAM 2.1 Video Memory-Bank Bidirectional Object Tracker (Apache 2.0)
# ==============================================================================
class Sam2VideoTracker:
    """Wraps HuggingFace `Sam2VideoModel` + `Sam2VideoProcessor` using bundled Apache-2.0 `sam2.1-hiera-tiny`."""
    _inst = None

    @classmethod
    def instance(cls):
        target_dir = __import__("v9_core").model_dir()
        if cls._inst is None or cls._inst.model_dir != target_dir:
            if cls._inst is not None:
                cls._inst.unload()
            cls._inst = cls()
        return cls._inst

    def unload(self):
        """Explicitly free GPU VRAM when switching between SAM 2.1 Tiny and Base+."""
        self._mdl = None
        self._proc = None
        self._device = None
        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __init__(self):
        self.model_dir = __import__("v9_core").model_dir()
        self.ready = (self.model_dir / "model.safetensors").is_file()
        self._proc = None
        self._mdl = None
        self._device = None

    def _ensure_loaded(self):
        if not self.ready:
            raise FileNotFoundError(f"缺少本地 SAM 2.1 Tiny 离线模型: {self.model_dir}")
        if self._mdl is not None:
            return
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        gpu = GpuOps()
        self._device = gpu.device
        self._proc = Sam2VideoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self._mdl = Sam2VideoModel.from_pretrained(str(self.model_dir), local_files_only=True).to(self._device).eval()

    def track_video_roi(
        self,
        master_path: str,
        roi_box: tuple,
        out_mh: int,
        out_mw: int,
        prompts_by_frame: dict = None,
        seed_mask_frame: int = None,
        seed_mask_u8: np.ndarray = None,
        max_frames: int = None,
        progress=lambda *a: None,
    ) -> np.ndarray:
        """
        Bidirectionally propagate point clicks (+ / -) or a hand-painted seed mask across the entire ROI video!
        Args:
          prompts_by_frame: {frame_idx: [[x_master, y_master, label_1_or_0], ...]}
          seed_mask_frame / seed_mask_u8: optional hand-edited mask on keyframe to track forward & backward!
        Returns:
          tracked_masks: (nm, out_mh, out_mw) uint8 [0..255]
        """
        self._ensure_loaded()
        import torch

        x0, y0, rw, rh = [int(v) for v in roi_box]
        # Decode ROI RGB frames at bounded tracking size (<= 512px max side -> blazing fast & crisp)
        sc = min(1.0, 512.0 / max(rw, rh, 1))
        tw, th = max(64, int(round(rw * sc))), max(64, int(round(rh * sc)))

        rgb_frames = []
        with av.open(str(master_path)) as c:
            v = c.streams.video[0]
            v.thread_type = "AUTO"
            for idx, fr in enumerate(c.decode(v)):
                if max_frames is not None and idx >= max_frames:
                    break
                bgr = fr.to_ndarray(format="bgr24")[y0:y0 + rh, x0:x0 + rw]
                if (bgr.shape[1], bgr.shape[0]) != (tw, th):
                    bgr = cv.resize(bgr, (tw, th), interpolation=cv.INTER_AREA)
                rgb_frames.append(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))

        nm = len(rgb_frames)
        if nm == 0:
            raise ValueError("无法解码视频帧用于 SAM2 视频追踪。")

        progress("初始化 SAM2 视频记忆库", 0, nm)
        with torch.inference_mode():
            session = self._proc.init_video_session(
                video=rgb_frames,
                inference_device=self._device,
                dtype=torch.float32,
            )

            anchor_frames = []
            if prompts_by_frame:
                for f_k, pts_list in sorted(prompts_by_frame.items()):
                    fi = int(np.clip(int(f_k), 0, nm - 1))
                    if not pts_list:
                        continue
                    pts_scaled = [[[(float(px) - x0) * (tw / float(rw)), (float(py) - y0) * (th / float(rh))] for px, py, _ in pts_list]]
                    lbls = [[[int(lbl) for _, _, lbl in pts_list]]]
                    self._proc.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=fi,
                        obj_ids=1,
                        input_points=[pts_scaled],
                        input_labels=lbls,
                    )
                    anchor_frames.append(fi)

            if seed_mask_frame is not None and seed_mask_u8 is not None:
                fi = int(np.clip(int(seed_mask_frame), 0, nm - 1))
                m_rs = (cv.resize(seed_mask_u8, (tw, th), interpolation=cv.INTER_LINEAR) > 127).astype(np.float32)
                self._proc.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=fi,
                    obj_ids=1,
                    input_masks=torch.from_numpy(m_rs),
                )
                anchor_frames.append(fi)

            if not anchor_frames:
                raise ValueError("请至少在画面点击一个目标点，或提供初始遮罩帧后再启动 SAM2 视频追踪。")

            start_f = min(anchor_frames)
            tracked = np.zeros((nm, out_mh, out_mw), dtype=np.uint8)

            # 1. Forward propagation: start_f -> nm - 1
            for out in self._mdl.propagate_in_video_iterator(session, start_frame_idx=start_f, reverse=False):
                fi = int(out.frame_idx)
                pm = self._proc.post_process_masks([out.pred_masks], original_sizes=[[out_mh, out_mw]], binarize=False)[0]
                prob = torch.sigmoid(pm[0, 0]).cpu().numpy()
                tracked[fi] = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
                if fi % 15 == 0 or fi == nm - 1:
                    progress("SAM2 正向追踪传播", fi, nm)

            # 2. Backward propagation if user clicked on a middle/late frame: start_f -> 0
            if start_f > 0:
                for out in self._mdl.propagate_in_video_iterator(session, start_frame_idx=start_f, reverse=True):
                    fi = int(out.frame_idx)
                    pm = self._proc.post_process_masks([out.pred_masks], original_sizes=[[out_mh, out_mw]], binarize=False)[0]
                    prob = torch.sigmoid(pm[0, 0]).cpu().numpy()
                    tracked[fi] = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
                    if fi % 15 == 0:
                        progress("SAM2 反向补全传播", nm - fi, nm)

        return __import__("v9_core").refine_masks(tracked,anchor_frames)


# ==============================================================================
# 3. Resident In-Memory Live Preview Compositor (<25ms WYSIWYG Canvas Engine)
# ==============================================================================
class LiveRotoSession:
    """
    Keeps GpuOps, calibration warp, ROI frame LRU cache, and LayeredMaskStack warm in memory
    so painting a brush stroke, dragging a polygon node, or scrubbing the A/B split wipe
    renders the REAL Guided + Multi-Band composite live on the main Studio canvas in <25ms!
    """

    def __init__(self, gpu: GpuOps = None):
        self.gpu = gpu or GpuOps()
        self.master_path = ""
        self.patch_paths = []
        self.sync = None
        self.roi_box = None
        self.stack: LayeredMaskStack = None
        self.person_zones = []
        self.gains_sm = None
        self.biases_sm = None
        self.roi_luma_stack = None  # (nm, mh, mw) uint8 for instant DIS optical-flow brush propagation!
        self._roi_pair_lru = OrderedDict()  # m_idx -> (m_roi_bgr_u8, p_roi_warped_bgr_u8)
        self._m_cap = None
        self._p_cap = None
        self._M_local = None

    def close(self):
        for attr in ("_m_cap", "_p_cap"):
            c = getattr(self, attr, None)
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._roi_pair_lru.clear()

    def load_shot(self, master_path: str, patch_paths: list, prompt: str = "", upper_ratio: float = 0.78, progress=lambda *a: None):
        from compositor_v6 import build_live_matte_session
        from sync_v4 import analyze_crop_and_sync, default_cache_dir, file_fingerprint

        self.close()
        self.master_path = str(Path(master_path).resolve())
        self.patch_paths = [str(Path(p).resolve()) for p in patch_paths]
        cdir = default_cache_dir(None)
        self.sync = analyze_crop_and_sync(self.master_path, self.patch_paths[0], cache_dir=cdir, progress=progress)
        self.roi_box = tuple(int(v) for v in self.sync["roi_box"])
        x0, y0, rw, rh = self.roi_box
        self._M_local = self.sync["M_crop"].copy()
        self._M_local[0, 2] -= x0
        self._M_local[1, 2] -= y0

        tmp_npz = cdir / "active_live_session.npz"
        meta = build_live_matte_session(
            self.master_path, self.patch_paths, str(tmp_npz),
            prompt=prompt, upper_ratio=upper_ratio, cache_dir=cdir, progress=progress,
        )
        self.person_zones = meta.get("person_zones", [])
        nm = int(info(self.master_path)["frames"])

        ld = np.load(str(tmp_npz))
        masks_q = ld["masks_smooth"]
        self.stack = LayeredMaskStack(nm, self.roi_box)
        self.stack.set_auto_base_from_q(masks_q)

        # Load smoothed color gains/biases from rawdiff_v62 cache if available
        raw_fp = file_fingerprint(self.master_path, self.patch_paths[0], extra="rawdiff_v62")
        raw_cache = cdir / f"rawdiff_{raw_fp}.npz"
        if raw_cache.is_file():
            from scipy.ndimage import gaussian_filter1d
            rd = np.load(str(raw_cache))
            if "gains_raw" in rd:
                self.gains_sm = gaussian_filter1d(rd["gains_raw"].astype(np.float32), sigma=10.0, axis=0, mode="nearest")
                self.biases_sm = gaussian_filter1d(rd["biases_raw"].astype(np.float32), sigma=10.0, axis=0, mode="nearest")
        if self.gains_sm is None:
            self.gains_sm = np.ones((nm, 3), dtype=np.float32)
            self.biases_sm = np.zeros((nm, 3), dtype=np.float32)
        return meta

    def ensure_flow_luma_ready(self, progress=lambda *a: None):
        """Decode lightweight half-ROI grayscale stack once (~0.3s) for instant optical-flow brush tracking."""
        if self.roi_luma_stack is not None and len(self.roi_luma_stack) == self.stack.nm:
            return self.roi_luma_stack
        x0, y0, rw, rh = self.roi_box
        mh, mw = self.stack.mh, self.stack.mw
        lumas = []
        with av.open(self.master_path) as c:
            v = c.streams.video[0]
            v.thread_type = "AUTO"
            for idx, fr in enumerate(c.decode(v)):
                if idx >= self.stack.nm:
                    break
                fname = (fr.format.name or "").lower()
                if not (fname.startswith("yuv") or fname.startswith("nv") or fname.startswith("p010")) or fr.planes[0].line_size <= 0:
                    fr = fr.reformat(format="yuv420p")
                bits = int(fr.format.components[0].bits)
                y_plane = np.frombuffer(fr.planes[0], dtype=np.uint8 if bits == 8 else np.uint16)
                stride = fr.planes[0].line_size if bits == 8 else fr.planes[0].line_size // 2
                y_sub = y_plane.reshape(fr.height, stride)[y0:y0 + rh, x0:x0 + rw]
                if y_sub.dtype != np.uint8:
                    y_sub = (y_sub >> max(1, bits - 8)).astype(np.uint8)
                lumas.append(cv.resize(y_sub, (mw, mh), interpolation=cv.INTER_AREA))
        self.roi_luma_stack = np.stack(lumas, axis=0)
        return self.roi_luma_stack

    def _decode_single_bgr(self, path: str, target_idx: int) -> np.ndarray:
        with av.open(path) as c:
            v = c.streams.video[0]
            v.thread_type = "AUTO"
            rate_f = float(v.average_rate or 24.0)
            t = max(0.0, target_idx / rate_f)
            if target_idx > 6:
                c.seek(max(0, int((t - 0.15) / v.time_base) + (v.start_time or 0)), stream=v)
            last = None
            for fr in c.decode(v):
                last = fr.to_ndarray(format="bgr24")
                ft = float((fr.pts - (v.start_time or 0)) * v.time_base) if fr.pts is not None else t
                if ft + (0.45 / rate_f) >= t:
                    break
            if last is None:
                c.seek(0, stream=v)
                for fr in c.decode(v):
                    last = fr.to_ndarray(format="bgr24")
            if last is None:
                raise RuntimeError(f"无法从视频解码有效帧: {path} (target_idx={target_idx})")
            return last

    def get_roi_pair_bgr(self, m_idx: int):
        """LRU-cached (Master ROI BGR, Warped Patch ROI BGR) for instant live canvas re-compositing while painting!"""
        m_idx = int(np.clip(m_idx, 0, self.stack.nm - 1))
        if m_idx in self._roi_pair_lru:
            self._roi_pair_lru.move_to_end(m_idx)
            return self._roi_pair_lru[m_idx]

        x0, y0, rw, rh = self.roi_box
        m_full = self._decode_single_bgr(self.master_path, m_idx)
        m_roi = np.ascontiguousarray(m_full[y0:y0 + rh, x0:x0 + rw])

        p0 = int(self.sync["plan_p0"][min(m_idx, len(self.sync["plan_p0"]) - 1)])
        p_full = self._decode_single_bgr(self.patch_paths[0], p0)
        p_roi = cv.warpAffine(p_full, self._M_local, (rw, rh), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)

        self._roi_pair_lru[m_idx] = (m_roi, p_roi)
        while len(self._roi_pair_lru) > 48:
            self._roi_pair_lru.popitem(last=False)
        return m_roi, p_roi

    def composite_roi_live(self, m_idx: int, feather: float = 16.0, guided: bool = True, multiband: bool = True):
        """Run exact Guided + Minimum-Error Seam + Multi-Band composite on ROI in <20ms on resident GPU!"""
        torch = self.gpu.torch
        F = self.gpu.F
        m_roi, p_roi = self.get_roi_pair_bgr(m_idx)
        rh, rw = m_roi.shape[:2]
        alpha_u8 = self.stack.compose_alpha_u8(m_idx)

        with torch.inference_mode():
            m_t = torch.from_numpy(m_roi).to(self.gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]
            p_t = torch.from_numpy(p_roi).to(self.gpu.device, dtype=torch.float32).permute(2, 0, 1)[None]

            gi = min(m_idx, len(self.gains_sm) - 1)
            gt = torch.tensor(self.gains_sm[gi], device=self.gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
            bt = torch.tensor(self.biases_sm[gi], device=self.gpu.device, dtype=torch.float32).view(1, 3, 1, 1)
            p_lin = (p_t * gt + bt).clamp_(0.0, 255.0)

            a_h = torch.from_numpy(alpha_u8.astype(np.float32) / 255.0).to(self.gpu.device)[None, None]
            a_up = F.interpolate(a_h, size=(rh, rw), mode="bilinear", align_corners=False)

            gx, gy = self.gpu._get_hw_grid(rh, rw)
            ex = torch.minimum(gx / 20.0, (rw - 1 - gx) / 20.0).clamp_(0.0, 1.0)
            ey = torch.minimum(gy / 20.0, (rh - 1 - gy) / 20.0).clamp_(0.0, 1.0)
            edge_safe = ((ey * ey * (3.0 - 2.0 * ey)) * (ex * ex * (3.0 - 2.0 * ex)))[None, None]

            a_4k = self.gpu.min_error_seam_feather_gpu(m_t, p_lin, a_up, feather_px=feather, guided=guided) * edge_safe

            ring_w = ((a_4k > 0.02) & (a_4k < 0.65)).to(torch.float32)
            local_off = (self.gpu.fast_blur_rep((p_lin - m_t) * ring_w, 48.0, ds=4) / (self.gpu.fast_blur_rep(ring_w, 48.0, ds=4) + 0.04)).clamp_(-10.0, 10.0)
            interior = self.gpu.smoothstep(a_4k, 0.55, 0.95)
            p_fin = (p_lin - local_off * (1.0 - 0.55 * interior)).clamp_(0.0, 255.0)

            if multiband:
                comp_t = self.gpu.laplacian_blend_gpu(m_t, p_fin, a_4k, levels=3)
            else:
                comp_t = m_t * (1.0 - a_4k) + p_fin * a_4k

            comp_roi = comp_t[0].permute(1, 2, 0).clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()
            alpha_roi = a_4k[0, 0].clamp_(0.0, 1.0).cpu().numpy()
        return m_roi, comp_roi, alpha_roi
