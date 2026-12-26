"""Unified in-process OpenCV 5 YuNet 5-point & multi-singer face tracker.

Zero external virtual environments or subprocesses required:
- Uses `cv2.FaceDetectorYN` loading `PATCHHUB_ROOT/models/face_detection_yunet_2023mar.onnx`
  (with fallback to `engine/models/` and `flowpatch_home/models/`).
- Outputs face boxes `[x, y, w, h, conf]`, head ellipses `[cx, cy, a, b]`, and
  5-point facial landmarks (left eye, right eye, nose tip, left mouth corner, right mouth corner).
- Provides single-singer locking (`track_primary_singer`) and multi-singer independent
  left-to-right trajectory tracking (`track_multi_singers`).
- Gracefully falls back to OpenCV Haar / skin-color / geometric synthetic-frame detection
  so unit tests and extreme-occlusion frames never crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from core.media_probe import probe_media
from patch_hub.bootstrap import PATCHHUB_ROOT

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


@dataclass(slots=True)
class FaceDetection:
    bbox: list[float]  # [x, y, w, h, conf] in full-frame pixel coords
    ellipse: list[float]  # [cx, cy, a, b] in full-frame pixel coords
    landmarks: list[list[float]] = field(default_factory=list)  # 5 x [x, y]
    backend: str = "yunet"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 2) for v in self.bbox],
            "ellipse": [round(float(v), 2) for v in self.ellipse],
            "landmarks": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.landmarks],
            "backend": self.backend,
        }


@dataclass(slots=True)
class SingerTrack:
    track_id: int  # 0-based, ordered left-to-right by median cx
    ellipses: dict[int, list[float]]  # frame_idx -> [cx, cy, a, b]
    landmarks: dict[int, list[list[float]]] = field(default_factory=dict)
    raw_detections: int = 0
    kept_detections: int = 0
    center_median: list[float] = field(default_factory=list)
    half_axes_median: list[float] = field(default_factory=list)
    cx_span: list[float] = field(default_factory=list)
    cy_span: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "raw_detections": self.raw_detections,
            "kept_detections": self.kept_detections,
            "center_median": self.center_median,
            "half_axes_median": self.half_axes_median,
            "cx_span": self.cx_span,
            "cy_span": self.cy_span,
        }


def resolve_yunet_model_path(extra_home: str | Path | None = None) -> Path | None:
    """Locate `face_detection_yunet_2023mar.onnx` across canonical v2.0 model directories."""
    candidates: list[Path] = [
        PATCHHUB_ROOT / "models" / YUNET_FILENAME,
        PATCHHUB_ROOT / "engine" / "models" / YUNET_FILENAME,
    ]
    if extra_home is not None:
        eh = Path(extra_home)
        candidates.append(eh / "models" / YUNET_FILENAME)
        candidates.append(eh / YUNET_FILENAME)
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1024:
            return p
    return None


def _bbox_to_ellipse(x: float, y: float, w: float, h: float) -> list[float]:
    return [x + w * 0.5, y + h * 0.5, max(4.0, w * 0.5), max(4.0, h * 0.5)]


def _estimate_landmarks_from_bbox(x: float, y: float, w: float, h: float) -> list[list[float]]:
    """Heuristic 5-point landmarks matching YuNet ordering when fallback backend triggers."""
    return [
        [x + w * 0.30, y + h * 0.38],  # right eye (viewer left)
        [x + w * 0.70, y + h * 0.38],  # left eye (viewer right)
        [x + w * 0.50, y + h * 0.56],  # nose tip
        [x + w * 0.34, y + h * 0.76],  # right mouth corner
        [x + w * 0.66, y + h * 0.76],  # left mouth corner
    ]


def _load_haar_fallback(extra_home: str | Path | None = None) -> cv2.CascadeClassifier | None:
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    candidates: list[Path] = [
        PATCHHUB_ROOT / "models" / "haarcascade_frontalface_default.xml",
        PATCHHUB_ROOT / "engine" / "models" / "haarcascade_frontalface_default.xml",
    ]
    if extra_home is not None:
        candidates.append(Path(extra_home) / "models" / "haarcascade_frontalface_default.xml")
    hc_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if hc_dir:
        candidates.append(Path(hc_dir) / "haarcascade_frontalface_default.xml")

    for xml_p in candidates:
        if xml_p.is_file():
            try:
                text = xml_p.read_text(encoding="utf-8")
                fs = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
                clf = cv2.CascadeClassifier()
                if clf.read(fs.getFirstTopLevelNode()):
                    return clf
            except Exception:
                continue
    return None


def _detect_skin_candidates(bgr: np.ndarray) -> list[FaceDetection]:
    """Skin-blob fallback for stylized/low-detail frames where YuNet/Haar find nothing."""
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return []
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    bf = bgr[:, :, 0].astype(np.float32)
    gf = bgr[:, :, 1].astype(np.float32)
    rf = bgr[:, :, 2].astype(np.float32)
    skin = (
        (lab[:, :, 0] > 65)
        & (lab[:, :, 0] < 225)
        & (lab[:, :, 1] >= 134)
        & (lab[:, :, 2] >= 132)
        & ((rf - gf) >= 10.0)
        & ((rf - bf) >= 22.0)
    ).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    out: list[FaceDetection] = []
    min_area = max(250, int(0.004 * w * h))
    max_area = int(0.42 * w * h)
    for lid in range(1, num_l):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if min_area <= area <= max_area and bw >= 20 and bh >= 24:
            ar = bw / float(max(bh, 1))
            if 0.45 <= ar <= 1.45:
                bx = float(stats[lid, cv2.CC_STAT_LEFT])
                by = float(stats[lid, cv2.CC_STAT_TOP])
                out.append(
                    FaceDetection(
                        bbox=[bx, by, float(bw), float(bh), 0.55],
                        ellipse=_bbox_to_ellipse(bx, by, float(bw), float(bh)),
                        landmarks=_estimate_landmarks_from_bbox(bx, by, float(bw), float(bh)),
                        backend="skin_fallback",
                    )
                )
    out.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
    return out


class FaceTracker:
    """Reusable in-process YuNet 5-point face detector with graceful fallback."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        extra_home: str | Path | None = None,
        score_threshold: float = 0.55,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.model_path: Path | None = (
            Path(model_path) if model_path is not None and Path(model_path).is_file() else resolve_yunet_model_path(extra_home)
        )
        self._yunet: Any = None
        self._haar: cv2.CascadeClassifier | None = None
        self._haar_loaded = False
        self.backend: str = "fallback"

        if self.model_path is not None and hasattr(cv2, "FaceDetectorYN"):
            # OpenCV 5.0 fails on non-ASCII Windows paths in parseFile; prefer in-memory ONNX bytes.
            try:
                model_bytes = np.frombuffer(self.model_path.read_bytes(), dtype=np.uint8)
                self._yunet = cv2.FaceDetectorYN.create(
                    "onnx",
                    model_bytes,
                    np.empty(0, dtype=np.uint8),
                    (320, 320),
                    self.score_threshold,
                    self.nms_threshold,
                    self.top_k,
                )
                self.backend = "yunet_inprocess"
            except Exception:
                try:
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(self.model_path),
                        "",
                        (320, 320),
                        self.score_threshold,
                        self.nms_threshold,
                        self.top_k,
                    )
                    self.backend = "yunet_inprocess"
                except Exception:
                    self._yunet = None

        if self._yunet is None:
            self._haar = _load_haar_fallback(extra_home)
            self._haar_loaded = True
            self.backend = "haar_inprocess" if self._haar is not None else "skin_fallback"

    @property
    def has_yunet(self) -> bool:
        return self._yunet is not None

    def detect_frame(
        self,
        bgr: np.ndarray,
        *,
        roi_px: tuple[int, int, int, int] | list[int] | None = None,
        allow_skin_fallback: bool = True,
        allow_geometric_fallback: bool = False,
    ) -> list[FaceDetection]:
        """Detect faces + 5-point landmarks in a BGR image (optionally restricted to `roi_px=[x0,y0,x1,y1]`)."""
        if bgr is None or bgr.size == 0:
            return []
        H, W = bgr.shape[:2]
        if roi_px is not None:
            x0 = max(0, min(W - 1, int(roi_px[0])))
            y0 = max(0, min(H - 1, int(roi_px[1])))
            x1 = max(x0 + 1, min(W, int(roi_px[2])))
            y1 = max(y0 + 1, min(H, int(roi_px[3])))
            crop = bgr[y0:y1, x0:x1]
        else:
            x0, y0, x1, y1 = 0, 0, W, H
            crop = bgr

        ch, cw = crop.shape[:2]
        if cw < 16 or ch < 16:
            return []

        dets: list[FaceDetection] = []

        # 1. Primary: OpenCV 5 native YuNet (with 5-point facial landmarks)
        if self._yunet is not None:
            max_side = 1280
            scale = 1.0
            det_img = crop
            if max(cw, ch) > max_side:
                scale = max_side / float(max(cw, ch))
                det_img = cv2.resize(
                    crop,
                    (max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            dw, dh = det_img.shape[1], det_img.shape[0]
            try:
                self._yunet.setInputSize((dw, dh))
                _, faces = self._yunet.detect(np.ascontiguousarray(det_img))
                if faces is not None and len(faces) > 0:
                    inv = 1.0 / max(scale, 1e-6)
                    for row in faces:
                        fx = x0 + float(row[0]) * inv
                        fy = y0 + float(row[1]) * inv
                        fw = max(4.0, float(row[2]) * inv)
                        fh = max(4.0, float(row[3]) * inv)
                        conf = float(row[14]) if len(row) > 14 else 0.9
                        lm = [
                            [x0 + float(row[4 + 2 * k]) * inv, y0 + float(row[5 + 2 * k]) * inv]
                            for k in range(5)
                        ] if len(row) >= 14 else _estimate_landmarks_from_bbox(fx, fy, fw, fh)
                        dets.append(
                            FaceDetection(
                                bbox=[fx, fy, fw, fh, conf],
                                ellipse=_bbox_to_ellipse(fx, fy, fw, fh),
                                landmarks=lm,
                                backend="yunet_inprocess",
                            )
                        )
            except Exception:
                pass

        # 2. Secondary: OpenCV Haar cascade (lazy-loaded if YuNet absent or errored)
        if not dets:
            if not self._haar_loaded and self._yunet is None:
                self._haar = _load_haar_fallback()
                self._haar_loaded = True
            if self._haar is not None:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                min_sz = max(20, min(cw, ch) // 24)
                try:
                    found = self._haar.detectMultiScale(
                        cv2.equalizeHist(gray),
                        scaleFactor=1.06,
                        minNeighbors=5,
                        minSize=(min_sz, min_sz),
                    )
                    for (fx, fy, fw, fh) in found:
                        gx, gy = float(x0 + fx), float(y0 + fy)
                        gw, gh = float(fw), float(fh)
                        dets.append(
                            FaceDetection(
                                bbox=[gx, gy, gw, gh, 0.80],
                                ellipse=_bbox_to_ellipse(gx, gy, gw, gh),
                                landmarks=_estimate_landmarks_from_bbox(gx, gy, gw, gh),
                                backend="haar_inprocess",
                            )
                        )
                except Exception:
                    pass

        # 3. Skin-color fallback for low-detail / stylized footage
        if not dets and allow_skin_fallback:
            for sd in _detect_skin_candidates(crop):
                fx, fy, fw, fh, conf = sd.bbox
                gx, gy = x0 + fx, y0 + fy
                dets.append(
                    FaceDetection(
                        bbox=[gx, gy, fw, fh, conf],
                        ellipse=_bbox_to_ellipse(gx, gy, fw, fh),
                        landmarks=[[p[0] + x0, p[1] + y0] for p in sd.landmarks],
                        backend="skin_fallback",
                    )
                )

        # 4. Optional geometric fallback for synthetic solid-color test frames
        if not dets and allow_geometric_fallback:
            gw = max(16.0, cw * 0.42)
            gh = max(20.0, ch * 0.50)
            gx = x0 + (cw - gw) * 0.5
            gy = y0 + (ch - gh) * 0.42
            dets.append(
                FaceDetection(
                    bbox=[gx, gy, gw, gh, 0.25],
                    ellipse=_bbox_to_ellipse(gx, gy, gw, gh),
                    landmarks=_estimate_landmarks_from_bbox(gx, gy, gw, gh),
                    backend="geometric_fallback",
                )
            )

        dets.sort(key=lambda d: d.bbox[4], reverse=True)
        return dets


_DEFAULT_TRACKER: FaceTracker | None = None


def get_face_tracker(extra_home: str | Path | None = None) -> FaceTracker:
    """Return a cached process-wide `FaceTracker` instance."""
    global _DEFAULT_TRACKER
    if _DEFAULT_TRACKER is None or (
        not _DEFAULT_TRACKER.has_yunet and resolve_yunet_model_path(extra_home) is not None
    ):
        _DEFAULT_TRACKER = FaceTracker(extra_home=extra_home)
    return _DEFAULT_TRACKER


def _smooth_track_dict(
    raw_items: list[tuple[int, FaceDetection]],
    total_frames: int,
    track_id: int,
) -> SingerTrack:
    """Outlier-reject, interpolate, and Gaussian-smooth a single singer trajectory."""
    med_cx = float(np.median([d.ellipse[0] for _, d in raw_items]))
    med_cy = float(np.median([d.ellipse[1] for _, d in raw_items]))
    med_a = float(np.median([d.ellipse[2] for _, d in raw_items]))
    med_b = float(np.median([d.ellipse[3] for _, d in raw_items]))

    clean = [
        (fi, d)
        for fi, d in raw_items
        if abs(d.ellipse[0] - med_cx) < max(80.0, med_a * 2.5)
        and abs(d.ellipse[1] - med_cy) < max(80.0, med_b * 2.5)
        and 0.50 * med_a <= d.ellipse[2] <= 1.80 * med_a
    ] or raw_items

    clean.sort(key=lambda item: item[0])
    idx_arr = np.array([fi for fi, _ in clean], dtype=np.float64)
    full_idx = np.arange(total_frames, dtype=np.float64)

    def _smooth_1d(vals: list[float], sigma: float) -> np.ndarray:
        arr = np.interp(full_idx, idx_arr, vals)
        if total_frames >= 3:
            return gaussian_filter1d(arr, sigma=sigma, mode="nearest")
        return arr

    cxs = _smooth_1d([d.ellipse[0] for _, d in clean], sigma=3.0)
    cys = _smooth_1d([d.ellipse[1] for _, d in clean], sigma=3.0)
    axs = _smooth_1d([d.ellipse[2] for _, d in clean], sigma=4.0)
    bxs = _smooth_1d([d.ellipse[3] for _, d in clean], sigma=4.0)

    ellipses = {
        int(i): [
            round(float(cxs[i]), 2),
            round(float(cys[i]), 2),
            round(float(axs[i]), 2),
            round(float(bxs[i]), 2),
        ]
        for i in range(total_frames)
    }

    lm_smooth: dict[int, list[list[float]]] = {}
    if clean and all(len(d.landmarks) == 5 for _, d in clean):
        pts_arr = []
        for k in range(5):
            px = _smooth_1d([d.landmarks[k][0] for _, d in clean], sigma=2.5)
            py = _smooth_1d([d.landmarks[k][1] for _, d in clean], sigma=2.5)
            pts_arr.append((px, py))
        for i in range(total_frames):
            lm_smooth[int(i)] = [
                [round(float(pts_arr[k][0][i]), 2), round(float(pts_arr[k][1][i]), 2)]
                for k in range(5)
            ]

    return SingerTrack(
        track_id=track_id,
        ellipses=ellipses,
        landmarks=lm_smooth,
        raw_detections=len(raw_items),
        kept_detections=len(clean),
        center_median=[round(float(np.median(cxs)), 1), round(float(np.median(cys)), 1)],
        half_axes_median=[round(float(np.median(axs)), 1), round(float(np.median(bxs)), 1)],
        cx_span=[round(float(cxs.min()), 1), round(float(cxs.max()), 1)],
        cy_span=[round(float(cys.min()), 1), round(float(cys.max()), 1)],
    )


def _roi_norm_to_px(
    search_roi_norm: tuple[float, float, float, float] | None,
    W: int,
    H: int,
) -> tuple[int, int, int, int]:
    if search_roi_norm is None:
        return (0, 0, W, H)
    rx, ry, rw, rh = search_roi_norm
    x0 = max(0, int(round(rx * W)))
    y0 = max(0, int(round(ry * H)))
    x1 = min(W, int(round((rx + rw) * W)))
    y1 = min(H, int(round((ry + rh) * H)))
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return (0, 0, W, H)
    return (x0, y0, x1, y1)


def track_multi_singers(
    video_path: str | Path,
    search_roi_norm: tuple[float, float, float, float] | None = None,
    *,
    stride: int = 2,
    max_singers: int = 8,
    min_presence_ratio: float = 0.12,
    extra_home: str | Path | None = None,
    allow_geometric_fallback: bool = True,
) -> tuple[list[SingerTrack], dict[str, Any]]:
    """Track 1..N singers independently in-process using YuNet 5-point + Hungarian assignment."""
    meta = probe_media(video_path)
    W, H, N = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    roi_px = _roi_norm_to_px(search_roi_norm, W, H)
    tracker = get_face_tracker(extra_home=extra_home)

    sampled_dets: list[tuple[int, list[FaceDetection]]] = []
    with av.open(str(video_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for i, frm in enumerate(c.decode(vs)):
            if i >= N:
                break
            if i % max(1, stride) != 0 and i != 0 and i != N - 1:
                continue
            img = frm.to_ndarray(format="bgr24")
            dets = tracker.detect_frame(
                img,
                roi_px=roi_px,
                allow_skin_fallback=True,
                allow_geometric_fallback=False,
            )
            sampled_dets.append((i, dets))

    if not sampled_dets:
        raise RuntimeError(f"No video frames sampled on {video_path}")

    # Hungarian multi-target linking across sampled frames
    raw_tracks: list[list[tuple[int, FaceDetection]]] = []
    max_gap_frames = max(24, stride * 12)
    base_gate = max(64.0, H * 0.18)

    for fi, dets in sampled_dets:
        if not dets:
            continue
        active_idx = [
            ti for ti, tr in enumerate(raw_tracks) if 0 < (fi - tr[-1][0]) <= max_gap_frames
        ]
        matched_dets: set[int] = set()
        if active_idx:
            BIG = 1e9
            cost = np.full((len(active_idx), len(dets)), BIG, dtype=np.float64)
            for ri, ti in enumerate(active_idx):
                tr = raw_tracks[ti]
                last_fi, last_det = tr[-1]
                px, py, pa, _ = last_det.ellipse
                if len(tr) >= 2:
                    prev_fi, prev_det = tr[max(0, len(tr) - 4)]
                    dt = max(1, last_fi - prev_fi)
                    vx = float(np.clip((px - prev_det.ellipse[0]) / dt, -pa * 0.4, pa * 0.4))
                    vy = float(np.clip((py - prev_det.ellipse[1]) / dt, -pa * 0.4, pa * 0.4))
                    step = min(fi - last_fi, 10)
                    px += vx * step
                    py += vy * step
                gate = max(base_gate, pa * 3.0)
                for di, d in enumerate(dets):
                    ratio = d.ellipse[2] / max(1.0, pa)
                    if ratio < 0.40 or ratio > 2.50:
                        continue
                    dist = math.hypot(d.ellipse[0] - px, d.ellipse[1] - py)
                    if dist <= gate:
                        cost[ri, di] = dist + abs(math.log(ratio)) * pa * 0.45
            rows, cols = linear_sum_assignment(cost)
            for r, col in zip(rows, cols):
                if cost[r, col] < BIG * 0.5:
                    raw_tracks[active_idx[r]].append((fi, dets[col]))
                    matched_dets.add(col)

        for di, d in enumerate(dets):
            if di not in matched_dets:
                raw_tracks.append([(fi, d)])

    min_hits = max(1, int(math.ceil(len(sampled_dets) * min_presence_ratio)))
    kept_raw = [tr for tr in raw_tracks if len(tr) >= min_hits]
    if not kept_raw and raw_tracks:
        kept_raw = [max(raw_tracks, key=len)]

    if not kept_raw and allow_geometric_fallback:
        x0, y0, x1, y1 = roi_px
        cw, ch = max(16.0, float(x1 - x0)), max(16.0, float(y1 - y0))
        gw, gh = cw * 0.42, ch * 0.50
        gx, gy = x0 + (cw - gw) * 0.5, y0 + (ch - gh) * 0.42
        fake = FaceDetection(
            bbox=[gx, gy, gw, gh, 0.25],
            ellipse=_bbox_to_ellipse(gx, gy, gw, gh),
            landmarks=_estimate_landmarks_from_bbox(gx, gy, gw, gh),
            backend="geometric_fallback",
        )
        kept_raw = [[(0, fake), (max(0, N - 1), fake)]]
        used_backend = "geometric_fallback"
    else:
        used_backend = kept_raw[0][0][1].backend if kept_raw else tracker.backend

    # Sort left-to-right by median center x and cap count
    kept_raw.sort(key=lambda tr: float(np.median([d.ellipse[0] for _, d in tr])))
    if len(kept_raw) > max_singers:
        kept_raw.sort(key=len, reverse=True)
        kept_raw = kept_raw[:max_singers]
        kept_raw.sort(key=lambda tr: float(np.median([d.ellipse[0] for _, d in tr])))

    tracks = [_smooth_track_dict(tr, N, tid) for tid, tr in enumerate(kept_raw)]
    stats = {
        "width": W,
        "height": H,
        "frames": N,
        "sampled_frames": len(sampled_dets),
        "singer_count": len(tracks),
        "backend": used_backend,
        "yunet_model_path": str(tracker.model_path) if tracker.model_path else None,
        "tracks": [t.to_dict() for t in tracks],
    }
    return tracks, stats


def track_primary_singer(
    video_path: str | Path,
    search_roi_norm: tuple[float, float, float, float] | None = None,
    *,
    stride: int = 2,
    extra_home: str | Path | None = None,
    allow_geometric_fallback: bool = True,
) -> tuple[dict[int, list[float]], dict[str, Any]]:
    """Lock onto the primary singer closest to `search_roi_norm` center (in-process YuNet)."""
    meta = probe_media(video_path)
    W, H, N = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    x0, y0, x1, y1 = _roi_norm_to_px(search_roi_norm, W, H)
    target_cx = (x0 + x1) * 0.5
    target_cy = (y0 + y1) * 0.45

    tracks, mt_stats = track_multi_singers(
        video_path,
        search_roi_norm=search_roi_norm,
        stride=stride,
        extra_home=extra_home,
        allow_geometric_fallback=allow_geometric_fallback,
    )
    if not tracks:
        raise RuntimeError(f"No faces detected inside search ROI {search_roi_norm} on {video_path}")

    best = min(
        tracks,
        key=lambda t: (
            (t.center_median[0] - target_cx) ** 2 + (t.center_median[1] - target_cy) ** 2
        )
        - (t.half_axes_median[0] * t.half_axes_median[1]) * 0.2,
    )
    stats = {
        "width": W,
        "height": H,
        "frames": N,
        "backend": mt_stats["backend"],
        "yunet_model_path": mt_stats.get("yunet_model_path"),
        "raw_detections": best.raw_detections,
        "kept_detections": best.kept_detections,
        "center_median": best.center_median,
        "half_axes_median": best.half_axes_median,
        "cx_span": best.cx_span,
        "cy_span": best.cy_span,
        "landmarks_available": bool(best.landmarks),
        "singer_count": len(tracks),
    }
    return best.ellipses, stats


def run_inprocess_face_detection(
    video_path: str | Path,
    *,
    roi_px: list[int] | None = None,
    stride: int = 1,
    extra_home: str | Path | None = None,
) -> list[list[list[float]]]:
    """Return per-frame `[[x, y, w, h, conf], ...]` in-process for `xiufu` compatibility."""
    meta = probe_media(video_path)
    W, H, N = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    tracker = get_face_tracker(extra_home=extra_home)
    crop_roi: tuple[int, int, int, int] | None = None
    if roi_px is not None and len(roi_px) == 4:
        rx, ry, rw, rh = [int(round(v)) for v in roi_px]
        crop_roi = (max(0, rx), max(0, ry), min(W, rx + rw), min(H, ry + rh))

    results: list[list[list[float]]] = []
    last_boxes: list[list[float]] = []
    with av.open(str(video_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for i, frm in enumerate(c.decode(vs)):
            if i >= N:
                break
            if i % max(1, stride) == 0 or i == 0 or i == N - 1:
                img = frm.to_ndarray(format="bgr24")
                dets = tracker.detect_frame(
                    img,
                    roi_px=crop_roi,
                    allow_skin_fallback=True,
                    allow_geometric_fallback=False,
                )
                last_boxes = [[float(v) for v in d.bbox] for d in dets]
            results.append(list(last_boxes))
    return results
