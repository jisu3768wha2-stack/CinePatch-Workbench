"""FlowPatch V9.1: local, offline, CFR, zero-based frame numbers."""
import hashlib
import json
import os
import time
from fractions import Fraction
from pathlib import Path
from functools import lru_cache

import av
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
PATCHHUB_ROOT = ROOT.parent if ROOT.name.lower() == 'engine' else ROOT
MODELS = {
    'tiny': '48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7',
    'base-plus': '2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780'
}
YUNET_MODEL_NAME = 'face_detection_yunet_2023mar.onnx'
YUNET_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
HAAR_MODEL_NAME = 'haarcascade_frontalface_default.xml'
HAAR_SHA256 = '0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0'


@lru_cache(maxsize=8)
def sha(path, size, modified):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _models_roots():
    roots = []
    env_dir = os.getenv('PATCHHUB_MODELS_DIR', '').strip()
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    for cand in (PATCHHUB_ROOT / 'models', ROOT / 'models'):
        if cand not in roots:
            roots.append(cand)
    return roots


def _locate_model_file(rel_path):
    for base in _models_roots():
        cand = base / rel_path
        if cand.is_file():
            return cand
    return (PATCHHUB_ROOT / 'models') / rel_path


@lru_cache(maxsize=2)
def _load_verified_bytes(path_str, size, modified, expected_sha):
    p = Path(path_str)
    actual = sha(p, size, modified)
    if actual != expected_sha:
        raise ValueError(f'模型文件哈希不匹配: {p.name}')
    return p.read_bytes()


def model_dir(key=None):
    key = key or os.getenv('FLOWPATCH_SAM', 'tiny')
    if key not in MODELS:
        raise ValueError('模型仅允许 tiny / base-plus')
    file = _locate_model_file(Path('sam2.1-hiera-' + key) / 'model.safetensors')
    stat = file.stat()
    if sha(file, stat.st_size, stat.st_mtime_ns) != MODELS[key]:
        raise ValueError(f'权重不匹配，已停止加载 {key}')
    return file.parent


def timeline(path):
    # Packet presentation order differs from decode order for B frames.
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        fps = v.average_rate or v.guessed_rate
        if not fps or fps <= 0:
            raise ValueError('帧率不明确，请先转为恒定帧率')
        times = sorted(p.pts for p in c.demux(v) if p.pts is not None)
        if not times or (v.frames and len(times) != v.frames):
            raise ValueError('帧时间戳不完整，请先检查源文件')
        ticks = float(fps * v.time_base)
        error = np.abs((np.array(times) - times[0]) * ticks - np.arange(len(times)))
        if np.max(error) > max(.08, 1.1 * ticks):
            raise ValueError(f'检测到不规则时间轴 F{int(error.argmax())}，请先转换恒定帧率，避免静默错帧')
        return fps, len(times)


def selected_frames(container, stream, ids, rate):
    ids = sorted(set(ids))
    # Seek back to the previous keyframe. Never substitute a different frame.
    if len(ids) > 8 or stream.start_time is None or not container.duration:
        for i, fr in enumerate(container.decode(stream)):
            if i in ids:
                yield i, fr
            if i >= ids[-1]:
                return
        return
    for target in ids:
        pts = stream.start_time + int(target / (Fraction(rate) * stream.time_base))
        container.seek(pts, stream=stream, backward=True)
        for fr in container.decode(stream):
            i = round((fr.pts - stream.start_time) * stream.time_base * Fraction(rate))
            if i == target:
                yield i, fr
                break
            if i > target:
                raise ValueError(f'无法精确定位 F{target}')


def packed(gpu, planes):
    return gpu.torch.cat([x.reshape(-1) for x in planes]).round().clamp_(0, 1023).short().cpu().numpy().view(np.uint16)


def unpack(buf, w, h):
    n = w * h
    return [buf[:n].reshape(h, w), buf[n:n + n // 4].reshape(h // 2, w // 2), buf[n + n // 4:].reshape(h // 2, w // 2)]


def crop(planes, box):
    x, y, w, h = box
    return [a[y // s:(y + h) // s, x // s:(x + w) // s] for a, s in zip(planes, (1, 2, 2))]


def write_delta(gpu, dest, change, y, uv):
    # Only one device-to-host fence per ROI. Preserve original chroma at zero delta.
    b, g, r = change[0]
    dy = .0722 * b + .7152 * g + .2126 * r
    duv = gpu.F.avg_pool2d(gpu.torch.stack(((b - dy) * (896 / (1.8556 * 255)), (r - dy) * (896 / (1.5748 * 255)))), 2)
    result = packed(gpu, (y + (dy * (876 / 255)).round(), uv + duv.round()))
    for dst, src in zip(dest, unpack(result, y.shape[1], y.shape[0])):
        dst[:] = src


def shape_mask(gpu, alpha, cfg, fi, opts, size):
    # Normalized coordinates on the output canvas. Keyframes interpolate geometry.
    x, y, w, h = cfg['roi_dst']
    W, H = size
    X, Y = gpu._get_hw_grid(h, w)
    for rule in opts.get('masks', []):
        if not rule.get('start', 0) <= fi <= rule.get('end', 10**9):
            continue
        keys = sorted(rule['keys'])
        if not keys or any(len(k) != 5 for k in keys):
            raise ValueError('遮罩关键帧为 [帧号,中心X,中心Y,半宽,半高]')
        t, *vals = zip(*keys)
        cx, cy, rx, ry = (np.interp(fi, t, v) for v in vals)
        if rx <= 0 or ry <= 0:
            raise ValueError('遮罩半径必须大于零')
        a = ((X + x - cx * W) / (rx * W)).abs()
        b = ((Y + y - cy * H) / (ry * H)).abs()
        dist = gpu.torch.maximum(a, b) if rule.get('rect') else (a.square() + b.square()).sqrt()
        soft = min(1., max(.001, float(rule.get('soft', .22))))
        outside = gpu.smoothstep(dist, 1 - soft, 1.)
        if rule['mode'] not in ('protect', 'include'):
            raise ValueError('遮罩模式仅限 protect 或 include')
        alpha = alpha * (outside if rule['mode'] == 'protect' else 1 - outside)
    return alpha


class Audit:
    """Track local temporal changes in the patch residual, not the global scene."""
    def __init__(self, fps):
        self.fps = float(fps)
        self.prev = {}
        self.events = []
        self.scores = []
        self.hits = 0
        self.repairs = []

    def observe(self, i, k, before, after, box):
        x, y, w, h = box
        def tiles(planes):
            return np.stack([cv.resize(a, (32, 24), interpolation=cv.INTER_AREA) for a in planes]).astype(np.float32) / 4
        d = tiles(after) - before
        hist = self.prev.setdefault(k, [])
        if len(hist) == 2 and hist[-2][0] == i - 2:
            local = np.abs(hist[-1][1] - .5 * (hist[0][1] + d))
            channel, row, col = np.unravel_index(local.argmax(), local.shape)
            peak = float(local.max())
            self.scores.append(peak)
            if peak > 10:
                self.events.append(dict(frame=i - 1, seconds=round((i - 1) / self.fps, 4),
                    reason='局部亮度突变' if channel == 0 else '局部色度突变',
                    xy=[int(x + (col + .5) * w / 32), int(y + (row + .5) * h / 24)], peak=round(peak, 2)))
        hist[:] = hist[-1:] + [(i, d)]

    def report(self):
        return dict(check='32x24 YUV residual tiles, pre-encode', events=self.events,
                    p95=round(float(np.percentile(self.scores, 95)), 3) if self.scores else None,
                    frames_reused=self.hits, corrections=self.repairs)


def small(planes):
    return np.stack([cv.resize(a, (32, 24), interpolation=cv.INTER_AREA) for a in planes]).astype(np.float32) / 4


def smooth_track(meta, audit):
    # Reject isolated registration outliers; never rewrite mouth motion.
    M = meta['Ms'].copy()
    a, b = meta['valid_start'], meta['valid_end']
    for i in range(a + 1, b):
        left, right = M[i - 1, :, 2], M[i + 1, :, 2]
        dev = np.linalg.norm(M[i, :, 2] - (left + right) * .5)
        if dev > 3 and np.linalg.norm(left - right) < 1.25:
            meta['Ms'][i, :, 2] = (left + right) * .5
            audit.repairs.append(dict(frame=i, reason='配准突刺', px=round(float(dev), 2)))
    for field in ('dL', 'da', 'db', 'border_bias'):
        values = meta[field]
        if len(values) > 4:
            sm = cv.GaussianBlur(values.reshape(len(values), -1), (1, 5), 0).reshape(values.shape)
            values[:] = sm


def save_report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf8')
    os.replace(tmp, path)


def match_rate(path, rate, cdir):
    from sync_v4 import file_fingerprint
    from engine import ffmpeg
    import subprocess
    other, n = timeline(path)
    if other == rate:
        return path
    key = file_fingerprint(path, extra='resample' + str(rate))
    target = cdir / f'cfr_{key}.mkv'
    if not target.is_file():
        temp = target.with_suffix('.' + str(os.getpid()) + '.tmp.mkv')
        subprocess.run([ffmpeg(), '-nostdin', '-v', 'error', '-y', '-i', path, '-map', '0:v:0', '-an', '-vf',
                        f'setpts=PTS-STARTPTS,fps={rate}:round=near', '-c:v', 'ffv1', '-level', '3', str(temp)], check=True)
        os.replace(temp, target)
    return str(target)


def manual_track(p, settings, n, w, h):
    from engine import info
    meta = info(p)
    M = np.array(settings['affine'], dtype=np.float32)
    if M.shape != (2, 3) or not np.isfinite(M).all() or abs(np.linalg.det(M[:, :2])) < 1e-6:
        raise ValueError('需要有效的补丁到主画面的 2×3 仿射矩阵')
    x, y, rw, rh = settings['roi']
    if min(x, y) < 0 or min(rw, rh) < 32 or x + rw > w or y + rh > h:
        raise ValueError('局部区域超出主画面')
    M[0] *= 1920 / w
    M[1] *= 1080 / h
    off = int(settings['offset'])
    start = max(off, 0)
    end = min(n - 1, off + timeline(p)[1] - 1)
    if end < start:
        raise ValueError('补丁与主片无重叠')
    return dict(patch_path=p, n_p=meta['frames'], pw_p=meta['width'], ph_p=meta['height'],
                exact_off=off, valid_start=start, valid_end=end, allow_tail_ext=False,
                roi_hd=[x * 1920 / w, y * 1080 / h, rw * 1920 / w, rh * 1080 / h],
                has_face=False, is_face_only=False, Ms=np.repeat(M[None], n, axis=0),
                dL=np.zeros(n), da=np.zeros(n), db=np.zeros(n), border_bias=np.zeros((n, 3)),
                head_shift_hd=np.zeros((n, 2)))


class PatchStream:
    """Sequential & keyframe-seek-accelerated patch reader (retains only the last decoded frame)."""
    def __init__(self, path):
        self.path = str(path)
        self.c = av.open(self.path)
        self.v = self.c.streams.video[0]
        self.v.thread_type = 'AUTO'
        self.rate = self.v.average_rate or self.v.guessed_rate
        self.it = self.c.decode(self.v)
        self.index = -1
        self.last = None

    def _reopen(self):
        self.c.close()
        self.c = av.open(self.path)
        self.v = self.c.streams.video[0]
        self.v.thread_type = 'AUTO'
        self.it = self.c.decode(self.v)
        self.index = -1
        self.last = None

    def _seek_to(self, target):
        if self.v.start_time is None or not self.rate or not self.c.duration:
            self._reopen()
            return
        pts = self.v.start_time + int(max(0, target) / (Fraction(self.rate) * self.v.time_base))
        try:
            self.c.seek(pts, stream=self.v, backward=True)
            self.it = self.c.decode(self.v)
            self.index = -1
            for fr in self.it:
                if fr.pts is None:
                    continue
                cur = round((fr.pts - self.v.start_time) * self.v.time_base * Fraction(self.rate))
                if cur == target:
                    self.index = cur
                    self.last = fr
                    return
                if cur > target:
                    break
        except Exception:
            pass
        self._reopen()

    def get(self, i):
        if i < 0:
            raise ValueError(f'补丁帧索引为负 F{i}')
        if i == self.index and self.last is not None:
            return self.last
        if i < self.index or (i - self.index > 24 and self.c.duration):
            self._seek_to(i)
            if self.index == i and self.last is not None:
                return self.last
        while self.index < i:
            self.last = next(self.it, None)
            if self.last is None:
                raise ValueError(f'补丁在 F{i} 提前结束，请重查对齐')
            self.index += 1
        return self.last

    def close(self):
        self.c.close()


def detect_face(image):
    if image is None or image.size == 0:
        raise ValueError('输入图像为空')
    ih, iw = image.shape[:2]
    found = []
    yunet_file = _locate_model_file(YUNET_MODEL_NAME)
    if hasattr(cv, 'FaceDetectorYN') and yunet_file.is_file():
        st = yunet_file.stat()
        raw = _load_verified_bytes(str(yunet_file), st.st_size, st.st_mtime_ns, YUNET_SHA256)
        bgr = cv.cvtColor(image, cv.COLOR_GRAY2BGR) if image.ndim == 2 else image[:, :, :3]
        max_dim = max(ih, iw)
        scale = 1280.0 / max_dim if max_dim > 1280 else 1.0
        if scale < 1.0:
            work = cv.resize(bgr, (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))),
                             interpolation=cv.INTER_AREA)
        else:
            work = np.ascontiguousarray(bgr)
        wh, ww = work.shape[:2]
        # Load ONNX from in-memory bytes buffer to avoid OpenCV Windows non-ASCII path failures.
        buf = np.frombuffer(raw, dtype=np.uint8)
        det = cv.FaceDetectorYN.create('onnx', buf, np.empty(0, dtype=np.uint8),
                                       (ww, wh), 0.6, 0.3, 5000)
        _, faces = det.detect(work)
        if faces is not None and len(faces) > 0:
            inv = 1.0 / scale
            for row in faces:
                bx = int(round(float(row[0]) * inv))
                by = int(round(float(row[1]) * inv))
                bw = int(round(float(row[2]) * inv))
                bh = int(round(float(row[3]) * inv))
                x0 = max(0, min(iw - 1, bx))
                y0 = max(0, min(ih - 1, by))
                x1 = max(x0 + 1, min(iw, bx + bw))
                y1 = max(y0 + 1, min(ih, by + bh))
                if x1 - x0 >= 12 and y1 - y0 >= 12:
                    found.append([x0, y0, x1 - x0, y1 - y0])
    elif hasattr(cv, 'CascadeClassifier'):
        file = _locate_model_file(HAAR_MODEL_NAME)
        st = file.stat()
        if sha(file, st.st_size, st.st_mtime_ns) != HAAR_SHA256:
            raise ValueError('人脸检测文件哈希不匹配')
        fs = cv.FileStorage(file.read_text(encoding='utf8'), cv.FILE_STORAGE_READ | cv.FILE_STORAGE_MEMORY)
        clf = cv.CascadeClassifier()
        if not clf.read(fs.getFirstTopLevelNode()):
            raise RuntimeError('人脸检测器无法加载')
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
        dets = clf.detectMultiScale(cv.equalizeHist(gray), scaleFactor=1.06, minNeighbors=6, minSize=(30, 30))
        found = np.asarray(dets).tolist() if len(dets) else []
    else:
        raise RuntimeError('当前平台缺少本地人脸检测后端（YuNet / CascadeClassifier）')
    if len(found) == 0:
        raise ValueError('检测到 0 张候选正脸，请缩小补丁或使用手工关键帧')
    if len(found) > 1:
        # Select primary subject face closest to ROI center & largest area (avoids background face crash)
        cx_i, cy_i = iw * 0.5, ih * 0.45
        def _score(box):
            bx, by, bw, bh = box
            dist = np.hypot((bx + bw * 0.5 - cx_i) / max(iw, 1.0), (by + bh * 0.5 - cy_i) / max(ih, 1.0))
            return (bw * bh) / (1.0 + 3.5 * dist * dist)
        found = [max(found, key=_score)]
    return found[0]


def place_roto(mask, roi, src_size, dst_size, box):
    if not roi:
        return mask
    mw, mh = src_size
    w, h = dst_size
    x, y, rw, rh = box
    a, b, u, v = roi
    scale_x = w * u / (mw * mask.shape[1])
    scale_y = h * v / (mh * mask.shape[0])
    M = np.float32([[scale_x, 0, a * w / mw - x + (scale_x - 1) / 2], [0, scale_y, b * h / mh - y + (scale_y - 1) / 2]])
    return cv.warpAffine(mask, M, (rw, rh), flags=cv.INTER_LINEAR)


def refine_masks(stack, anchors=()):
    # Only change isolated edge impulses when BOTH neighbours agree.
    out = stack.copy()
    for i in range(1, len(stack) - 1):
        if i in anchors:
            continue
        a, b, c = [m.astype(np.int16) for m in stack[i - 1:i + 2]]
        agree = (np.abs(a - c) < 12) & (np.abs(a - b) > 80)
        local = cv.morphologyEx(stack[i], cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ok = agree & (local > 80)
        if ok.sum() < .01 * b.size:
            out[i][ok] = ((a[ok] + c[ok]) // 2).astype(np.uint8)
    return out


def correct_face_registration(meta, master, patch, face, shift, offset, start, end, audit_limit=0.55):
    """Align the upper face independently of the body and lips. Reject weak matches."""
    cx, cy = face['cx0_hd'], face['cy0_hd']
    rx, ry = face['rx_hd'], face['ry_hd']
    anchors = []
    for i in range(start, end + 1):
        x, y = np.rint([cx, cy] + shift[i]).astype(int)
        x0, x1 = max(0, x - int(.67 * rx)), min(1920, x + int(.67 * rx))
        y0, y1 = max(0, y - int(.64 * ry)), min(1080, y + int(.08 * ry))
        if x1 - x0 < 16 or y1 - y0 < 12:
            continue
        sx, sy = int(.75 * rx), int(.5 * ry)
        mat = meta[i].copy()
        mat[:, 2] -= [x0 - sx, y0 - sy]
        p = cv.warpAffine(patch[i - offset], mat, (x1 - x0 + 2 * sx, y1 - y0 + 2 * sy))
        a = cv.cvtColor(master[i][y0:y1, x0:x1], cv.COLOR_BGR2GRAY)
        b = cv.cvtColor(p, cv.COLOR_BGR2GRAY)
        score = cv.matchTemplate(b, a, cv.TM_CCOEFF_NORMED)
        _, val, _, (u, v) = cv.minMaxLoc(score)
        if val >= audit_limit and 0 < u < 2 * sx and 0 < v < 2 * sy:
            anchors.append((i, sx - u, sy - v))
    if len(anchors) < .7 * (end - start + 1):
        raise ValueError('眼部对齐可信帧不足，已停止局部换嘴，请用手工配准')
    t, dx, dy = zip(*anchors)
    if max(np.diff([start, *t, end])) > 8:
        raise ValueError('眼部连续跟踪丢失，请缩短范围或手工配准')
    from scipy.ndimage import median_filter, gaussian_filter1d
    for axis, values in enumerate((dx, dy)):
        delta = np.interp(np.arange(start, end + 1), t, values)
        meta[start:end + 1, axis, 2] += gaussian_filter1d(median_filter(delta, 3), 1.2)


def lower_face_alpha(a, master, patch, dx, dy, ry, screen_color='none'):
    """Retain original handheld mic and verified studio screen where they meet the jaw,
    without punching holes in blue collars on non-blue scenes or slicing dark-skinned/bearded chins.
    """
    sc = str(screen_color or 'none').lower()
    for im in (master.astype(np.int16), patch.astype(np.int16)):
        b, g, r = cv.split(im)
        # Only protect studio backdrop pixels when the shot actually has a verified blue/green screen
        if sc == 'blue':
            scr = (b - r > 24) & (b - g > 12) & (b > 70)
            if scr.any():
                a *= 1. - cv.GaussianBlur(cv.dilate(scr.astype('float32'), np.ones((7, 7), np.uint8)), (0, 0), 2)
        elif sc == 'green':
            scr = (g - r > 24) & (g - b > 16) & (g > 70)
            if scr.any():
                a *= 1. - cv.GaussianBlur(cv.dilate(scr.astype('float32'), np.ones((7, 7), np.uint8)), (0, 0), 2)
        # Neutral low-saturation black handheld mic guard (excludes warm dark skin R-B > 18 & full-width dark collars)
        cmax = np.maximum(np.maximum(b, g), r)
        cmin = np.minimum(np.minimum(b, g), r)
        neutral_black = (cmax < 78) & ((cmax - cmin) < 22)
        dark = neutral_black & (np.abs(dx) < .58) & (dy > .52) & (dy < 1.17)
        count = dark.sum(1)
        jaw_span = max(12, int(1.16 * ry))
        rows = np.flatnonzero((count > max(5, int(.07 * ry))) & (count < int(.52 * jaw_span)))
        if len(rows) > 2:
            limit = dy[rows[0], 0]
            cut = np.clip((limit - dy - .025) / .17, 0, 1)
            a *= cut * cut * (3 - 2 * cut)
    return a
