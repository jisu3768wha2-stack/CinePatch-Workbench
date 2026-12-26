"""FlowPatch v4 GPU-accelerated native 10-bit image operators + async encoder pipeline.

Preserves 100% backward compatibility with v3 (`upsample_10bit_2x`, `upload_star_ref`,
`apply_star_delta_10bit`, `AsyncPipeWriter`) while adding v4 native 10-bit BT.709 GPU
primitives:
- `yuv10_to_bgr_f32` & `bgr_f32_to_yuv10` (exact Rec.709 Limited 10-bit, ZERO 8-bit truncation!)
- `apply_delta_10bit_roi` (pure additive 10-bit delta: alpha==0 pixels stay 100% bit-identical!)
- `gaussian_blur_rep` & `fast_blur_rep` (replicate-padded blur: ZERO top/border dark vignette!)
- `smoothstep` & `msaa4x4_homography` (tight sigma=0.28 4x4 Gaussian MSAA for crisp 1:1 stars!)
"""
import hashlib
import os
import queue
import subprocess as sp
import sys
import threading

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def ensure_windowless_stdio():
    """Ensure sys.stdout and sys.stderr are valid writable streams under pythonw.exe / GUI threads."""
    if sys.stdout is None:
        try:
            sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.stderr is None:
        try:
            sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except Exception:
            pass


ensure_windowless_stdio()

import cv2 as cv
import numpy as np


def _detect_apple_silicon_info():
    """Query Apple Silicon chip brand (e.g. Apple M4 Pro) & unified memory GB on macOS."""
    brand = "Apple Silicon GPU (MPS)"
    mem_gb = 0.0
    if sys.platform == "darwin":
        try:
            b = sp.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], stderr=sp.DEVNULL, timeout=1.5).decode("utf-8", "replace").strip()
            if b:
                brand = f"{b} (Metal MPS)"
        except Exception:
            pass
        try:
            m = int(sp.check_output(["sysctl", "-n", "hw.memsize"], stderr=sp.DEVNULL, timeout=1.5).decode("utf-8", "replace").strip())
            mem_gb = round(m / (1024 ** 3), 1)
        except Exception:
            pass
    return brand, mem_gb


def _detect_cuda():
    pref = os.getenv("FLOWPATCH_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return False, "cpu", None, None
    try:
        import torch
        if pref in ("auto", "cuda") and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
            return True, "cuda", name, vram
        if pref in ("auto", "mps", "metal") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            name, mem_gb = _detect_apple_silicon_info()
            return True, "mps", name, mem_gb
    except Exception:
        pass
    return False, "cpu", None, None


class GpuOps:
    """Cross-platform CUDA (NVIDIA) + Metal MPS (Apple Silicon M1-M4) + CPU accelerator for native 10-bit 4K/8K ops."""

    def __init__(self):
        self.cuda, self.backend, self.gpu_name, self.vram_gb = _detect_cuda()
        self.mps = (self.backend == "mps")
        self.torch = None
        self.F = None
        self._kernels = {}
        self._grids = {}
        self._msaa_taps = {}
        self._cache_lock = threading.Lock()
        ensure_windowless_stdio()
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.device = torch.device(self.backend)

    def _gauss_1d(self, sigma, channels=3):
        key = (round(float(sigma), 3), channels)
        if key not in self._kernels:
            with self._cache_lock:
                if key not in self._kernels:
                    torch = self.torch
                    rad = max(1, int(round(max(float(sigma), 1e-3) * 3.0)))
                    x = torch.arange(-rad, rad + 1, device=self.device, dtype=torch.float32)
                    k = torch.exp(-0.5 * (x / max(float(sigma), 1e-3)) ** 2)
                    k = k / k.sum()
                    kx = k.view(1, 1, 1, -1).expand(channels, 1, 1, -1).contiguous()
                    ky = k.view(1, 1, -1, 1).expand(channels, 1, -1, 1).contiguous()
                    self._kernels[key] = (kx, ky, rad)
        return self._kernels[key]

    def gaussian_blur_t(self, t_nchw, sigma):
        """Separable GPU Gaussian blur (reflect pad, v3 compat)."""
        F = self.F
        c = t_nchw.shape[1]
        kx, ky, rad = self._gauss_1d(sigma, c)
        x = F.pad(t_nchw, (rad, rad, 0, 0), mode="reflect")
        x = F.conv2d(x, kx, groups=c)
        x = F.pad(x, (0, 0, rad, rad), mode="reflect")
        x = F.conv2d(x, ky, groups=c)
        return x

    def gaussian_blur_rep(self, t_nchw, sigma):
        """Separable GPU Gaussian blur with replicate border padding (ZERO edge dark artifacts!)."""
        F = self.F
        c = t_nchw.shape[1]
        kx, ky, rad = self._gauss_1d(sigma, c)
        x = F.pad(t_nchw, (rad, rad, 0, 0), mode="replicate")
        x = F.conv2d(x, kx, groups=c)
        x = F.pad(x, (0, 0, rad, rad), mode="replicate")
        x = F.conv2d(x, ky, groups=c)
        return x

    def fast_blur_rep(self, t_nchw, sigma, ds=4):
        """Downsampled replicate-padded Gaussian blur (~16x faster for large radii like sigma=48)."""
        F = self.F
        _, _, h, w = t_nchw.shape
        sm = F.interpolate(t_nchw, size=(max(4, h // ds), max(4, w // ds)), mode="area")
        bl = self.gaussian_blur_rep(sm, max(0.5, sigma / ds))
        return F.interpolate(bl, size=(h, w), mode="bilinear", align_corners=False)

    @staticmethod
    def smoothstep(x, e0, e1):
        denom = e1 - e0
        if isinstance(denom, (int, float)):
            if abs(denom) < 1e-6:
                denom = 1e-6 if denom >= 0 else -1e-6
        elif hasattr(denom, "abs"):
            denom = denom.clamp(min=1e-6) if float(denom.min().item()) >= 0 else denom
        t = ((x - e0) / denom).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def yuv10_to_bgr_f32(self, y_np, u_np, v_np, matrix=1, color_range=1):
        """Exact 10-bit YUV420 -> float32 BGR (1, 3, H, W) [0..255] on GPU/CPU.
        Supports BT.709 (matrix=1, default) and BT.601 (matrix=5/6), plus Limited/TV (range=1) and Full/PC (range=2).
        Also returns `(yt, uvt)` on device so additive delta write-back avoids re-uploading!
        """
        torch, F = self.torch, self.F
        h, w = y_np.shape
        yt = torch.from_numpy(np.ascontiguousarray(y_np).view(np.int16)).to(self.device, dtype=torch.float32)
        uvt = torch.stack([
            torch.from_numpy(np.ascontiguousarray(u_np).view(np.int16)),
            torch.from_numpy(np.ascontiguousarray(v_np).view(np.int16)),
        ], dim=0).to(self.device, dtype=torch.float32)[None]
        uv4 = F.interpolate(uvt, size=(h, w), mode="bilinear", align_corners=False)[0]

        if int(color_range or 1) == 2:
            yn = yt / 1023.0
            cb = (uv4[0] - 512.0) / 1023.0
            cr = (uv4[1] - 512.0) / 1023.0
        else:
            yn = (yt - 64.0) / 876.0
            cb = (uv4[0] - 512.0) / 896.0
            cr = (uv4[1] - 512.0) / 896.0

        if int(matrix or 1) in (5, 6):
            # Rec.601 (common in 8-bit AI video generator patches)
            b = ((yn + 1.7720 * cb) * 255.0).clamp_(0.0, 255.0)
            g = ((yn - 0.344136 * cb - 0.714136 * cr) * 255.0).clamp_(0.0, 255.0)
            r = ((yn + 1.4020 * cr) * 255.0).clamp_(0.0, 255.0)
        else:
            # Rec.709
            b = ((yn + 1.8556 * cb) * 255.0).clamp_(0.0, 255.0)
            g = ((yn - 0.18732427 * cb - 0.46812427 * cr) * 255.0).clamp_(0.0, 255.0)
            r = ((yn + 1.5748 * cr) * 255.0).clamp_(0.0, 255.0)
        return torch.stack([b, g, r], dim=0)[None], yt, uvt[0]

    def unsharp_mtf_gpu(self, bgr_t, scale_ratio=1.0, strength=None):
        """Ringing-free GPU optical MTF micro-sharpening for upscaled patches (>1.12x)."""
        if strength is None:
            if scale_ratio <= 1.12:
                return bgr_t
            strength = float(np.clip((scale_ratio - 1.10) * 0.42, 0.0, 0.42))
        if strength <= 1e-3:
            return bgr_t
        blur = self.gaussian_blur_rep(bgr_t, 1.15)
        hp = (bgr_t - blur).clamp_(-15.0, 15.0)
        return (bgr_t + float(strength) * hp).clamp_(0.0, 255.0)

    def apply_grain_gpu(self, bgr_t, sigma=0.30, seed=0):
        """Midtone-weighted matched cinema grain on GPU/CPU so upscaled AI patches blend with camera sensor texture."""
        if sigma <= 0.02:
            return bgr_t
        torch = self.torch
        _, _, h, w = bgr_t.shape
        gen_dev = "cuda" if self.backend == "cuda" else "cpu"
        gen = torch.Generator(device=gen_dev)
        gen.manual_seed(int(seed) & 0x7FFFFFFF)
        n = torch.randn((1, 1, h, w), generator=gen, device=gen_dev, dtype=torch.float32)
        if gen_dev != self.device.type:
            n = n.to(self.device)
        luma = (0.0722 * bgr_t[:, 0:1] + 0.7152 * bgr_t[:, 1:2] + 0.2126 * bgr_t[:, 2:3]) / 255.0
        w_mid = (4.0 * luma * (1.0 - luma)).clamp_(0.15, 1.0)
        noise = self.gaussian_blur_rep(n, 0.55) * (float(sigma) * 1.35) * w_mid
        return (bgr_t + noise).clamp_(0.0, 255.0)

    def laplacian_blend_gpu(self, bg_t, fg_t, alpha_t, levels=3):
        """Multi-band Laplacian pyramid blend on GPU/CPU (1,3,H,W) [0..255]:
        Separates low-frequency lighting transitions from crisp high-frequency hair/fabric edges.
        """
        F = self.F
        _, _, h, w = bg_t.shape
        max_lvl = max(1, min(int(levels), int(np.floor(np.log2(max(min(h, w), 16)))) - 3))
        gp_bg, gp_fg, gp_a = [bg_t], [fg_t], [alpha_t]
        for _ in range(max_lvl):
            nh, nw = max(4, gp_bg[-1].shape[2] // 2), max(4, gp_bg[-1].shape[3] // 2)
            gp_bg.append(F.interpolate(self.gaussian_blur_rep(gp_bg[-1], 1.0), size=(nh, nw), mode="bilinear", align_corners=False))
            gp_fg.append(F.interpolate(self.gaussian_blur_rep(gp_fg[-1], 1.0), size=(nh, nw), mode="bilinear", align_corners=False))
            gp_a.append(F.interpolate(self.gaussian_blur_rep(gp_a[-1], 1.0), size=(nh, nw), mode="bilinear", align_corners=False))

        out = gp_bg[-1] * (1.0 - gp_a[-1]) + gp_fg[-1] * gp_a[-1]
        for lvl in range(max_lvl - 1, -1, -1):
            th, tw = gp_bg[lvl].shape[2], gp_bg[lvl].shape[3]
            up_bg = F.interpolate(gp_bg[lvl + 1], size=(th, tw), mode="bilinear", align_corners=False)
            up_fg = F.interpolate(gp_fg[lvl + 1], size=(th, tw), mode="bilinear", align_corners=False)
            lap_bg = gp_bg[lvl] - up_bg
            lap_fg = gp_fg[lvl] - up_fg
            lap_blend = lap_bg * (1.0 - gp_a[lvl]) + lap_fg * gp_a[lvl]
            out = F.interpolate(out, size=(th, tw), mode="bilinear", align_corners=False) + lap_blend
        return out.clamp_(0.0, 255.0)

    def _box_mean_rep(self, x_nchw, r: int):
        """O(1) replicate-padded box mean filter on GPU/MPS/CPU."""
        if r <= 0:
            return x_nchw
        x_pad = self.F.pad(x_nchw, (r, r, r, r), mode="replicate")
        return self.F.avg_pool2d(x_pad, kernel_size=2 * r + 1, stride=1)

    def guided_filter_alpha_gpu(self, guide_bgr_t, alpha_t, radius: int = 6, eps: float = 1.5e-3):
        """Kaiming He O(1) Fast Guided Image Filter for hair-strand, glasses, and collar alpha refinement.
        Snaps transition-band alpha (0.01 < a < 0.99) to high-res RGB edges while preserving solid core & zero bg.
        """
        r = max(2, int(radius))
        I = (0.0722 * guide_bgr_t[:, 0:1] + 0.7152 * guide_bgr_t[:, 1:2] + 0.2126 * guide_bgr_t[:, 2:3]) / 255.0
        p = alpha_t.clamp(0.0, 1.0)

        mean_I = self._box_mean_rep(I, r)
        mean_p = self._box_mean_rep(p, r)
        corr_I = self._box_mean_rep(I * I, r)
        corr_Ip = self._box_mean_rep(I * p, r)

        var_I = (corr_I - mean_I * mean_I).clamp_(min=0.0)
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + float(eps))
        b = mean_p - a * mean_I

        q = (self._box_mean_rep(a, r) * I + self._box_mean_rep(b, r)).clamp_(0.0, 1.0)
        # Keep strict 1.0 interior core and strict 0.0 far background untouched; refine exclusively the transition band!
        band = ((p > 0.015) & (p < 0.975)).to(p.dtype)
        return (q * band + p * (1.0 - band)).clamp_(0.0, 1.0)

    def min_error_seam_feather_gpu(self, m_bgr_t, p_bgr_t, core_alpha_t, feather_px: float = 16.0, guided: bool = True):
        """Outward-pinned feathering + minimum-error obstacle dodging + fast guided hair/edge refinement:
          1. Pins core_alpha_t == 1.0 so hairlines/collars never ghost;
          2. Rapidly damps outer feather tail over high-error background obstacles (e.g. swaying plants);
          3. Applies Fast Guided Filter so transition edges hug real hair/fabric structure.
        """
        F = self.F
        f_px = max(2.0, float(feather_px))
        r_out = max(1, int(round(f_px * 0.50)))
        a_pad = F.max_pool2d(core_alpha_t, kernel_size=2 * r_out + 1, stride=1, padding=r_out)
        a_blur = self.gaussian_blur_rep(a_pad, max(2.0, f_px * 0.58))
        a_base = self.gaussian_blur_rep(self.torch.maximum(a_blur, core_alpha_t), 1.8).clamp_(0.0, 1.0)

        # Obstacle damping exclusively in the outer skirt (outside core_alpha_t)
        d_norm = self.torch.max(self.torch.abs(m_bgr_t - p_bgr_t), dim=1, keepdim=True)[0] / 255.0
        d_smooth = self.gaussian_blur_rep(d_norm, 2.5)
        outer_weight = 1.0 - self.smoothstep(core_alpha_t, 0.08, 0.55)
        obs_penalty = self.smoothstep(d_smooth, 0.14, 0.34) * outer_weight
        a_seam = (a_base * (1.0 - 0.72 * obs_penalty)).clamp_(0.0, 1.0)

        if guided:
            gf_rad = max(3, min(14, int(round(f_px * 0.38))))
            a_seam = self.guided_filter_alpha_gpu(p_bgr_t, a_seam, radius=gf_rad, eps=1.5e-3)
        return a_seam

    def warp_dis_flow_gpu(self, dis, a_bgr_t, b_bgr_t, t_fixed=None, m_bgr_t=None):
        """Fast low-res DIS flow estimation + native GPU bicubic symmetric bidirectional morph!
        Avoids copying full-res 4K/8K RGB tensors back and forth through CPU cv.remap.
        """
        torch, F = self.torch, self.F
        _, _, h, w = a_bgr_t.shape
        scale = min(0.5, 480.0 / max(w, h, 1))
        hw, hh = max(24, int(round(w * scale))), max(24, int(round(h * scale)))

        # Downsample luminance directly on GPU -> tiny (hh, hw) uint8 copy to CPU (~0.1 MB!)
        la = (0.114 * a_bgr_t[:, 0:1] + 0.587 * a_bgr_t[:, 1:2] + 0.299 * a_bgr_t[:, 2:3])
        lb = (0.114 * b_bgr_t[:, 0:1] + 0.587 * b_bgr_t[:, 1:2] + 0.299 * b_bgr_t[:, 2:3])
        ah = F.interpolate(la, size=(hh, hw), mode="area")[0, 0].clamp(0, 255).to(torch.uint8).cpu().numpy()
        bh = F.interpolate(lb, size=(hh, hw), mode="area")[0, 0].clamp(0, 255).to(torch.uint8).cpu().numpy()

        fab_s = dis.calc(ah, bh, None)
        fba_s = dis.calc(bh, ah, None)

        # Upload small 2-ch flow & upsample smoothly on GPU
        fab_t = torch.from_numpy(fab_s).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None]
        fba_t = torch.from_numpy(fba_s).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None]
        fab = self.gaussian_blur_rep(F.interpolate(fab_t, size=(h, w), mode="bilinear", align_corners=False), 1.8)
        fba = self.gaussian_blur_rep(F.interpolate(fba_t, size=(h, w), mode="bilinear", align_corners=False), 1.8)
        sx, sy = w / float(hw), h / float(hh)

        gx, gy = self._get_hw_grid(h, w)

        def morph_at(t_val):
            t_val = float(t_val)
            xa = ((gx - t_val * fab[0, 0] * sx + 0.5) * (2.0 / w) - 1.0)
            ya = ((gy - t_val * fab[0, 1] * sy + 0.5) * (2.0 / h) - 1.0)
            xb = ((gx - (1.0 - t_val) * fba[0, 0] * sx + 0.5) * (2.0 / w) - 1.0)
            yb = ((gy - (1.0 - t_val) * fba[0, 1] * sy + 0.5) * (2.0 / h) - 1.0)
            wa = F.grid_sample(a_bgr_t, torch.stack([xa, ya], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False)
            wb = F.grid_sample(b_bgr_t, torch.stack([xb, yb], dim=-1)[None], mode="bicubic", padding_mode="border", align_corners=False)
            return ((1.0 - t_val) * wa + t_val * wb).clamp_(0.0, 255.0)

        if t_fixed is not None or m_bgr_t is None:
            return morph_at(0.5 if t_fixed is None else t_fixed)

        y0 = int(h * 0.58)
        m_sub = m_bgr_t[:, :, y0:, :]
        m_zm = m_sub - m_sub.mean()
        best_err = 1e18
        best = None
        for tv in (0.45, 0.50, 0.55):
            cand = morph_at(tv)
            c_sub = cand[:, :, y0:, :]
            err = float(torch.mean(torch.abs((c_sub - c_sub.mean()) - m_zm)).item())
            if err < best_err:
                best_err = err
                best = cand
        return best

    def downscale_planes_10bit(self, pl, dst_w, dst_h):
        """Fast GPU/CPU 10-bit YUV420 planar downscale (e.g. 8K -> 4K proxy export)."""
        y, u, v = pl
        if (y.shape[1], y.shape[0]) == (dst_w, dst_h):
            return pl
        if not self.cuda:
            yd = np.clip(np.rint(cv.resize(y.astype(np.float32), (dst_w, dst_h), interpolation=cv.INTER_AREA)), 0, 1023).astype(np.uint16)
            ud = np.clip(np.rint(cv.resize(u.astype(np.float32), (dst_w // 2, dst_h // 2), interpolation=cv.INTER_AREA)), 0, 1023).astype(np.uint16)
            vd = np.clip(np.rint(cv.resize(v.astype(np.float32), (dst_w // 2, dst_h // 2), interpolation=cv.INTER_AREA)), 0, 1023).astype(np.uint16)
            return [yd, ud, vd]
        torch, F = self.torch, self.F
        with torch.inference_mode():
            yt = torch.from_numpy(np.ascontiguousarray(y).view(np.int16)).to(self.device, dtype=torch.float32)[None, None]
            uvt = torch.stack([
                torch.from_numpy(np.ascontiguousarray(u).view(np.int16)),
                torch.from_numpy(np.ascontiguousarray(v).view(np.int16)),
            ], dim=0).to(self.device, dtype=torch.float32)[None]
            yd = F.interpolate(yt, size=(dst_h, dst_w), mode="area")[0, 0].round().clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
            uvd = F.interpolate(uvt, size=(dst_h // 2, dst_w // 2), mode="area")[0].round().clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
            return [np.ascontiguousarray(yd), np.ascontiguousarray(uvd[0]), np.ascontiguousarray(uvd[1])]

    def bgr_f32_to_yuv10(self, bgr_t):
        """Exact Rec.709 Limited float32 BGR (1, 3, H, W) [0..255] -> 10-bit float (Y, U, V)."""
        F = self.F
        b = bgr_t[:, 0:1] / 255.0
        g = bgr_t[:, 1:2] / 255.0
        r = bgr_t[:, 2:3] / 255.0
        yn = 0.2126 * r + 0.7152 * g + 0.0722 * b
        cb = (b - yn) / 1.8556
        cr = (r - yn) / 1.5748
        y10 = (yn * 876.0 + 64.0).clamp_(64.0, 940.0)
        u10 = (cb * 896.0 + 512.0).clamp_(64.0, 960.0)
        v10 = (cr * 896.0 + 512.0).clamp_(64.0, 960.0)
        return y10, F.avg_pool2d(u10, 2, 2), F.avg_pool2d(v10, 2, 2)

    def apply_delta_10bit_roi(self, m_planes, roi_box, delta_bgr_t, yt, uvt):
        """Pure additive Rec.709 10-bit delta directly onto Master ROI planes.
        Where delta == 0 (outside matte), Master 10-bit pixels remain 100% BIT-IDENTICAL!
        """
        torch, F = self.torch, self.F
        x0, y0, w, h = roi_box
        db, dg, dr = delta_bgr_t[0, 0], delta_bgr_t[0, 1], delta_bgr_t[0, 2]
        dl = 0.0722 * db + 0.7152 * dg + 0.2126 * dr
        du_full = (db - dl) * (896.0 / (1.8556 * 255.0))
        dv_full = (dr - dl) * (896.0 / (1.5748 * 255.0))
        duv = F.avg_pool2d(torch.stack([du_full, dv_full], dim=0)[None], kernel_size=2, stride=2)[0]

        y_new = (yt + (dl * (876.0 / 255.0)).round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        u_new = (uvt[0] + duv[0].round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
        v_new = (uvt[1] + duv[1].round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)

        m_planes[0][y0:y0 + h, x0:x0 + w] = y_new
        m_planes[1][y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2] = u_new
        m_planes[2][y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2] = v_new

    def _get_hw_grid(self, h, w):
        key = (h, w)
        if key not in self._grids:
            with self._cache_lock:
                if key not in self._grids:
                    torch = self.torch
                    yy = torch.arange(h, device=self.device, dtype=torch.float32)
                    xx = torch.arange(w, device=self.device, dtype=torch.float32)
                    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
                    self._grids[key] = (gx, gy)
        return self._grids[key]

    def _get_msaa_taps(self, sigma=0.28):
        key = round(float(sigma), 3)
        if key not in self._msaa_taps:
            with self._cache_lock:
                if key not in self._msaa_taps:
                    offs = [-0.375, -0.125, 0.125, 0.375]
                    taps = []
                    wsum = 0.0
                    s_safe = max(float(sigma), 1e-3)
                    for oy in offs:
                        for ox in offs:
                            w = float(np.exp(-0.5 * (ox * ox + oy * oy) / (s_safe * s_safe)))
                            taps.append((ox, oy, w))
                            wsum += w
                    self._msaa_taps[key] = [(ox, oy, w / wsum) for (ox, oy, w) in taps]
        return self._msaa_taps[key]

    def msaa4x4_homography(self, plate_t, H_src_to_dst, out_h, out_w, sigma=0.28):
        """Tight 4x4 Gaussian MSAA projective warp on GPU (preserves crisp 1:1 hero stars, ZERO twinkle)."""
        torch, F = self.torch, self.F
        _, c, src_h, src_w = plate_t.shape
        gx, gy = self._get_hw_grid(out_h, out_w)
        taps = self._get_msaa_taps(sigma)
        H_mat = np.asarray(H_src_to_dst, dtype=np.float64)
        try:
            H_inv = np.linalg.inv(H_mat)
        except np.linalg.LinAlgError:
            H_inv = np.linalg.pinv(H_mat)
        if abs(float(H_inv[2, 2])) > 1e-12:
            H_inv = H_inv / H_inv[2, 2]
        h00, h01, h02 = float(H_inv[0, 0]), float(H_inv[0, 1]), float(H_inv[0, 2])
        h10, h11, h12 = float(H_inv[1, 0]), float(H_inv[1, 1]), float(H_inv[1, 2])
        h20, h21, h22 = float(H_inv[2, 0]), float(H_inv[2, 1]), float(H_inv[2, 2])

        acc = torch.zeros((1, c, out_h, out_w), device=self.device, dtype=torch.float32)
        for ox, oy, wt in taps:
            x = gx + ox
            y = gy + oy
            w = h20 * x + h21 * y + h22
            w = torch.where(w.abs() < 1e-6, torch.full_like(w, 1e-6), w)
            u = (h00 * x + h01 * y + h02) / w
            v = (h10 * x + h11 * y + h12) / w
            un = (u + 0.5) * (2.0 / src_w) - 1.0
            vn = (v + 0.5) * (2.0 / src_h) - 1.0
            samp = F.grid_sample(
                plate_t,
                torch.stack([un, vn], dim=-1)[None],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            acc.add_(samp, alpha=wt)
        return acc.clamp_(0.0, 1.0)

    def upsample_10bit_2x(self, pl, target_w=3840, target_h=2160):
        """Upsamples 10-bit YUV420 planes (e.g. 1080p -> 4K) on GPU if available."""
        y, u, v = pl
        if (y.shape[1], y.shape[0]) == (target_w, target_h):
            return [a.copy() for a in pl]
        if not self.cuda:
            y4 = np.clip(np.rint(cv.resize(y.astype(np.float32), (target_w, target_h), interpolation=cv.INTER_LANCZOS4)), 0, 1023).astype(np.uint16)
            u4 = np.clip(np.rint(cv.resize(u.astype(np.float32), (target_w // 2, target_h // 2), interpolation=cv.INTER_CUBIC)), 0, 1023).astype(np.uint16)
            v4 = np.clip(np.rint(cv.resize(v.astype(np.float32), (target_w // 2, target_h // 2), interpolation=cv.INTER_CUBIC)), 0, 1023).astype(np.uint16)
            return [y4, u4, v4]

        torch, F = self.torch, self.F
        with torch.inference_mode():
            yt = torch.from_numpy(y.astype(np.int32)).to(self.device, dtype=torch.float32)[None, None]
            uvt = torch.from_numpy(np.stack([u.astype(np.int32), v.astype(np.int32)], axis=0)).to(self.device, dtype=torch.float32)[None]
            y4 = F.interpolate(yt, size=(target_h, target_w), mode="bicubic", align_corners=False, antialias=False)
            uv4 = F.interpolate(uvt, size=(target_h // 2, target_w // 2), mode="bicubic", align_corners=False, antialias=False)
            y_out = y4[0, 0].round().clamp_(0, 1023).to(torch.int16).cpu().numpy().astype(np.uint16)
            uv_np = uv4[0].round().clamp_(0, 1023).to(torch.int16).cpu().numpy().astype(np.uint16)
            return [y_out, uv_np[0], uv_np[1]]

    def upload_star_ref(self, ref_star_rgb):
        """Uploads 4K float32 BGR star residual tensor (H, W, 3) once to VRAM (v3 compat)."""
        if not self.cuda:
            return ref_star_rgb
        torch = self.torch
        return torch.from_numpy(np.ascontiguousarray(ref_star_rgb)).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None].contiguous()

    def apply_star_delta_10bit(self, pl, ref_star_res, mat4k, gain=1.25, y_cut_start=1030.0, y_cut_end=1100.0):
        """Full-4K GPU star-delta overlay directly on 10-bit YUV420 planes (v3 delta mode compat)."""
        y, u, v = pl
        h, w = y.shape
        if not self.cuda:
            l = (y.astype(np.float32) - 64.0) * (255.0 / 876.0)
            u4 = cv.resize((u.astype(np.float32) - 512.0) * (255.0 / 448.0), (w, h), interpolation=cv.INTER_LINEAR)
            v4 = cv.resize((v.astype(np.float32) - 512.0) * (255.0 / 448.0), (w, h), interpolation=cv.INTER_LINEAR)
            bgr = np.clip(cv.merge((l + 0.9278 * u4, l - 0.09366 * u4 - 0.23406 * v4, l + 0.7874 * v4)), 0.0, 255.0)
            b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
            m = ((b - r > 50.0) & (b - g > 14.0) & (g > r + 12.0)).astype(np.uint8)
            m[int(y_cut_end) + 10:, :] = 0
            m = cv.erode(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))).astype(np.float32)
            yy = np.arange(h, dtype=np.float32)[:, None]
            t = np.clip((yy - y_cut_start) / (y_cut_end - y_cut_start), 0.0, 1.0)
            m *= (1.0 - t * t * (3.0 - 2.0 * t))
            m = cv.GaussianBlur(m, (0, 0), 3.0)
            warped = cv.warpAffine(ref_star_res, mat4k, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_CONSTANT)
            vid_star = np.maximum(0.0, bgr - cv.GaussianBlur(bgr, (0, 0), 8.0))
            delta = np.maximum(0.0, warped * gain - vid_star) * m[:, :, None]
            db, dg, dr = cv.split(delta)
            dl = 0.0722 * db + 0.7152 * dg + 0.2126 * dr
            du = cv.resize((db - dl) * (448.0 / (0.9278 * 255.0)), (w // 2, h // 2), interpolation=cv.INTER_AREA)
            dv = cv.resize((dr - dl) * (448.0 / (0.7874 * 255.0)), (w // 2, h // 2), interpolation=cv.INTER_AREA)
            y[:] = np.clip(y.astype(np.int32) + np.rint(dl * (876.0 / 255.0)).astype(np.int32), 0, 1023)
            u[:] = np.clip(u.astype(np.int32) + np.rint(du).astype(np.int32), 0, 1023)
            v[:] = np.clip(v.astype(np.int32) + np.rint(dv).astype(np.int32), 0, 1023)
            return

        torch, F = self.torch, self.F
        with torch.inference_mode():
            yt = torch.from_numpy(y.view(np.int16)).to(self.device, dtype=torch.float32)
            ut = torch.from_numpy(u.view(np.int16)).to(self.device, dtype=torch.float32)
            vt = torch.from_numpy(v.view(np.int16)).to(self.device, dtype=torch.float32)

            y_hi = min(h, ((int(y_cut_end) + 64) // 2) * 2)
            yt_top = yt[:y_hi]
            uv_top = torch.stack([ut[:y_hi // 2], vt[:y_hi // 2]], dim=0)[None]
            uv4 = F.interpolate(uv_top, size=(y_hi, w), mode="bilinear", align_corners=False)[0]
            l = (yt_top - 64.0) * (255.0 / 876.0)
            uf = (uv4[0] - 512.0) * (255.0 / 448.0)
            vf = (uv4[1] - 512.0) * (255.0 / 448.0)

            b = (l + 0.9278 * uf).clamp_(0.0, 255.0)
            g = (l - 0.09366 * uf - 0.23406 * vf).clamp_(0.0, 255.0)
            r = (l + 0.7874 * vf).clamp_(0.0, 255.0)
            bgr = torch.stack([b, g, r], dim=0)[None]

            mask = ((b - r > 50.0) & (b - g > 14.0) & (g > r + 12.0)).to(torch.float32)[None, None]
            mask = -F.max_pool2d(F.pad(-mask, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1)
            yy = torch.arange(y_hi, device=self.device, dtype=torch.float32).view(1, 1, y_hi, 1)
            t = ((yy - y_cut_start) / (y_cut_end - y_cut_start)).clamp_(0.0, 1.0)
            mask = mask * (1.0 - t * t * (3.0 - 2.0 * t))
            mask = self.gaussian_blur_rep(mask, 3.0)

            M_inv = cv.invertAffineTransform(np.asarray(mat4k, dtype=np.float64))
            gx = torch.arange(w, device=self.device, dtype=torch.float32)
            gy = torch.arange(y_hi, device=self.device, dtype=torch.float32)
            xs = (M_inv[0, 0] * gx[None, :] + M_inv[0, 1] * gy[:, None] + M_inv[0, 2] + 0.5) * (2.0 / w) - 1.0
            ys = (M_inv[1, 0] * gx[None, :] + M_inv[1, 1] * gy[:, None] + M_inv[1, 2] + 0.5) * (2.0 / h) - 1.0
            grid = torch.stack([xs, ys], dim=-1)[None]
            warped = F.grid_sample(ref_star_res, grid, mode="bicubic", padding_mode="zeros", align_corners=False).clamp_(min=0.0)

            vid_star = (bgr - self.gaussian_blur_rep(bgr, 8.0)).clamp_(min=0.0)
            delta = (warped * gain - vid_star).clamp_(min=0.0) * mask

            db, dg, dr = delta[0, 0], delta[0, 1], delta[0, 2]
            dl = 0.0722 * db + 0.7152 * dg + 0.2126 * dr
            du_full = (db - dl) * (448.0 / (0.9278 * 255.0))
            dv_full = (dr - dl) * (448.0 / (0.7874 * 255.0))
            duv = F.avg_pool2d(torch.stack([du_full, dv_full], dim=0)[None], kernel_size=2, stride=2)[0]

            y_new = (yt_top + (dl * (876.0 / 255.0)).round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
            u_new = (ut[:y_hi // 2] + duv[0].round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
            v_new = (vt[:y_hi // 2] + duv[1].round()).clamp_(0, 1023).to(torch.int16).cpu().numpy().view(np.uint16)
            y[:y_hi] = y_new
            u[:y_hi // 2] = u_new
            v[:y_hi // 2] = v_new

    # ==========================================================================
    # FlowPatch v8.0 Fused 4K/8K All-GPU Operators (CUDA / Apple MPS / CPU)
    # ==========================================================================
    def upscale_mtf_gpu(self, bgr_t, dst_h: int, dst_w: int, sharpen: float = 0.14):
        """Fast GPU bicubic upscale + ring-free optical MTF micro-sharpen (~1.2ms @ 4K on RTX)."""
        _, _, h, w = bgr_t.shape
        if (h, w) == (int(dst_h), int(dst_w)):
            up = bgr_t
        else:
            mode = "bicubic" if (dst_h > h or dst_w > w) else "area"
            kw = {"align_corners": False} if mode == "bicubic" else {}
            up = self.F.interpolate(bgr_t, size=(int(dst_h), int(dst_w)), mode=mode, **kw).clamp_(0.0, 255.0)
        if sharpen > 1e-4 and (dst_h > h or dst_w > w):
            blur = self.fast_blur_rep(up, 1.15, ds=2)
            up = (up + float(sharpen) * (up - blur)).clamp_(0.0, 255.0)
        return up

    def warp_affine_gpu(self, src_bgr_t, M_2x3, dst_h: int, dst_w: int, mode: str = "bicubic", padding_mode: str = "border"):
        """Warp (1, C, Hs, Ws) tensor on GPU given forward OpenCV 2x3 affine matrix M (src -> dst)."""
        torch, F = self.torch, self.F
        _, _, hs, ws = src_bgr_t.shape
        M_inv = cv.invertAffineTransform(np.asarray(M_2x3, dtype=np.float64))
        gx, gy = self._get_hw_grid(int(dst_h), int(dst_w))
        xs = (float(M_inv[0, 0]) * gx + float(M_inv[0, 1]) * gy + float(M_inv[0, 2]) + 0.5) * (2.0 / float(ws)) - 1.0
        ys = (float(M_inv[1, 0]) * gx + float(M_inv[1, 1]) * gy + float(M_inv[1, 2]) + 0.5) * (2.0 / float(hs)) - 1.0
        grid = torch.stack([xs, ys], dim=-1)[None]
        return F.grid_sample(src_bgr_t, grid, mode=mode, padding_mode=padding_mode, align_corners=False)

    def harmonize_skin_lab_gpu(self, patch_bgr_t, dL: float, da: float, db: float, strength: float = 0.86):
        """Exact CIE-Lab skin-exclusive color harmonization on GPU (1, 3, H, W) BGR [0..255].
        Matches AI patch face/neck warmth & luminance to Master without touching eyes, teeth, hair, collar, or clothes!
        """
        if abs(dL) < 0.15 and abs(da) < 0.15 and abs(db) < 0.15:
            return patch_bgr_t
        torch = self.torch
        # 1. BGR [0..255] -> Linear sRGB [0..1]
        srgb = (patch_bgr_t / 255.0).clamp(0.0, 1.0)
        lin = torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055).clamp(min=1e-7) ** 2.4)
        b_l, g_l, r_l = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]

        # 2. Linear RGB -> D65 XYZ normalized by D65 white point (0.95047, 1.0, 1.08883)
        x = (0.4124564 * r_l + 0.3575761 * g_l + 0.1804375 * b_l) / 0.95047
        y = (0.2126729 * r_l + 0.7151522 * g_l + 0.0721750 * b_l)
        z = (0.0193339 * r_l + 0.1191920 * g_l + 0.9503041 * b_l) / 1.08883

        eps = 216.0 / 24389.0
        kappa = 24389.0 / 27.0
        fx = torch.where(x > eps, x.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * x + 16.0) / 116.0)
        fy = torch.where(y > eps, y.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * y + 16.0) / 116.0)
        fz = torch.where(z > eps, z.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * z + 16.0) / 116.0)

        # OpenCV 8-bit Lab scale: L_cv in [0..255] (= L* * 2.55), a_cv = a* + 128, b_cv = b* + 128
        L_cv = (116.0 * fy - 16.0) * 2.55
        a_cv = 500.0 * (fx - fy) + 128.0
        b_cv = 200.0 * (fy - fz) + 128.0

        # 3. Soft continuous skin-likelihood mask (zero bleed on hair/mic L<52, teeth/sweater L>195, blue collar b<129)
        w_a = self.smoothstep(a_cv, 129.0, 136.0)
        w_b = self.smoothstep(b_cv, 129.0, 136.0)
        w_L_lo = self.smoothstep(L_cv, 52.0, 92.0)
        w_L_hi = 1.0 - self.smoothstep(L_cv, 195.0, 222.0)
        w_not_sw = 1.0 - self.smoothstep(L_cv, 175.0, 196.0) * (1.0 - self.smoothstep(a_cv, 133.0, 141.0))
        w_skin = self.gaussian_blur_rep(w_a * w_b * w_L_lo * w_L_hi * w_not_sw, 2.0)

        hi_roll = 1.0 - 0.45 * self.smoothstep(L_cv, 165.0, 215.0)
        L_new = (L_cv + w_skin * (float(dL) * strength) * hi_roll).clamp(0.0, 255.0)
        a_new = (a_cv + w_skin * (float(da) * strength)).clamp(1.0, 254.0)
        b_new = (b_cv + w_skin * (float(db) * strength)).clamp(1.0, 254.0)

        # 4. Inverse CIE-Lab -> Linear RGB -> sRGB BGR [0..255]
        fy_n = ((L_new / 2.55) + 16.0) / 116.0
        fx_n = fy_n + (a_new - 128.0) / 500.0
        fz_n = fy_n - (b_new - 128.0) / 200.0

        cbrt_eps = eps ** (1.0 / 3.0)
        xn = torch.where(fx_n > cbrt_eps, fx_n ** 3, (116.0 * fx_n - 16.0) / kappa).clamp(min=0.0) * 0.95047
        yn = torch.where(fy_n > cbrt_eps, fy_n ** 3, (116.0 * fy_n - 16.0) / kappa).clamp(min=0.0)
        zn = torch.where(fz_n > cbrt_eps, fz_n ** 3, (116.0 * fz_n - 16.0) / kappa).clamp(min=0.0) * 1.08883

        rl_n = (3.2404542 * xn - 1.5371385 * yn - 0.4985314 * zn).clamp(0.0, 1.0)
        gl_n = (-0.9692660 * xn + 1.8760108 * yn + 0.0415560 * zn).clamp(0.0, 1.0)
        bl_n = (0.0556434 * xn - 0.2040259 * yn + 1.0572252 * zn).clamp(0.0, 1.0)

        lin_out = torch.cat([bl_n, gl_n, rl_n], dim=1)
        srgb_out = torch.where(lin_out <= 0.0031308, lin_out * 12.92, 1.055 * (lin_out.clamp(min=1e-7) ** (1.0 / 2.4)) - 0.055)
        return (srgb_out * 255.0).clamp_(0.0, 255.0)

    def optical_screen_composite_gpu(
        self,
        stage_a_t,
        star_t,
        core_small_t,
        outer_small_t,
        led_line_scaled,
        screen_color: str = "blue",
        grain_sigma: float = 0.20,
        seed: int = 20261210,
        roto_override_t=None,
    ):
        """Fused full-resolution 4K/8K Linear Optical Blue/Green Chroma Keyer + Loose SAM2 Core + Bezel Light Match.
        Zero subtractive unmixing -> zero black specks; full-res linear chroma ratio -> zero temporal arm/sleeve flicker!
        """
        torch, F = self.torch, self.F
        _, _, h, w = stage_a_t.shape
        gx, gy = self._get_hw_grid(h, w)

        # 1. Exact tilted bezel mask (if led_line_scaled provided; otherwise full canvas)
        if led_line_scaled is not None:
            ay, by_s, ax, bx_s, f_lo, f_hi = [float(v) for v in led_line_scaled]
            d_floor = (ay * gx + by_s) - gy
            d_pillar = (ax * gy + bx_s) - gx
            led_mask = (self.smoothstep(d_floor, f_lo, f_hi) * self.smoothstep(d_pillar, f_lo, f_hi))[None, None]
        else:
            d_floor = d_pillar = None
            led_mask = torch.ones((1, 1, h, w), device=self.device, dtype=torch.float32)

        # 2. Upsample loose SAM2 interior protection core & outer garbage matte smoothly on GPU
        core_fg = F.interpolate(core_small_t, size=(h, w), mode="bilinear", align_corners=False)
        outer_allow = F.interpolate(outer_small_t, size=(h, w), mode="bilinear", align_corners=False)

        # 3. Clean smooth local backdrop color B_old estimated at 270x480 directly on GPU (~0.15ms!)
        sa_q = F.interpolate(stage_a_t, size=(270, 480), mode="area")
        out_q = F.interpolate(outer_small_t, size=(270, 480), mode="area")
        led_q = F.interpolate(led_mask, size=(270, 480), mode="area")
        cw_q = ((led_q > 0.85) & (out_q < 0.05)).to(torch.float32)
        num_q = self.gaussian_blur_rep(sa_q * cw_q, 11.0)
        den_q = self.gaussian_blur_rep(cw_q, 11.0) + 1e-5
        bo_q = num_q / den_q
        b_old = F.interpolate(bo_q, size=(h, w), mode="bicubic", align_corners=False)

        # 4. Full-res linear optical chroma ratio (invariant to white stars/highlights!)
        if screen_color == "green":
            ch_sky = (b_old[:, 1:2] - torch.maximum(b_old[:, 0:1], b_old[:, 2:3])).clamp(min=45.0)
            ch_pix = stage_a_t[:, 1:2] - torch.maximum(stage_a_t[:, 0:1], stage_a_t[:, 2:3])
            k_scr = ch_pix / ch_sky
            b_ratio = stage_a_t[:, 1:2] / b_old[:, 1:2].clamp(min=45.0)
        else:
            ch_sky = (b_old[:, 0:1] - b_old[:, 2:3]).clamp(min=58.0)
            ch_pix = stage_a_t[:, 0:1] - stage_a_t[:, 2:3]
            k_scr = ch_pix / ch_sky
            b_ratio = stage_a_t[:, 0:1] / b_old[:, 0:1].clamp(min=52.0)

        fg_chroma = 1.0 - self.smoothstep(k_scr, 0.56, 0.90)
        is_upper = self.smoothstep((0.36 * h) - gy, 0.0, 0.055 * h)[None, None]
        fg_dark_hair = (1.0 - self.smoothstep(b_ratio, 0.55, 0.88)) * is_upper
        fg_opt = torch.maximum(fg_chroma, fg_dark_hair)

        fg_alpha = torch.maximum(core_fg, fg_opt * outer_allow).clamp_(0.0, 1.0)
        if roto_override_t is not None:
            # roto_override_t is (1, 1, H, W) signed delta [-1..+1] from user brush/eraser/boxes!
            fg_alpha = (fg_alpha + roto_override_t).clamp_(0.0, 1.0)

        # 5. Subtle outer-border stage-light low-frequency match + matched grain on new backdrop
        bg_f = star_t
        if d_floor is not None:
            sc_h = h / 1080.0
            bw = (1.0 - self.smoothstep(d_floor, 4.0 * sc_h, 52.0 * sc_h) * self.smoothstep(d_pillar, 4.0 * sc_h, 48.0 * sc_h))[None, None]
            bw = bw * (led_mask > 0.01).to(torch.float32)
            st_q = F.interpolate(bg_f, size=(270, 480), mode="area")
            lf_d_q = self.gaussian_blur_rep(bo_q - st_q, 7.5).clamp_(-18.0, 18.0)
            lf_d = F.interpolate(lf_d_q, size=(h, w), mode="bicubic", align_corners=False)
            bg_f = (bg_f + lf_d * (bw * 0.85)).clamp_(0.0, 255.0)

        bg_f = self.apply_grain_gpu(bg_f, sigma=grain_sigma, seed=seed)
        star_w = led_mask * (1.0 - fg_alpha)
        comp_t = (stage_a_t * (1.0 - star_w) + bg_f * star_w).clamp_(0.0, 255.0)
        return comp_t, fg_alpha


class AsyncPipeWriter:
    """Overlaps SHA-256 raw pixel hashing & FFV1 stdin writing on a dedicated background thread (v3 compat)."""

    def __init__(self, encoder, log_path, max_queue=4):
        self.encoder = encoder
        self.log_path = log_path
        self.q = queue.Queue(maxsize=max_queue)
        self.digest = hashlib.sha256()
        self.count = 0
        self.err = None
        self._aborted = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while not self._aborted:
                item = self.q.get()
                if item is None or self._aborted:
                    break
                for a in item:
                    if self._aborted:
                        break
                    self.digest.update(a)
                    self.encoder.stdin.write(memoryview(a).cast("B"))
                self.count += 1
        except BrokenPipeError:
            try:
                self.err = ValueError(self.log_path.read_text("utf8", errors="replace"))
            except Exception as e:
                self.err = e
        except Exception as e:
            self.err = e

    def write(self, planes_list):
        arrs = [a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a) for a in planes_list]
        while True:
            if self._aborted:
                raise InterruptedError("写入管道已中止。")
            if self.err is not None:
                raise self.err
            try:
                self.q.put(arrs, timeout=0.2)
                break
            except queue.Full:
                continue

    def abort(self):
        self._aborted = True
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except Exception:
            pass
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
        try:
            self.encoder.stdin.close()
        except Exception:
            pass
        try:
            if self.encoder.poll() is None:
                self.encoder.kill()
                self.encoder.wait(timeout=3.0)
        except Exception:
            pass
        self._thread.join(timeout=2.0)

    def finish(self):
        self.q.put(None)
        self._thread.join()
        if self.err is not None:
            raise self.err
        try:
            self.encoder.stdin.close()
        except Exception:
            pass
        if self.encoder.wait():
            raise ValueError(self.log_path.read_text("utf8", errors="replace"))
        return self.count, self.digest.hexdigest()
