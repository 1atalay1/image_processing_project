"""Batched GPU augmentation.

Input  : uint8 tensor (B,H,W,3) straight from the cache.
Output : float32 tensor (B,3,S,S) in [0,1]   (the model normalizes internally).

Modes
-----
``eval``       resample to the training resolution, nothing else (identical interpolation path as training).
``standard``   rotation / flips / zoom / shift + mild brightness-contrast-saturation jitter. Used for the baseline.
``smartphone`` per sample (probability ``p_smartphone``, default 0.7) a chain that imitates how a phone photo differs from a dermoscopic image:

   * dermoscope vignette removal  : the black surround of the dermoscope field (corners, and wide surrounds of small
     circular fields) is filled with skin colour
   * wider framing               : zoom-out (lesion smaller, surrounding skin visible, mirrored padding)
   * white-balance / colour cast, gamma, stronger exposure & saturation changes
   * uneven illumination (planar gradient) and specular glare
   * defocus blur, motion blur, resolution loss (down/up-sampling)
   * sensor noise (read + shot) and JPEG compression artifacts (8x8 DCT quantization, 4:2:0 chroma)

Every operation is applied per sample with its own probability, so a batch mixes clean and degraded images.

Padding: area outside the source image (zoom-out, rotation corners) is
   * ``smartphone``: filled with the image's own skin colour + low-frequency texture, seam feathered
   * ``standard`` with ``pad='zeros'``      : black (source domain: looks like a dermoscope vignette)
   * ``standard`` with ``pad='reflection'``: mirrored content (target-domain images, which must not get black corners;
                                             DANN uses it for both domains so that padding is never a domain cue)

Pixel-based parameters (blur sigma, motion length, ...) are specified for 224 px and scaled with ``out_size / 224``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _u(n, lo, hi, dev):
    return torch.rand(n, device=dev) * (hi - lo) + lo


def _b(n, p, dev):
    return torch.rand(n, device=dev) < p


def _v(t):  # (B,) -> (B,1,1,1)
    return t.view(-1, 1, 1, 1)


# ---------------------------------------------------------------------------------------
# JPEG approximation (differentiability not needed)
# ---------------------------------------------------------------------------------------
_Q_LUM = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
          14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
          49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_Q_CHR = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
          47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


def _dct_matrix(n: int = 8) -> torch.Tensor:
    k = torch.arange(n).float()[:, None]
    i = torch.arange(n).float()[None, :]
    m = torch.cos((2 * i + 1) * k * math.pi / (2 * n)) * math.sqrt(2.0 / n)
    m[0] = m[0] / math.sqrt(2.0)
    return m


def jpeg_approx(x: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Simulate JPEG compression on a batch. x (B,3,H,W) in [0,1], H and W multiples of 8; quality (B,) in [1,100]."""
    B, _, H, W = x.shape
    assert H % 8 == 0 and W % 8 == 0, "jpeg_approx needs sizes divisible by 8"
    dev = x.device
    D = _dct_matrix().to(dev)
    r, g, b = x[:, 0] * 255, x[:, 1] * 255, x[:, 2] * 255
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    # 4:2:0 chroma subsampling
    cb = F.interpolate(F.avg_pool2d(cb[:, None], 2), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    cr = F.interpolate(F.avg_pool2d(cr[:, None], 2), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    ycc = torch.stack([y - 128, cb, cr], 1)  # (B,3,H,W)
    blocks = ycc.reshape(B, 3, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5)  # (B,3,h,w,8,8)
    coef = D @ blocks @ D.T
    q = quality.clamp(1, 100)
    scale = torch.where(q < 50, 5000.0 / q, 200.0 - 2.0 * q) / 100.0
    table = torch.stack([torch.tensor(_Q_LUM), torch.tensor(_Q_CHR), torch.tensor(_Q_CHR)]).float().view(3, 8, 8).to(dev)
    Q = (table[None] * scale.view(B, 1, 1, 1) + 0.5).floor().clamp(1, 255)  # (B,3,8,8)
    Q = Q[:, :, None, None]
    coef = torch.round(coef / Q) * Q
    rec = D.T @ coef @ D
    ycc = rec.permute(0, 1, 2, 4, 3, 5).reshape(B, 3, H, W)
    y, cb, cr = ycc[:, 0] + 128, ycc[:, 1], ycc[:, 2]
    out = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1)
    return (out / 255.0).clamp(0, 1)


# ---------------------------------------------------------------------------------------
# Blur kernels
# ---------------------------------------------------------------------------------------
def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, ksize: int = 9) -> torch.Tensor:
    """Per-sample separable Gaussian blur. sigma (B,)."""
    B, C, H, W = x.shape
    r = ksize // 2
    t = torch.arange(-r, r + 1, device=x.device).float()
    k = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None].clamp(min=0.05) ** 2))
    k = k / k.sum(1, keepdim=True)  # (B,ksize)
    k = k.repeat_interleave(C, 0)   # (B*C,ksize)
    xx = F.pad(x.reshape(1, B * C, H, W), (r, r, r, r), mode="reflect")
    xx = F.conv2d(xx, k.view(B * C, 1, 1, ksize), groups=B * C)
    xx = F.conv2d(xx, k.view(B * C, 1, ksize, 1), groups=B * C)
    return xx.reshape(B, C, H, W)


def _motion_blur(x: torch.Tensor, length: torch.Tensor, angle: torch.Tensor, ksize: int = 11) -> torch.Tensor:
    """Per-sample linear motion blur. length (B,) in pixels, angle (B,) radians."""
    B, C, H, W = x.shape
    r = ksize // 2
    t = torch.arange(-r, r + 1, device=x.device).float()
    v, u = torch.meshgrid(t, t, indexing="ij")
    ca, sa = torch.cos(angle).view(B, 1, 1), torch.sin(angle).view(B, 1, 1)
    along = u[None] * ca + v[None] * sa
    perp = -u[None] * sa + v[None] * ca
    k = torch.exp(-(perp ** 2) / (2 * 0.5 ** 2)) * (along.abs() <= (length.view(B, 1, 1) / 2).clamp(min=0.5)).float()
    k = k / k.sum((1, 2), keepdim=True)
    k = k.repeat_interleave(C, 0)
    xx = F.pad(x.reshape(1, B * C, H, W), (r, r, r, r), mode="reflect")
    xx = F.conv2d(xx, k.view(B * C, 1, ksize, ksize), groups=B * C)
    return xx.reshape(B, C, H, W)


class GPUAugment(nn.Module):
    def __init__(self, out_size: int = 224, mode: str = "standard", pad: str = "zeros", p_smartphone: float = 0.7):
        super().__init__()
        assert mode in {"eval", "standard", "smartphone"} and pad in {"zeros", "reflection"}
        self.out_size = out_size
        self.mode = mode
        self.pad = pad
        self.p_smartphone = p_smartphone  # share of samples that get the smartphone chain; the rest stay 'standard'
        self.px = out_size / 224.0  # scale for pixel-based parameters

    # ----------------------------------------------------------------------- geometry
    def _grid(self, theta, B, dev):
        if theta is None:
            theta = torch.eye(2, 3, device=dev).unsqueeze(0).repeat(B, 1, 1)
        return F.affine_grid(theta, (B, 3, self.out_size, self.out_size), align_corners=False)

    def _resample(self, x: torch.Tensor, theta: torch.Tensor | None) -> torch.Tensor:
        grid = self._grid(theta, x.shape[0], x.device)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection" if self.pad == "reflection" else "zeros",
                             align_corners=False)

    def _resample_skin(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Resample; whatever falls outside the source image becomes skin-coloured, textured and feathered."""
        B, _, H, W = x.shape
        dev, S = x.device, self.out_size
        grid = self._grid(theta, B, dev)
        rgb = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        inside = F.grid_sample(torch.ones_like(x[:, :1]), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        skin = self._skin_color(x)
        k = max(3, S // 14)
        tex = F.interpolate(torch.randn(B, 3, k, k, device=dev) * 0.04, size=(S, S), mode="bicubic", align_corners=False)
        fill = (skin + tex + 0.012 * torch.randn(B, 3, S, S, device=dev)).clamp(0, 1)
        m = _gaussian_blur(inside, torch.full((B,), 1.5 * self.px, device=dev), ksize=2 * int(math.ceil(3 * 1.5 * self.px)) + 1)
        return rgb * m + fill * (1 - m)

    def _theta(self, B: int, dev, smartphone: bool) -> torch.Tensor:
        angle = _u(B, 0, 2 * math.pi, dev)
        flip = torch.where(_b(B, 0.5, dev), -1.0, 1.0)
        if smartphone:  # half of the samples zoom OUT (wider framing), half zoom in slightly
            zoom_out = _b(B, 0.5, dev)
            s = torch.where(zoom_out, _u(B, 1.0, 1.7, dev), _u(B, 0.75, 1.0, dev))
        else:
            s = _u(B, 0.8, 1.05, dev)
        t = _u(B * 2, -0.12, 0.12, dev).view(B, 2) * s.view(B, 1)
        c, sn = torch.cos(angle), torch.sin(angle)
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0] = s * c * flip
        theta[:, 0, 1] = -s * sn
        theta[:, 1, 0] = s * sn * flip
        theta[:, 1, 1] = s * c
        theta[:, :, 2] = t
        return theta

    # ----------------------------------------------------------------------- photometric helpers
    @staticmethod
    def _gray(x):
        return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])

    def _color_jitter(self, x, b_rng, c_rng, s_rng, p=1.0):
        B, dev = x.shape[0], x.device
        on = _v(_b(B, p, dev).float())
        br = 1 + on * (_v(_u(B, *b_rng, dev)) - 1)
        ct = 1 + on * (_v(_u(B, *c_rng, dev)) - 1)
        sa = 1 + on * (_v(_u(B, *s_rng, dev)) - 1)
        x = x * br
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * ct + m
        g = self._gray(x)
        x = g + (x - g) * sa
        return x.clamp(0, 1)

    # ----------------------------------------------------------------------- smartphone-specific ops
    @staticmethod
    def _skin_color(x, valid=None):
        """Per-image skin colour: mean of the non-dark pixels in the outer ring of the (valid part of the) image."""
        B, _, H, W = x.shape
        dev = x.device
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2)
        ring = ((r > 0.6) & (r < 0.98))[None, None] & (x.amax(1, keepdim=True) > 0.12)
        if valid is not None:
            ring = ring & valid
        ring = ring.float()
        w = ring.sum((2, 3), keepdim=True)
        base = (x * valid.float()).sum((2, 3), keepdim=True) / valid.float().sum((2, 3), keepdim=True).clamp(min=1) \
            if valid is not None else x.mean((2, 3), keepdim=True)
        return torch.where(w > 10, (x * ring).sum((2, 3), keepdim=True) / w.clamp(min=1), base)

    @staticmethod
    def _surround_mask(x, thr: float = 0.12, grid: int = 64, r_min: float = 0.45, soft_thr: float = 0.35):
        """(surround, editable): boolean (B,1,H,W) masks of the black dermoscope surround and of the pixels that
        filling it may change.

        Two rules are combined:

        * any near-black pixel close to the corners (r > 0.85);
        * if the surround clearly comes from a dermoscope (at least three of the four corners are dark), every
          near-black region *connected to the image border*, down to radius ``r_min``. This also removes the wide
          surround of small circular fields of view. The connectivity test (a flood fill from the border on a coarse
          grid) and the ``r_min`` limit protect dark lesions in the middle of the image. The dim, soft rim of the field
          of view (brightness below ``soft_thr``) is taken over only a few pixels deep.

        ``editable`` is r > ``r_min`` for dermoscope images and r > 0.85 otherwise, so nothing nearer the centre can
        ever be painted, not even by the soft transition.
        """
        B, _, H, W = x.shape
        dev = x.device
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2)[None, None]
        dark = x.amax(1, keepdim=True) < thr
        near_corner = dark & (r > 0.85)

        d = dark.float()
        ch, cw = max(2, H // 16), max(2, W // 16)
        corners = torch.stack([d[..., :ch, :cw].mean((1, 2, 3)), d[..., :ch, -cw:].mean((1, 2, 3)),
                               d[..., -ch:, :cw].mean((1, 2, 3)), d[..., -ch:, -cw:].mean((1, 2, 3))], 1)
        dermoscope = (corners > 0.5).sum(1) >= 3

        gh, gw = min(grid, H), min(grid, W)
        small = F.adaptive_avg_pool2d(d, (gh, gw)) > 0.5
        reach = torch.zeros_like(small)
        reach[..., 0, :] = reach[..., -1, :] = True
        reach[..., :, 0] = reach[..., :, -1] = True
        reach &= small
        for _ in range(max(gh, gw)):  # geodesic dilation: the surround is never further than this from the border
            reach = (F.max_pool2d(reach.float(), 3, 1, 1) > 0) & small
        k = max(1, math.ceil(max(H / gh, W / gw)))  # recover the rim pixels lost by the coarse grid
        up = F.interpolate(reach.float(), size=(H, W), mode="nearest")
        connected = (F.max_pool2d(up, 2 * k + 1, 1, k) > 0) & dark
        dermoscope = dermoscope.view(B, 1, 1, 1)
        editable = torch.where(dermoscope, r > r_min, r > 0.85)
        surround = near_corner | (connected & editable & dermoscope)
        # the field of view often fades out softly: also take dim pixels that touch the surround, a few pixels deep
        dim = (x.amax(1, keepdim=True) < soft_thr) & editable & dermoscope
        for _ in range(max(1, H // 20)):
            surround = surround | ((F.max_pool2d(surround.float(), 3, 1, 1) > 0) & dim)
        return surround, editable

    @staticmethod
    def _skin_next_to(x, region, grid: int = 64):
        """Skin colour just inside ``region`` (the surround); falls back to the outer-ring estimate."""
        H, W = x.shape[-2:]
        gh, gw = min(grid, H), min(grid, W)
        x_small = F.adaptive_avg_pool2d(x, (gh, gw))
        inside = F.adaptive_max_pool2d(region, (gh, gw)) > 0
        bw = max(1, gh // 10)
        band = (F.max_pool2d(inside.float(), 2 * bw + 1, 1, bw) > 0) & ~inside & (x_small.amax(1, keepdim=True) > 0.2)
        n = band.float().sum((2, 3), keepdim=True)
        near = (x_small * band).sum((2, 3), keepdim=True) / n.clamp(min=1)
        return torch.where(n > 10, near, GPUAugment._skin_color(x, valid=~(region > 0)))

    @staticmethod
    def _fill_border(x, p):
        """Replace the black dermoscope surround by textured skin colour with a soft transition."""
        B, _, H, W = x.shape
        dev = x.device
        surround, editable = GPUAugment._surround_mask(x)
        mask = surround & _v(_b(B, p, dev))
        grow = max(1, H // 64)
        region = F.max_pool2d(mask.float(), 2 * grow + 1, 1, grow)  # cover the half-dark, anti-aliased rim
        skin = GPUAugment._skin_next_to(x, region)
        k = max(3, H // 14)
        tex = F.interpolate(torch.randn(B, 3, k, k, device=dev) * 0.04, size=(H, W), mode="bicubic", align_corners=False)
        fill = (skin + tex + 0.012 * torch.randn_like(x)).clamp(0, 1)
        sigma = grow / 2
        soft = _gaussian_blur(region, torch.full((B,), sigma, device=dev), ksize=2 * int(math.ceil(2 * sigma)) + 1)
        soft = torch.maximum(soft * editable, mask.float())  # the surround itself is replaced completely
        return torch.where(soft > 0, x * (1 - soft) + fill * soft, x)

    def _smartphone_chain(self, x):
        B, _, H, W = x.shape
        dev = x.device
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")

        # white balance / colour cast (R, B gains differ most) and gamma
        wb = _b(B, 0.8, dev).float()
        gains = torch.stack([1 + wb * _u(B, -0.18, 0.18, dev), 1 + wb * _u(B, -0.06, 0.06, dev),
                             1 + wb * _u(B, -0.18, 0.18, dev)], 1).view(B, 3, 1, 1)
        x = (x * gains).clamp(0, 1)
        gam = torch.where(_b(B, 0.5, dev), _u(B, 0.7, 1.4, dev), torch.ones(B, device=dev))
        x = x.clamp(1e-4, 1) ** _v(gam)
        x = self._color_jitter(x, (0.7, 1.25), (0.75, 1.25), (0.65, 1.3), p=0.8)

        # uneven illumination: planar gradient
        phi = _u(B, 0, 2 * math.pi, dev)
        amp = torch.where(_b(B, 0.5, dev), _u(B, 0.1, 0.5, dev), torch.zeros(B, device=dev))
        ramp = 1 + _v(amp) * (_v(torch.cos(phi)) * xx[None, None] + _v(torch.sin(phi)) * yy[None, None])
        x = (x * ramp).clamp(0, 1)

        # specular glare: bright gaussian blob (white light)
        on = _b(B, 0.2, dev).float()
        cx, cy = _u(B, -0.6, 0.6, dev), _u(B, -0.6, 0.6, dev)
        sg = _u(B, 0.03, 0.15, dev)
        d2 = (xx[None, None] - _v(cx)) ** 2 + (yy[None, None] - _v(cy)) ** 2
        glare = _v(on * _u(B, 0.2, 0.7, dev)) * torch.exp(-d2 / (2 * _v(sg) ** 2))
        x = (x + glare).clamp(0, 1)

        # optics: defocus, motion blur, resolution loss (pixel sizes scale with out_size / 224)
        px = self.px
        sel = _b(B, 0.35, dev)
        if sel.any():
            ks = 2 * int(math.ceil(3 * 2.0 * px)) + 1
            x = torch.where(_v(sel), _gaussian_blur(x, _u(B, 0.4, 2.0, dev) * px, ksize=ks), x)
        sel = _b(B, 0.10, dev)
        if sel.any():
            ks = 2 * max(2, int(math.ceil(4.5 * px))) + 1
            x = torch.where(_v(sel), _motion_blur(x, _u(B, 3, 9, dev) * px, _u(B, 0, math.pi, dev), ksize=ks), x)
        sel = _b(B, 0.30, dev)
        if sel.any():
            f = float(torch.empty(1).uniform_(0.3, 0.75))
            lo = F.interpolate(x, scale_factor=f, mode="bilinear", antialias=True, align_corners=False)
            up = F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
            x = torch.where(_v(sel), up, x)

        # sensor noise (read + shot)
        on = _b(B, 0.5, dev).float()
        read = _v(on * _u(B, 0.005, 0.03, dev))
        shot = _v(on * _u(B, 0.0, 0.05, dev))
        x = (x + read * torch.randn_like(x) + shot * x.clamp(min=0).sqrt() * torch.randn_like(x)).clamp(0, 1)

        # JPEG artifacts
        sel = _b(B, 0.35, dev)
        if sel.any() and H % 8 == 0 and W % 8 == 0:
            x = torch.where(_v(sel), jpeg_approx(x, _u(B, 25, 90, dev)), x)
        return x.clamp(0, 1)

    # ----------------------------------------------------------------------- forward
    def _standard(self, x):
        B, dev = x.shape[0], x.device
        x = self._resample(x, self._theta(B, dev, False))
        return self._color_jitter(x, (0.85, 1.15), (0.85, 1.15), (0.85, 1.15)).clamp(0, 1)

    def _smartphone(self, x):
        B, dev = x.shape[0], x.device
        x = self._fill_border(x, 1.0)
        x = self._resample_skin(x, self._theta(B, dev, True))
        return self._smartphone_chain(x)

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
        if self.mode == "eval":
            return self._resample(x, None)
        if self.mode == "standard":
            return self._standard(x)
        # smartphone: per-sample mixture, so clean dermoscopic-style samples stay in the training distribution
        B = x.shape[0]
        sel = torch.rand(B, device=x.device) < self.p_smartphone
        out = torch.empty(B, 3, self.out_size, self.out_size, device=x.device)
        if sel.any():
            out[sel] = self._smartphone(x[sel])
        if (~sel).any():
            out[~sel] = self._standard(x[~sel])
        return out
