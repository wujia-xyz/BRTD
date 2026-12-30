"""Weighted damped fitting and bounded residual transport.

All image tensors have shape [batch, channels, height, width] and use
(HU + 1000) / 2500. The adaptive radius and the step norm are in HU.
The linear operator must expose a forward map f and its matched transpose t.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

AIR = 24.0 / 2500.0
BASE_RADIUS = 8.323652031716755
KAPPA = 0.07861858980542182
PEAK = 2.080037538618823
GAIN = 6.648205370153282
D = 9600.0
J = 24


def smooth(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def dot(x, y):
    return (x * y).sum((-3, -2, -1), keepdim=True)


def norm(x):
    return dot(x, x).clamp_min(0).sqrt()


def rms(x):
    return norm(x) / math.sqrt(math.prod(x.shape[1:]))


def solve(op, rhs, d, j=J, cov=None):
    """Apply C A^T (A C A^T + d I)^(-1) to rhs using j data-space CG steps.

    C defaults to the identity. The weighted update uses C(x) = W * x.
    A zero residual is a fixed point, including at the start of a solve.
    """
    if j < 1 or d <= 0:
        raise ValueError("Use a positive damping and at least one CG step.")

    def apply(v):
        z = op.t(v)
        return z if cov is None else cov(z)

    r = rhs
    p = r
    v = torch.zeros_like(r)
    old = dot(r, r)
    threshold = old * 1e-14
    for _ in range(j):
        w = op.f(apply(p)) + d * p
        step = old / dot(p, w).clamp_min(1.0e-25)
        step = torch.where(old > threshold, step, torch.zeros_like(step))
        v = v + step * p
        r = r - step * w
        new = dot(r, r)
        p = r + p * (new / old.clamp_min(1.0e-25))
        old = new
    return apply(v)


def image_features(net, a, b, ge):
    # 'net' contains the original initializer, filtered backprojection and four estimates.
    u, bf, h1, h2, h3, h = net.split(1, dim=1)
    s = (h - 0.4) * 5.0

    def detail(x, k):
        return (x - smooth(x, k)) * 25.0

    x = torch.cat(
        [
            s,
            s * 3.0,
            (a - h) * 25.0,
            (u - a) * 100.0,
            (h3 - h) * 50.0,
            (h1 - h) * 25.0,
            (bf - h) * 6.25,
            (b - h) * 2.5,
            detail(h, 3),
            detail(h, 9),
            detail(a, 3),
            detail(a, 9),
            detail(bf, 5) * 0.25,
            (h2 - h) * 50.0,
            (u - h) * 12.5,
            torch.full_like(a, float(ge)),
        ],
        1,
    )
    return x.clamp(-8, 8)


def blur_sino(r, k):
    return F.avg_pool2d(r, (1, k), 1, (0, k // 2), count_include_pad=False)


def detector_features(z):
    op = z["fit"]["op"]
    h = z["h"]
    u = z["u"]
    y = z["y"]
    r = y - op.f(h)
    q = op.t(torch.ones_like(r)).clamp_min(6.0)
    low = blur_sino(r, 17)
    mid = blur_sino(r, 5)
    broad = blur_sino(r, 51)
    r0 = y - op.f(u)
    aa = op.t(blur_sino(r0, 5) - blur_sino(r0, 17)) / q
    fast = op.t(r - mid) / q
    slow = op.t(mid - low) / q
    far = op.t(low - broad) / q
    # Saturating, detector-centered consistency readout. Scale is local in detector space.
    rem = r - low
    spread = blur_sino(rem.square(), 31).clamp_min(0.25).sqrt()
    coherent = op.t((rem / spread).clamp(-2.5, 2.5)) / q
    noise = op.t(spread) / q
    air = op.t((y < 8).float()) / q
    intensity = op.t((y / 175.0).square()) / q
    x = torch.cat([fast, slow, far, aa, coherent, noise, air, intensity], 1)
    scale = h.new_tensor([5.0, 5.0, 5.0, 5.0, 5.0, 0.75, 1.0, 1.0]).view(1, 8, 1, 1)
    return (x * scale).clamp(-8, 8)


class LocalCorrection(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        self.stem = nn.Sequential(nn.Conv2d(24, width, 3, 1, 1), nn.SiLU(inplace=True))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, 3, 1, d, dilation=d),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(width, width, 3, 1, 1),
                )
                for d in (1, 2, 4, 2, 1)
            ]
        )
        self.last = nn.Sequential(nn.SiLU(inplace=False), nn.Conv2d(width, 1, 3, 1, 1))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, x):
        q = self.stem(x)
        for b in self.blocks:
            q = q + b(q)
        return self.last(q).float()


def spatial_features(z):
    """Build W from the initializer, anchor, FBP pair and detector layout only."""
    a = z["a"]
    u = z["u"]
    b = z["b"]
    bf = z["net"][:, 1:2]
    # No generated estimate, population label, ROI, exposure tag or unseen ray enters this map.
    da = (a - u) * 250.0
    res = (bf - u) * 5.0
    detail = (u - smooth(u, 5)) * 25.0

    def root(x, k):
        return (smooth(x.square(), k) + 1.0e-8).sqrt()

    return torch.cat(
        [
            (a - 0.4) * 5.0,
            (a - 0.4) * 15.0,
            (smooth(a, 5) - 0.4) * 8.0,
            da,
            da * 5.0,
            smooth(da, 7) * 3.0,
            root(da, 15) * 2.0,
            res,
            (b - u) * 2.5,
            root(res, 17),
            (a - smooth(a, 3)) * 25.0,
            detail,
            (smooth(u, 5) - smooth(u, 15)) * 25.0,
            root(detail, 9),
            (bf - smooth(bf, 5)) * 5.0,
            torch.full_like(a, float(z["ge"])),
        ],
        1,
    ).clamp(-7.0, 7.0)


class SpatialWeights(nn.Module):
    def __init__(self, width=24, floor=0.08):
        super().__init__()
        self.width = width
        self.floor = floor
        net = []
        for i, d in enumerate((1, 1, 2, 3, 1)):
            net.extend([nn.Conv2d(width if i else 16, width, 3, dilation=d, padding=d), nn.SiLU()])
        net += [nn.Conv2d(width, 1, 3, padding=1)]
        self.net = nn.Sequential(*net)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, f):
        raw = self.net(f.contiguous(memory_format=torch.channels_last)).float()
        return self.floor + (1.0 - self.floor) * torch.sigmoid(raw)


def support(z):
    if "fan_taper" in z:
        return z["fan_taper"]
    op = z["fit"]["op"]
    src, dst, du = op.params
    rlim = src * math.sin(math.atan(0.5 * du * op.m / (src + dst)))
    d = torch.arange(512, device=z["u"].device) - 255.5
    r = (d[:, None].square() + d[None, :].square()).sqrt().view(1, 1, 512, 512)
    win = ((1.0 - r / rlim) / 0.20).clamp(0.0, 1.0)
    taper = win.square() * (3.0 - 2 * win)
    z["fan_taper"] = taper
    return taper


def neighborhood_contrast(a):
    def shells(k):
        diag = round(0.7071 * k)
        dirs = ((k, 0), (0, k), (diag, diag), (diag, -diag))
        h = smooth(a, 3)
        neighbors = []
        for u, v in dirs:
            for sign in (1, -1):
                neighbors.append(torch.roll(h, (sign * u, sign * v), (-2, -1)))
        ring = torch.stack(neighbors, 0).sort(0).values
        # At least five of eight less dense samples. No maxima over arbitrary patches.
        bg = ring[4]
        contrast = ((h - bg) * 2500.0 / 200.0).clamp(0.0, 1.0)
        surrounds = ((0.27 - bg) / 0.1).clamp(0.0, 1.0)
        return contrast * surrounds

    return shells(5), shells(9)


def refine_prediction(z, model):
    """All spatial decisions are functions of the inputs, with no marked locations."""

    def sat(x):
        return x.clamp(0.0, 1.0)

    def valid(x):
        return (x + AIR).clamp(-1.0, 1.0) - AIR

    def band(x, n):
        return (smooth(x, 3) - smooth(x, n)) * 2500.0

    a = z["a"]
    f = support(z)
    image = image_features(z["net"], a, z["b"], z["ge"])
    inp = torch.cat((image, detector_features(z)), 1).contiguous(memory_format=torch.channels_last)
    # Correction in 100-HU units, a 250-HU cap and a smooth fan taper.
    h = valid(z["h"] + f * (2.5 * torch.tanh(model(inp) * 0.4)) / 25.0)
    # A shared positive contrast and the fifth value among eight neighbors.
    loc = torch.maximum(*neighborhood_contrast(a))
    ca, ch = band(a, 15), band(h, 15)
    common = torch.minimum(ca, ch).relu()
    same = sat(common / 120.0)
    frac = sat((smooth(sat((0.27 - a) / 0.12), 19) - 0.4) / 0.35)
    keep = sat((torch.maximum(ca, ch) - 20.0) / 120.0)
    partial = sat((-2500.0 * (torch.minimum(smooth(a, 3), smooth(h, 3)) - 0.4)) / 300.0)
    limit = sat((720.0 - common) / 360.0)
    lost = (2500.0 * smooth(a - h, 3)).relu()
    g = loc * same
    delta = frac * (0.20 * partial * limit * common * same + (ca - ch) * keep)
    delta = (
        delta + g * (lost - delta).relu() + 0.28 * g * partial * (ca - ch).abs().clamp_max(140.0)
    )
    b = valid(h + f * 160.0 * torch.tanh(delta / 160.0) / 2500.0)
    # Positive part of minmod across two scales and images. The last term
    # cannot increase an already larger peak in b.
    d = torch.minimum(torch.minimum(band(a, 7), band(b, 7)), torch.minimum(ca, band(b, 15))).relu()
    e = band(a - z["u"], 7)
    steady = sat(e / (smooth(e.square(), 15) + 1.0e-9).sqrt())
    env = loc * sat((0.424 - smooth(b, 3)) * 12.5) * steady

    def mx(v):
        return F.max_pool2d(v, 7, 1, 3)

    limit = (torch.minimum(mx(a), mx(b)) - b).relu()
    return valid(b + f * env * torch.minimum((0.5 * d).clamp_max(100.0) / 2500.0, limit))


def update(op, u, a, h, W, rad, d=D, j=J):
    """Take the squared radial step and expose all quantities for matched controls.

    weight is the scalar g squared. W is the positive, spatially varying map.
    energy and work agree in exact arithmetic. Keeping the larger value
    accounts for the finite iteration budget when computing s.
    """
    v = h - u
    t = W * v
    z = t - solve(op, op.f(t), d, j, cov=lambda x: W * x)
    k = 2500.0**2 / z[0].numel()
    az = op.f(z)
    energy = (dot(z, z / W) + dot(az, az / d)) * k
    work = dot(v, z) * k
    s = torch.maximum(energy, work).clamp_min(1.0e-16).sqrt()
    g = (rad / s).clamp_max(1.0)
    return dict(
        x=a + g.square() * z,
        a=a,
        h=h,
        z=z,
        W=W,
        s=s,
        radius=rad,
        weight=g.square(),
        energy=energy,
        work=work,
    )


@torch.no_grad()
def evaluate(op, y, raw_fbp, network, scatter, ge, local_head, spatial_head):
    """op.f and op.t form the corrected projector pair. scatter is 2500 RMS(By-BHy).
    network contains u, the conditioning FBP and four predictions, in that order.
    The sparse scanner geometry supplies op.params=(source, detector, pitch) and op.m.
    Neither a reference scan nor a withheld ray is used.
    """
    if network.shape != (len(y), 6, 512, 512) or raw_fbp.shape != (len(y), 1, 512, 512):
        raise ValueError("Expected six aligned image channels and a single raw FBP per sample.")
    if y.shape != (len(y), 1, 64, 888 if ge else 736) or scatter.shape != (len(y), 1, 1, 1):
        raise ValueError("Expected 64 views and one scatter statistic per sample.")
    u = network[:, :1].contiguous()
    a = u + solve(op, y - op.f(u), D, J)
    z = dict(
        a=a,
        u=u,
        b=raw_fbp,
        net=network,
        h=network[:, -1:].contiguous(),
        y=y,
        ge=ge,
        fit=dict(op=op),
    )
    W = spatial_head(spatial_features(z))
    motion = rms(a - u) * 2500.0
    misfit = (
        2500.0 * ((op.f(a) - y) / math.sqrt(D)).square().mean((-3, -2, -1), keepdim=True).sqrt()
    )
    base = (BASE_RADIUS**2 + (2.0 * KAPPA * scatter).square()).sqrt()
    r0 = (base.square() + motion.square() + misfit.square()).sqrt()
    diff = ((a - u) * 2500.0).square()
    m2 = diff.mean((-3, -2, -1), keepdim=True).sqrt()
    m4 = diff.square().mean((-3, -2, -1), keepdim=True).sqrt().sqrt()
    tail = GAIN * (m4 - PEAK * m2).relu()
    # The two factors of 2^(1/4) cancel. They are written to match single-precision operation order.
    radius = ((r0 * 2 ** (-0.25)).square() + (tail * 2 ** (-0.25)).square()).sqrt() * 2**0.25
    h = refine_prediction(z, local_head)
    return update(op, u, a, h, W, radius)
