"""Joseph ray integration and its transpose, implemented without storing A.

Each ray traverses pixel centres along its dominant direction. At each position
linear interpolation on the other axis gives two weights. Forward and transpose
share exactly the same code for weights and support. Geometry caches are O(rays).
Products use float32 and the transpose accumulates them in float64.
"""

import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch_radon import FanBeam


def _configure_assembler():
    # The conda CUDA toolchain provides one assembler for both GPU families.
    # A standard Triton wheel already supplies its own binaries.
    backend = Path(triton.__file__).parent / "backends/nvidia/bin"
    candidate = Path(sys.prefix) / "bin/ptxas"
    if candidate.is_file():
        for key, name in (
            ("TRITON_PTXAS_PATH", "ptxas"),
            ("TRITON_PTXAS_BLACKWELL_PATH", "ptxas-blackwell"),
        ):
            if not (backend / name).is_file():
                os.environ.setdefault(key, str(candidate))


@triton.jit
def _pair(X, Y, GEOM, R: tl.constexpr, N: tl.constexpr, ADJ: tl.constexpr, BATCH: tl.constexpr):
    ray = tl.program_id(0)
    b = tl.program_id(1)
    if BATCH:
        GEOM = GEOM + b * R * 4
    j = tl.arange(0, N)
    slope = tl.load(GEOM + ray)
    mid = tl.load(GEOM + R + ray)
    ds = tl.load(GEOM + R * 2 + ray)
    rows = tl.load(GEOM + R * 3 + ray) > 0
    t = (j - (N - 1.0) * 0.5) * slope + mid
    i = tl.floor(t).to(tl.int32)
    f = t - i
    pos = b * N * N + tl.where(rows, j * N + i, i * N + j)
    pos1 = pos + tl.where(rows, 1, N)
    w0 = (1.0 - f) * ds
    w1 = f * ds
    good = (t >= -0.5) & (t < N - 0.5)
    yes = good & (i >= 0)
    yes1 = good & (i + 1 < N)
    if ADJ:
        v = tl.load(Y + b * R + ray)
        tl.atomic_add(X + pos, w0 * v, mask=yes, sem="relaxed")
        tl.atomic_add(X + pos1, w1 * v, mask=yes1, sem="relaxed")
    else:
        u = tl.load(X + pos, mask=yes, other=0.0)
        v = tl.load(X + pos1, mask=yes1, other=0.0)
        tl.store(Y + b * R + ray, tl.sum(w0 * u + w1 * v, axis=0))


class Joseph:
    """Matched operator for fitting. Distances are in image pixels, angles in radians."""

    def __init__(self, angles, params, m, offset=0.0, n=512):
        if n < 1 or n & (n - 1):
            raise ValueError("The Joseph kernel requires a power-of-two side length.")
        _configure_assembler()
        self.n, self.m = n, m
        self.angles = torch.as_tensor(angles, dtype=torch.float32, device="cuda").contiguous()
        self.v = len(angles)
        self.nray = self.v * m
        p, q, du = params
        a = self.angles.double()[:, None]
        self.batch = isinstance(offset, torch.Tensor) and offset.numel() > 1
        if torch.is_tensor(offset):
            offset = (
                offset.reshape(-1, 1, 1).double() if self.batch else offset.reshape(()).double()
            )
        x = (torch.arange(m, device="cuda", dtype=a.dtype) - (m - 1) / 2.0 + offset) * du
        sn, cs = a.sin(), a.cos()
        dx = x * cs - (p + q) * sn
        dy = -x * sn - (p + q) * cs
        rows = dy.abs() >= dx.abs()
        sl = torch.where(rows, dx, dy) / torch.where(rows, dy, dx)
        mid = p * torch.where(rows, sn - sl * cs, cs - sl * sn) + (n - 1) / 2.0
        ds = (sl.square() + 1.0).sqrt()
        self.geom = torch.stack([sl, mid, ds, rows], 1 if self.batch else 0).float().contiguous()
        self.params = params

    def f(self, x):
        if (
            x.dtype != torch.float32
            or x.device != self.geom.device
            or tuple(x.shape[1:]) != (1, self.n, self.n)
            or (self.batch and len(x) != len(self.geom))
        ):
            raise ValueError("Invalid image tensor for this projector.")
        y = x.new_empty((len(x), 1, self.v, self.m))
        _pair[(self.nray, len(x))](
            x.contiguous(), y, self.geom, self.nray, self.n, False, self.batch, num_warps=4
        )
        return y

    def t(self, y):
        if (
            y.dtype != torch.float32
            or y.device != self.geom.device
            or tuple(y.shape[1:]) != (1, self.v, self.m)
            or (self.batch and len(y) != len(self.geom))
        ):
            raise ValueError("Invalid measurement tensor for this projector.")
        # Reduce sensitivity to the order of atomic additions.
        # Products are fp32. Reduce the scatter in fp64, then round once.
        x = y.new_zeros((len(y), 1, self.n, self.n), dtype=torch.float64)
        _pair[(self.nray, len(y))](
            x, y.contiguous(), self.geom, self.nray, self.n, True, self.batch, num_warps=4
        )
        return x.float()


def fan(angles, params, m):
    """Use the native fan beam for learned FBP steps and the bridge only."""
    src, det, pitch = params
    p = FanBeam(det_count=m, angles=angles, src_dist=src, det_dist=det, det_spacing=pitch)
    p.volume.set_size(512, 512)
    return p


def fbp(p, y):
    return p.backward(p.filter_sinogram(y.contiguous(), filter_name="ram-lak"))


def calibrated(angles, params, y, u):
    """Estimate a single detector-bin shift from the retained rays of this slice."""
    m = y.shape[-1]
    op = Joseph(angles, params, m)
    estimate = op.f(u)
    derivative = 0.5 * (estimate.roll(-1, -1) - estimate.roll(1, -1))
    derivative[..., 0] = 0
    derivative[..., -1] = 0
    shift = (
        (derivative * (y - estimate)).sum() / derivative.square().sum().clamp_min(1.0e-12)
    ).clamp(-0.75, 0.75)
    shift = torch.where(shift.abs() > 0.03, shift, torch.zeros_like(shift))
    return Joseph(angles, params, m, offset=shift), shift
