"""Projection preprocessing and 50-block initialization for retained views."""

import math

import torch
from torch import nn

from .geometry import fbp

# Frozen upper bound in log-attenuation units, set on training projections.
CURVATURE_BOUND = 0.05613873170529053


def second_difference(y):
    left = torch.cat((y[..., :1], y[..., :-1]), dim=-1)
    right = torch.cat((y[..., 1:], y[..., -1:]), dim=-1)
    return (y - left) + (y - right)


def detector_rms(y):
    return y.square().flatten(1).mean(1).sqrt()


def _project(y, tau):
    """Euclidean projection onto a detector second-difference RMS ball."""
    # y contains one series of line integrals per example. No coordinates are pooled
    # between subjects or different slices. Even extension realizes Neumann endpoints.
    y = y.double()
    n = y.shape[-1]
    x = torch.cat((y, y.flip(-1)), -1)
    v = torch.fft.rfft(x, dim=-1, norm="ortho")
    freq = torch.arange(n + 1, device=y.device, dtype=torch.float64)
    gamma = (4.0 * torch.sin(math.pi * freq / (2 * n)).square()).square()
    rho = (v.abs().square().mean(dim=(1, 2)) * gamma) / (2 * n)
    rho[:, 1:-1] *= 2
    target = tau * tau
    active = rho.sum(1) > target
    lo = torch.zeros_like(rho[:, :1])
    hi = torch.ones_like(lo)

    def high(h):
        return (rho / (1.0 + h * gamma).square()).sum(1, keepdim=True) > target

    for _j in range(11):
        if not high(hi).any():
            break
        hi *= 128.0
    if high(hi).any():
        raise ValueError("Unable to bracket the curvature bound. Check the sinogram scaling.")
    for _j in range(45):
        mid = 0.5 * (lo + hi)
        flag = high(mid)
        lo = torch.where(flag, mid, lo)
        hi = torch.where(flag, hi, mid)
    coef = hi[:, 0] * active
    z = torch.fft.irfft(
        v / (1.0 + gamma * coef[:, None, None, None]), n=2 * n, dim=-1, norm="ortho"
    )[..., :n].contiguous()
    z = torch.where(active[:, None, None, None], z, y)

    return z


def initializer_data(y, scale):
    """Limit detector curvature on the 888-bin input to the initializer only.

    scale converts normalized line sums to dimensionless log attenuation.
    """
    if y.shape[-1] == 736:
        return y
    if scale is None or not 0.0 < scale < 0.1:
        raise ValueError("For 888 bins supply the log attenuation scale in (0, 0.1).")
    measured = scale * y.double()
    roughness = detector_rms(second_difference(measured))
    if (roughness <= CURVATURE_BOUND).all():
        return y
    return (_project(measured, CURVATURE_BOUND) / scale).float()


class Fidelity(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, x, y, op):
        return x - self.weight * fbp(op, op.forward(x) - y)


class Iteration(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = Fidelity()
        self.block2 = nn.Sequential(
            nn.Conv2d(1, 48, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 1, 5, padding=2),
        )

    def forward(self, x, y, p):
        z = self.block1(x, y, p)
        h = self.block2(x.contiguous(memory_format=torch.channels_last))
        return torch.relu(z + h.float())


class Unrolled(nn.Module):
    """Fifty untied learned FBP updates."""

    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([Iteration() for j in range(50)])

    def forward(self, b, y, p):
        x = b
        for block in self.model:
            x = block(x, y, p)
        return x
