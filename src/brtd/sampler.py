"""Measurement-only residual bridge samplers using the existing denoiser.

The legacy mode reproduces diffusion_ct.py's final output, including omission
of final-step DC. New modes rectify the clean prediction before the Gaussian
reverse transition. No sampler accepts a ground-truth image.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class SamplerConfig:
    steps: int = 30
    xi: float = 0.001
    sqrt_eta_min: float = 0.02
    sqrt_eta_max: float = 0.99
    power: float = 0.3

    def etas(self):
        # Match get_named_eta_schedule('exponential') in the supplied code.
        start = min(self.sqrt_eta_min / self.xi, self.sqrt_eta_min)
        growth = math.exp(math.log(self.sqrt_eta_max / start) / (self.steps - 1))
        t = np.linspace(0, 1, self.steps) ** self.power * (self.steps - 1)
        return (np.power(np.ones(self.steps) * growth, t) * start) ** 2


def dot(x, y):
    return (x.double() * y.double()).sum()


@torch.no_grad()
def fbp_correction(x, sinogram, radon, criterion="projection"):
    """One correction, with the original FBP direction and explicit objective.

    The image-error formula is exact only when backward is the Euclidean
    adjoint of forward. With the installed TorchRadon it is a surrogate.
    """
    residual = radon.forward(x) - sinogram
    w = radon.filter_sinogram(residual)
    d = radon.backward(w)
    if criterion == "projection":
        ad = radon.forward(d)
        # Float32 reduction and epsilon intentionally match the original.
        step = ((residual * ad).sum() / ((ad * ad).sum() + 1e-8)).clamp(0, 1)
    elif criterion == "image":
        step = (dot(residual, w) / dot(d, d).clamp_min(1e-30)).clamp(0, 1)
    else:
        raise ValueError(criterion)
    return x - step.to(x.dtype) * d, float(step)


@torch.no_grad()
def sample(model, condition, fbp, sinogram, radon, config, mode="legacy", seed=20260907,
           save_trace=False):
    modes = {"legacy", "legacy_final", "bridge", "bridge_no_final", "bridge_image", "centered"}
    if mode not in modes:
        raise ValueError(f"Unknown mode {mode}")
    if fbp.shape[0] != 1:
        raise ValueError("Use batch size one for paired reproducibility.")
    generator = torch.Generator(device=fbp.device).manual_seed(seed)
    def randn():
        return torch.randn(fbp.shape, device=fbp.device, dtype=fbp.dtype, generator=generator)
    etas = config.etas()
    eta_tensor = torch.tensor(etas, device=fbp.device, dtype=fbp.dtype)
    x = fbp + torch.tensor(config.xi * math.sqrt(etas[-1]), device=fbp.device, dtype=fbp.dtype) * randn()
    trace = []
    afbp = radon.forward(fbp) if save_trace or mode == "centered" else None
    for i in reversed(range(config.steps)):
        eta = float(etas[i])
        prev = float(etas[i - 1]) if i else 0.0
        a = torch.tensor(prev / eta, device=x.device, dtype=x.dtype)
        b = torch.tensor((eta - prev) / eta, device=x.device, dtype=x.dtype)
        variance = config.xi ** 2 * prev / eta * (eta - prev)
        sigma = torch.exp(0.5 * torch.tensor(math.log(variance), device=x.device, dtype=x.dtype)) if i else 0.0
        t = torch.tensor([i], device=x.device)
        pred = model(x / torch.sqrt(eta_tensor[i] * config.xi ** 2 + 1), condition, t).clamp(-1, 1)
        noise = randn()  # Include the draw at i=0, as the original sampler does.
        step = 0.0
        if mode.startswith("bridge") and (i or mode != "bridge_no_final"):
            criterion = "image" if mode == "bridge_image" else "projection"
            pred, step = fbp_correction(pred, sinogram, radon, criterion)
        x = a * x + b * pred + sigma * noise
        if mode in {"legacy", "legacy_final"} and (i or mode == "legacy_final"):
            x, step = fbp_correction(x, sinogram, radon)
        elif mode == "centered":
            # Mean-aware only: deliberately included as a diagnostic ablation;
            # it still contracts the range-space diffusion noise.
            target = (1 - prev) * sinogram + prev * afbp
            x, step = fbp_correction(x, target, radon)
        if save_trace:
            ax = radon.forward(x)
            target = (1 - prev) * sinogram + prev * afbp
            trace.append({"t": i, "eta": prev, "dc_step": step,
                          "measurement_residual": float((ax - sinogram).norm() / sinogram.norm()),
                          "bridge_mean_residual": float((ax - target).norm() / sinogram.norm())})
    return x, trace
