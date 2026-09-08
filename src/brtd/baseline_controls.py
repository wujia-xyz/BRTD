"""Retained original residual-diffusion comparison controls."""
import math
import torch
from .sampler import sample, fbp_correction

MODES = ["original", "mcrd", "none", "state_scaled", "clean_unscaled", "unit_clean", "mean_target"]

@torch.no_grad()
def sample_variant(model, condition, fbp, y, radon, config, mode, seed):
    if mode in ("original", "mcrd"):
        return sample(model, condition, fbp, y, radon, config,
                      "legacy" if mode == "original" else "bridge_no_final", seed)[0]
    if mode not in MODES:
        raise ValueError(mode)
    gen = torch.Generator(device=fbp.device).manual_seed(seed)
    def randn():
        return torch.randn(fbp.shape, dtype=fbp.dtype, device=fbp.device, generator=gen)
    etas = config.etas()
    et = torch.tensor(etas, device=fbp.device, dtype=fbp.dtype)
    x = fbp + torch.tensor(config.xi * math.sqrt(etas[-1]), device=fbp.device, dtype=fbp.dtype) * randn()
    afbp = radon.forward(fbp) if mode == "mean_target" else None
    for i in reversed(range(config.steps)):
        g = float(etas[i]); prev = float(etas[i - 1]) if i else 0.
        a = torch.tensor(prev / g, device=x.device, dtype=x.dtype)
        beta = torch.tensor((g - prev) / g, device=x.device, dtype=x.dtype)
        var = config.xi ** 2 * prev / g * (g - prev)
        sigma = torch.exp(.5 * torch.tensor(math.log(var), device=x.device, dtype=x.dtype)) if i else 0.
        t = torch.tensor([i], device=x.device)
        pred = model(x / torch.sqrt(et[i] * config.xi ** 2 + 1), condition, t).clamp(-1, 1)
        noise = randn()
        correction = None
        if i and mode == "clean_unscaled":
            corrected, _ = fbp_correction(pred, y, radon)
            correction = pred - corrected
        if i and mode == "unit_clean":
            residual = radon.forward(pred) - y
            pred = pred - radon.backward(radon.filter_sinogram(residual))
        x = a * x + beta * pred + sigma * noise
        if i and mode == "clean_unscaled":
            x = x - correction
        elif i and mode == "state_scaled":
            corrected, _ = fbp_correction(x, y, radon)
            x = x - beta * (x - corrected)
        elif i and mode == "mean_target":
            target = (1 - prev) * y + prev * afbp
            x, _ = fbp_correction(x, target, radon)
    return x
