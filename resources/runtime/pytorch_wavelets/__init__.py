import torch
import torch.nn as nn
import torch.nn.functional as F


def _haar_filters(device, dtype, channels):
    base = torch.tensor(
        [
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.5, -0.5], [0.5, -0.5]],
            [[0.5, 0.5], [-0.5, -0.5]],
            [[0.5, -0.5], [-0.5, 0.5]],
        ],
        device=device,
        dtype=dtype,
    )
    return base[:, None].repeat(channels, 1, 1, 1)


def _as_4d(x):
    if x.dim() == 2:
        return x[None, None], 2
    if x.dim() == 3:
        return x[None], 3
    if x.dim() == 4:
        return x, 4
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(x.shape)}")


def _restore_dim(x, original_dim):
    if original_dim == 2:
        return x[0, 0]
    if original_dim == 3:
        return x[0]
    return x


class DWTForward(nn.Module):
    """Small Haar/db1 compatibility layer for pytorch_wavelets.DWTForward."""

    def __init__(self, J=1, mode="zero", wave="db1"):
        super().__init__()
        if wave not in ("db1", "haar"):
            raise NotImplementedError("This compatibility layer supports wave='db1'/'haar' only")
        if mode != "zero":
            raise NotImplementedError("This compatibility layer supports mode='zero' only")
        self.J = int(J)
        self.mode = mode
        self.wave = wave

    def forward(self, x):
        x, original_dim = _as_4d(x)
        highs = []
        current = x

        for _ in range(self.J):
            channels = current.shape[1]
            pad_h = current.shape[-2] % 2
            pad_w = current.shape[-1] % 2
            if pad_h or pad_w:
                current = F.pad(current, (0, pad_w, 0, pad_h))

            weight = _haar_filters(current.device, current.dtype, channels)
            coeff = F.conv2d(current, weight, stride=2, groups=channels)
            batch, _, height, width = coeff.shape
            coeff = coeff.view(batch, channels, 4, height, width)
            current = coeff[:, :, 0]
            highs.append(coeff[:, :, 1:])

        return _restore_dim(current, original_dim), highs


class DWTInverse(nn.Module):
    """Small Haar/db1 compatibility layer for pytorch_wavelets.DWTInverse."""

    def __init__(self, mode="zero", wave="db1"):
        super().__init__()
        if wave not in ("db1", "haar"):
            raise NotImplementedError("This compatibility layer supports wave='db1'/'haar' only")
        if mode != "zero":
            raise NotImplementedError("This compatibility layer supports mode='zero' only")
        self.mode = mode
        self.wave = wave

    def forward(self, coeffs):
        low, highs = coeffs
        current, original_dim = _as_4d(low)

        for high in reversed(highs):
            high, _ = _as_4d(high) if high.dim() < 5 else (high, 4)
            channels = current.shape[1]
            coeff = torch.cat([current[:, :, None], high], dim=2)
            coeff = coeff.reshape(current.shape[0], channels * 4, current.shape[-2], current.shape[-1])
            weight = _haar_filters(current.device, current.dtype, channels)
            current = F.conv_transpose2d(coeff, weight, stride=2, groups=channels)

        return _restore_dim(current, original_dim)
