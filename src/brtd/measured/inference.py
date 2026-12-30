"""Single-slice inference from 64 preprocessed fan-beam views."""

import math
from pathlib import Path

import torch
from model import FBPConvNet, Unet
from pytorch_wavelets import DWTForward, DWTInverse

from ..paths import CHECKPOINTS
from ..sampler import SamplerConfig
from .geometry import calibrated, fan, fbp
from .initializer import Unrolled, initializer_data
from .transport import (
    AIR,
    LocalCorrection,
    SpatialWeights,
    blur_sino,
    evaluate,
    rms,
)


def _load(module, weights, channels_last=False):
    module.load_state_dict(weights, strict=True)
    module = module.eval().requires_grad_(False).cuda()
    if channels_last:
        module = module.to(memory_format=torch.channels_last)
    return module


class MeasuredBRTD:
    """Load the learned stages once, then reconstruct one slice per call.

    Pass a 64 x 736 or 64 x 888 tensor of normalized line sums. Angles
    follow TorchRadon in radians, in the same order as the rows. Distances
    are source to isocenter, isocenter to detector and detector pitch in
    grid pixels. The 888-bin initializer also needs the log scale.

    Use the same seed to compare alternative updates on one acquisition.
    The output dictionary includes the reconstruction x, anchor a, local
    prediction h, transport z, spatial weights W and scalar diagnostics.
    """

    def __init__(self, checkpoints=CHECKPOINTS):
        if not torch.cuda.is_available():
            raise RuntimeError("Full inference needs CUDA. The small linear systems run on CPU.")
        folder = Path(checkpoints)
        for filename in ("brtd_64.pt", "high_frequency.pth"):
            if not (folder / filename).is_file():
                raise FileNotFoundError(
                    f"Missing {filename}. Run python tools/download_checkpoints.py --measured"
                )

        state = torch.load(folder / "brtd_64.pt", map_location="cpu", weights_only=True)
        high = torch.load(folder / "high_frequency.pth", map_location="cpu", weights_only=True)
        self.init = _load(Unrolled(), state["initializer"], True)
        self.predictor = _load(
            Unet(dim=64, input_channels=1, hf_channels=1, dim_mults=(1, 2, 4, 8), flash_attn=False),
            state["predictor"],
        )
        self.high = _load(FBPConvNet(), high)
        self.local_head = _load(LocalCorrection(), state["local"], True)
        self.spatial_head = _load(SpatialWeights(), state["spatial"], True)
        self.schedule = state["schedule"].cuda()
        if self.schedule.shape != (3, 3, 4) or not torch.isfinite(self.schedule).all():
            raise ValueError("Invalid transition schedule.")
        self.dwt = DWTForward(J=1, mode="zero", wave="db1").cuda()
        self.idwt = DWTInverse(mode="zero", wave="db1").cuda()
        self.config = SamplerConfig()
        self.device = self.schedule.device

    def _condition(self, b):
        with torch.backends.cudnn.flags(
            allow_tf32=True, enabled=True, deterministic=True, benchmark=False
        ):
            low, details = self.dwt(b)
            return self.high(self.idwt((torch.zeros_like(low), details)))

    def _predictions(self, p, u, b, raw, seed):
        """Predict at four noise levels, with three interleaved FBP corrections."""
        condition = self._condition(b)
        # Intercept, measured-data indicator, 888-bin indicator and log2(64/64).
        parameters = self.schedule @ u.new_tensor([1.0, 1.0, float(raw.shape[-1] == 888), 0.0])
        omega = parameters[:, 0].tanh()
        step = 2 * parameters[:, 1].sigmoid()
        rate = torch.exp(parameters[:, 2].tanh() * math.log(4.0))
        xi = self.config.xi
        levels = self.config.etas()
        generator = torch.Generator(device=u.device).manual_seed(int(seed))

        def noise():
            return torch.randn(b.shape, device=b.device, dtype=b.dtype, generator=generator)

        start = float(levels[3])
        x = (1.0 - start) * u + start * b + xi * math.sqrt(start) * noise()
        eta = b.new_tensor(start, dtype=torch.float64)
        predictions = []
        for j, i in enumerate((3, 2, 1, 0)):
            scaled = x / torch.sqrt(1.0 + eta.float() * xi**2)
            t = torch.tensor([i], device=x.device, dtype=torch.long)
            h = self.predictor(scaled, condition, t).float().clamp(-1.0, 1.0)
            predictions.append(h - AIR)
            if i == 0:
                break
            residual = p.forward(h) - raw
            low = blur_sino(residual, 5)
            delta = fbp(p, low + omega[j] * (residual - low))
            ray_delta = p.forward(delta)
            length = ((residual * ray_delta).sum() / (ray_delta.square().sum() + 1.0e-8)).clamp(
                0.0, 1.0
            )
            corrected = h - step[j] * length * delta

            ratio = torch.exp(math.log(float(levels[i - 1] / levels[i])) * rate[j].double())
            previous = ratio * eta
            sd = torch.exp(0.5 * torch.log(xi**2 * previous / eta * (eta - previous)).float())
            x = ratio.float() * x + ((eta - previous) / eta).float() * corrected + sd * noise()
            eta = previous
        return predictions

    @torch.no_grad()
    def __call__(self, measurement, angles, geometry, *, log_scale=None, seed=20260907):
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            return self._run(measurement, angles, geometry, log_scale, seed)

    def _run(self, measurement, angles, geometry, log_scale, seed):
        y = torch.as_tensor(measurement, device=self.device, dtype=torch.float32).contiguous()
        angles = torch.as_tensor(angles, device=self.device, dtype=torch.float32).contiguous()
        params = tuple(float(x) for x in geometry)
        if y.shape not in ((64, 736), (64, 888)) or angles.shape != (64,):
            raise ValueError(
                "Expected one 64 x 736 or 64 x 888 sinogram and a length-64 angle vector."
            )
        if not torch.isfinite(y).all() or not torch.isfinite(angles).all():
            raise ValueError("All retained measurements and angles must be finite.")
        if len(params) != 3 or not all(math.isfinite(x) and x > 0.0 for x in params):
            raise ValueError("Supply three positive fan-beam distances in pixels.")
        m = y.shape[-1]
        y = y[None, None]
        filtered = initializer_data(y, log_scale)
        p = fan(angles, params, m)
        raw_fbp = fbp(p, y)
        init_fbp = raw_fbp if filtered is y else fbp(p, filtered)
        # The learned prior uses the original 24 HU air shift. Remove it
        # from the entire stack before either fit to the original data.
        first = self.init(init_fbp, filtered, p) + AIR
        smoothed = blur_sino(y, 5)
        offset = AIR * p.forward(torch.ones_like(raw_fbp))
        b = fbp(p, smoothed + offset)
        predictions = self._predictions(p, first, b, y + offset, seed)
        stack = torch.cat([first - AIR, b - AIR, *predictions], dim=1)
        u = stack[:, :1].contiguous()
        op, shift = calibrated(angles, params, y, u)
        scatter = 2500.0 * rms(raw_fbp - fbp(p, smoothed))
        output = evaluate(
            op, y, raw_fbp, stack, scatter, m == 888, self.local_head, self.spatial_head
        )
        if not torch.isfinite(output["x"]).all():
            raise ArithmeticError("Nonfinite reconstruction. Check the input units and geometry.")
        output.update(u=u, detector_shift=shift)
        return output
