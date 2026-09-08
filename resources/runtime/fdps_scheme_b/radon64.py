import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compat_radon import RadonFanbeam


NUM_PROJECTIONS = 64
RESOLUTION = 512
SOURCE_DISTANCE = 590.0
DET_DISTANCE = 490.0
DET_COUNT = 736
DET_SPACING = 2.1


def create_radon64(device=None):
    angles = torch.linspace(0, 2 * math.pi, NUM_PROJECTIONS)
    if device is not None:
        angles = angles.to(device)
    return RadonFanbeam(
        RESOLUTION,
        angles,
        source_distance=SOURCE_DISTANCE,
        det_distance=DET_DISTANCE,
        det_count=DET_COUNT,
        det_spacing=DET_SPACING,
        clip_to_circle=False,
    )


def project_and_fbp(radon, x):
    sinogram = radon.forward(x)
    filtered = radon.filter_sinogram(sinogram)
    fbp = radon.backward(filtered)
    return sinogram, fbp


def fbp_from_residual_sinogram(radon, residual_sinogram):
    return radon.backward(radon.filter_sinogram(residual_sinogram))
