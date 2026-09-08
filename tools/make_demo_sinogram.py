#!/usr/bin/env python3
"""Generate a synthetic phantom measurement using the fixed BRTD geometry."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from brtd import paths  # Resolve the frozen native geometry wrapper.
from fdps_scheme_b.radon64 import create_radon64
import numpy as np
import torch
from skimage.data import shepp_logan_phantom
from skimage.transform import resize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/demo/measurement.npy')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    phantom = resize(shepp_logan_phantom(), (512, 512), preserve_range=True).astype(np.float32)
    with torch.no_grad():
        radon = create_radon64('cuda')
        measurement = radon.forward(torch.from_numpy(phantom)[None, None].cuda())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, measurement.cpu().numpy().squeeze())
    print(f'Saved synthetic measurements to {args.output}; shape=(64, 736).')


if __name__ == '__main__':
    main()
