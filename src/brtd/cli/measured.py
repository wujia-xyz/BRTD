"""Reconstruct one 64-view fan-beam slice from an NPZ file or a synthetic phantom."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..paths import CHECKPOINTS


def phantom(bins, seed):
    """Generate an illustrative acquisition independent of the research cohorts."""
    from skimage.data import shepp_logan_phantom
    from skimage.transform import resize

    from ..measured.geometry import fan

    geometry, scale = {
        736: ((595.0, 490.6, 1.28583932), 0.048),
        888: ((538.52, 408.226, 1.0239), 0.0465),
    }[bins]
    angles = (torch.arange(64, device="cuda", dtype=torch.float64) * (2 * np.pi / 64)).float()
    image = resize(shepp_logan_phantom(), (512, 512), preserve_range=True).astype(np.float32)
    y = fan(angles, geometry, bins).forward(torch.from_numpy(image)[None, None].cuda())
    gen = torch.Generator(device=y.device).manual_seed(seed)
    photons = 3.0e5
    counts = torch.poisson(photons * torch.exp(-scale * y.clamp_min(0.0)), generator=gen)
    measurement = -torch.log(counts.clamp_min(1.0) / photons) / scale
    return dict(
        measurement=measurement[0, 0].cpu().numpy(),
        angles=angles.cpu().numpy(),
        geometry=np.array(geometry),
        log_scale=scale,
    )


def read_input(path):
    with np.load(path, allow_pickle=False) as f:
        data = {key: f[key] for key in ("measurement", "angles", "geometry")}
        if any(value.dtype.kind not in "fiu" for value in data.values()):
            raise ValueError("The input arrays must be real numeric arrays.")
        if data["geometry"].shape != (3,):
            raise ValueError("Expected geometry to have shape (3,).")
        if "log_scale" in f:
            data["log_scale"] = float(f["log_scale"].item())
        return data


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input", type=Path, help="NPZ with measurement, angles, geometry and optional log_scale"
    )
    group.add_argument(
        "--demo",
        type=int,
        choices=(736, 888),
        help="Number of detector bins for a synthetic example",
    )
    parser.add_argument(
        "--save-input", type=Path, help="Also save the simulated inputs to a new NPZ"
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New NPZ with reconstruction and matched controls",
    )
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    args = parser.parse_args()
    if args.save_input and not args.demo:
        parser.error("--save-input applies only to --demo.")
    if args.save_input and args.save_input.resolve() == args.output.resolve():
        parser.error("Choose different paths for the output and simulated input.")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be between 0 and 2**63 - 1.")
    for path in (args.output, args.save_input):
        if path and (path.exists() or path.suffix.lower() != ".npz"):
            parser.error(f"Provide a new .npz path for {path}.")
    if not torch.cuda.is_available():
        parser.error(
            "This command requires CUDA. Run python tools/check_transport.py for a CPU check."
        )

    from ..measured.inference import MeasuredBRTD

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    inputs = phantom(args.demo, args.seed) if args.demo else read_input(args.input)
    model = MeasuredBRTD(args.checkpoints)
    result = model(**inputs, seed=args.seed)
    # Reuse the identical fitted direction and radius for both scalar controls.
    anchor = result["a"]
    shift = result["z"]
    g = (result["radius"] / result["s"]).clamp_max(1.0)

    def hu(x):
        return (x[0, 0] * 2500.0 - 1000.0).cpu().numpy()

    output = dict(
        brtd_hu=hu(result["x"]),
        anchor_hu=hu(anchor),
        clipping_hu=hu(anchor + g * shift),
        fixed90_hu=hu(anchor + 0.9 * shift),
        radius_hu=result["radius"].item(),
        step_hu=result["s"].item(),
        weight=result["weight"].item(),
        detector_shift_bins=result["detector_shift"].item(),
        seed=args.seed,
    )
    save(args.output, output)
    if args.save_input:
        save(args.save_input, inputs)
    print(
        f"Saved {args.output}  R = {output['radius_hu']:.4f} HU, "
        f"s = {output['step_hu']:.4f} HU, weight = {output['weight']:.6f}"
    )


if __name__ == "__main__":
    main()
