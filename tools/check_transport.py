"""Compare the matrix-free update with dense solutions on six CPU examples."""

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brtd.measured import transport as check  # noqa: E402


class Tiny:
    def __init__(self, arr):
        self.arr = arr

    def f(self, x):
        return (x.flatten(1) @ self.arr.T).reshape(len(x), 1, 1, -1)

    def t(self, r):
        return (r.flatten(1) @ self.arr).reshape(len(r), 1, 6, 6)


def numerical():
    torch.manual_seed(261229)

    def gauss(*sz):
        return torch.randn(*sz, dtype=torch.double)

    A = gauss(14, 36)
    P = Tiny(A)

    def im(x):
        return x.reshape(-1, 1, 6, 6)

    w = 0.08 + 0.92 * gauss(6, 36).sigmoid()
    u = gauss(6, 36) * 0.1
    y = gauss(6, 14)
    h = gauss(6, 36) * 0.08
    identity = torch.eye(36, dtype=torch.double)
    d = 11.0
    G = identity + A.T @ A / d
    M = torch.diag_embed(w.reciprocal()) + A.T @ A / d
    a = torch.linalg.solve(G, (u + y @ A / d).T).T
    z = torch.linalg.solve(M, (h - u).unsqueeze(-1)).squeeze(-1)
    iterative = im(u) + check.solve(P, (y - u @ A.T).reshape(-1, 1, 1, 14), d, 24)
    torch.testing.assert_close(iterative, im(a), rtol=0.0, atol=1.0e-7)
    # For an exact initial fit the shifted solution is also a spatial penalty about a.
    b = torch.linalg.solve(M, (h + y @ A / d + (1.0 / w - 1.0) * a).unsqueeze(-1)).squeeze(-1)
    assert torch.max(abs(a + z - b)) < 1.0e-12
    s = 2500.0 * ((z * (h - u)).mean(1)).sqrt()
    radius = s * torch.tensor([0.1, 0.3, 0.6, 0.8, 1.4, 3.0], dtype=torch.double)
    g = (radius / s).clamp_max(1.0)
    result = check.update(P, im(u), im(a), im(h), im(w), radius[:, None, None, None], d, 24)
    dz = 2500.0 * (result["z"].flatten(1) - z).abs().max()
    ws = (result["weight"].flatten() - g.square()).abs().max()
    assert dz < 0.0002 and ws < 0.000002, (dz, ws)
    assert ((result["work"] * result["weight"] / result["radius"].square()) <= 1.000001).all()
    assert torch.equal((g * s.square() > radius.square()), (g < 1.0))
    assert torch.equal((0.9 * s.square() > radius.square()), s / radius > 1 / math.sqrt(0.9))
    # With a zero proposal, the output is exactly the anchor.
    idle = check.update(P, im(u), im(a), im(u), im(w), radius[:, None, None, None], d, 24)
    assert torch.equal(idle["x"], im(a)) and torch.all(idle["weight"] == 1.0)
    assert (result["weight"] < 1).sum().item() == 4
    print("six small systems, max pixel gap HU", dz.item(), "max weight gap", ws.item())


def projection():
    """Check both fan geometries and the detector curvature bound without weights."""
    from brtd.measured.geometry import Joseph
    from brtd.measured.initializer import (
        CURVATURE_BOUND,
        detector_rms,
        initializer_data,
        second_difference,
    )

    torch.manual_seed(5)
    angles = (torch.arange(64, device="cuda", dtype=torch.float64) * (2 * math.pi / 64)).float()
    for m, geometry in [(736, (595.0, 490.6, 1.28583932)), (888, (538.52, 408.226, 1.0239))]:
        op = Joseph(angles, geometry, m, offset=0.1)
        x = torch.randn(1, 1, 512, 512, device="cuda")
        y = torch.randn(1, 1, 64, m, device="cuda")
        ax = op.f(x).double()
        lhs = (ax * y).sum()
        rhs = (op.t(y).double() * x).sum()
        defect = (lhs - rhs).abs() / (ax.norm() * y.double().norm())
        assert defect.item() < 1.0e-6
        print(f"{m} bins, normalized adjoint error {defect.item():.3g}")

        if m == 888:
            scale = 0.0465
            assert detector_rms(second_difference(scale * y.double())).item() > CURVATURE_BOUND
            z = initializer_data(y, scale)
            kept = detector_rms(second_difference(scale * z.double())).item()
            assert abs(kept - CURVATURE_BOUND) < 1.0e-7
            torch.testing.assert_close(y.mean(-1), z.mean(-1), atol=1.0e-6, rtol=0.0)
            flat = torch.ones_like(y)
            torch.testing.assert_close(initializer_data(flat, scale), flat)
        else:
            torch.testing.assert_close(initializer_data(y, None), y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="Also check the matched projector and detector filter."
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    numerical()
    if args.cuda:
        projection()
