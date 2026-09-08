"""Unwindowed full-image metrics and file identity."""
import hashlib
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def metrics(x, truth):
    x = x.detach().cpu().numpy().squeeze()
    truth = truth.detach().cpu().numpy().squeeze()
    # Shared reference-derived range, matching test_all.py, with no clipping
    # or independent min-max normalization of the reconstruction.
    dr = float(truth.max() - truth.min())
    return {"mse": float(np.mean((x.astype(np.float64) - truth) ** 2)),
            "psnr": float(peak_signal_noise_ratio(truth, x, data_range=dr)),
            "ssim": float(structural_similarity(truth, x, data_range=dr))}
