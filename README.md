# BRTD: Bounded Residual Transport Diffusion

Research implementation of **Bounded Residual Transport Diffusion (BRTD)** for sparse-view CT reconstruction. BRTD combines a short diffusion proposal with a measurement-consistent reconstruction anchor and a bounded residual update. The released inference protocol uses frozen neural networks and requires no additional training.

## Method

Given a 64-view fan-beam sinogram, BRTD:

1. Computes a filtered backprojection and a LEARN-FBP initialization.
2. Produces a four-step diffusion proposal conditioned on the high-frequency reconstruction.
3. Refines the initialization with 128 CGME iterations and applies the same solver to the proposal residual with a zero measurement target.
4. Bounds the residual by radial shrinkage and adds it to the refined initialization.

The default residual radius is `0.0033294608126867016` in image RMS units, with radial exponent `2`. The linear solver uses float64 arithmetic and fixed-order segmented sums; neural inference and saved images use float32. See [the reproduction protocol](docs/REPRODUCIBILITY.md) for geometry, preprocessing, evaluation, and the distinction between ideal projection guarantees and the finite-iteration implementation.

## Installation

The tested environment uses Linux, Python 3.13, PyTorch 2.10, CUDA 12.9, and TorchRadon 3.0. Reconstruction requires an NVIDIA GPU. Clone the source:

```bash
git clone https://github.com/wujia-xyz/BRTD.git
cd BRTD
```

Create the supplied environment and install the editable source. The environment file includes the compatible TorchRadon package and Python requirements:

```bash
conda env create -f environment.yml
conda activate brtd
python -m pip install -e . --no-deps
```

Run the commands below from the repository root.

## Pretrained weights

```bash
python tools/download_checkpoints.py
```

The downloader retrieves the three inference checkpoints from [release v2.0.0](https://github.com/wujia-xyz/BRTD/releases/tag/v2.0.0), verifies their SHA-256 hashes, and saves them under `resources/checkpoints/`:

| File | Role |
|---|---|
| `residual_prior.pt` | Diffusion prior |
| `high_frequency.pth` | High-frequency conditioning network |
| `learn_64.pth` | LEARN-FBP initializer |

Set `BRTD_CHECKPOINTS` to use another checkpoint directory.

## Reconstruction

Build the matched projection matrix once:

```bash
python run.py build-operator
```

To reuse a matrix built with this protocol, set `BRTD_OPERATOR=/path/to/native64_transpose.npz` and skip the build step.

Run a synthetic phantom example without downloading CT images:

```bash
python tools/make_demo_sinogram.py --output results/demo/measurement.npy
python run.py reconstruct \
  --sinogram results/demo/measurement.npy \
  --output results/demo/reconstruction.npy \
  --seed 20260907
```

For your own sinogram:

```bash
python run.py reconstruct \
  --sinogram input.npy \
  --output results/reruns/example/reconstruction.npy \
  --seed 20260907
```

`input.npy` must contain finite line integrals in the normalization and geometry specified in [Input and output](docs/REPRODUCIBILITY.md#input-and-output). Accepted shapes are `(64, 736)`, `(1, 64, 736)`, and `(1, 1, 64, 736)`. The output is a `512 × 512` image, accompanied by a JSON record containing the configuration, checkpoint identities, seed, runtime, and relative projection residual. Use a new output filename for each reconstruction.

The bounded-transport numerical checks do not require checkpoints, CT data, or a GPU:

```bash
python run.py check-theory
```

## Repository structure

| Path | Contents |
|---|---|
| `src/brtd/` | Reconstruction, diffusion sampling, solvers, metrics, and command-line tools |
| `benchmarks/protocol/` | Frozen reconstruction parameters and numerical protocol |
| `benchmarks/manifests/` | Evaluation subsets, case ordering, and random seeds |
| `benchmarks/frozen/` | Per-image metrics and summaries from the complete evaluation |
| `resources/runtime/` | Checkpoint-compatible network, wavelet, and geometry modules |
| `tools/` | Checkpoint download, verification, and synthetic measurement generation |
| `docs/REPRODUCIBILITY.md` | Data preparation and experiment commands |

The [reproduction guide](docs/REPRODUCIBILITY.md) covers the Mayo/AAPM and LIDC-derived cohorts, BRTD ablations, and comparison methods. Raw datasets are obtained from their original providers. Additional CT-specific checkpoints for FBPConvNet, NAFNet, and ResShift are external resources.
