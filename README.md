# BRTD · Bounded Residual Transport Diffusion

BRTD reconstructs sparse-view CT images by fitting an initial image to the measured rays and using a short diffusion process to estimate a correction. When the proposed step exceeds the radius, ordinary clipping keeps its length at the boundary. Squaring the clipping factor shortens the step as the proposal moves farther away.

| Protocol | Entry point | Guide |
|---|---|---|
| **64 retained views from preprocessed helical CT**, 736 or 888 detector bins | `python run.py measured` | [Inputs, equations and checks](docs/MEASURED.md) |
| Original fixed 64-view simulation, 736 detector bins | `python run.py reconstruct` | [Original reproduction guide](docs/REPRODUCIBILITY.md) |

The [v2.1.0 release](https://github.com/wujia-xyz/BRTD/releases/tag/v2.1.0) adds the measured-data path, with a calibrated four-step predictor, two matrix-free damped fits, spatial weights and an adaptive radius. The [v2.0.0 release](https://github.com/wujia-xyz/BRTD/releases/tag/v2.0.0) retains the frozen simulation protocol. Each path uses its own checkpoint manifest.

## Installation

Use Linux with an NVIDIA GPU, a compatible driver and a C compiler for Triton. The environment specifies Python 3.13, PyTorch 2.10, CUDA 12.9, Triton 3.6 and TorchRadon 3.0.

```bash
git clone https://github.com/wujia-xyz/BRTD.git
cd BRTD
conda env create -f environment.yml
conda activate brtd
python -m pip install -e . --no-deps
```

Run commands from the repository root. With just Python and PyTorch, you can check the two damped fits and the radial update on six small CPU examples.

```bash
python tools/check_transport.py
```

## Try the measured-data model

The example generates a synthetic phantom, simulates 64 views and reconstructs one slice. It needs no patient files or stored system matrix.

```bash
python tools/check_transport.py --cuda
python tools/download_checkpoints.py --measured
python run.py measured --demo 888 --save-input results/demo/views.npz --output results/demo/ct.npz
```

Use `--demo 736` with fresh output paths for the other detector layout. For your own [prepared fan-beam measurements](docs/MEASURED.md#input-conventions), use the following form.

```bash
python run.py measured --input results/demo/views.npz --output results/demo/replay.npz
```

The output contains the anchor, BRTD, ordinary clipping and fixed 0.90 reconstructions in HU. All three updates use the same predicted correction and fitted direction. The release begins with 64 rebinned views. Scanner export, helical rebinning, model training and patient-level evaluation remain outside this inference example.

## Original fixed-geometry model

This path uses 128 CGME iterations for the initial fit and for the projected residual. Its radius is `0.0033294608126867016` in image RMS units. The linear solver uses float64 arithmetic and fixed-order segmented sums. Neural inference and saved images use float32.

### Original checkpoints

```bash
python tools/download_checkpoints.py
```

The downloader retrieves the three inference checkpoints from [release v2.0.0](https://github.com/wujia-xyz/BRTD/releases/tag/v2.0.0), verifies their SHA-256 hashes, and saves them under `resources/checkpoints/`.

| File | Role |
|---|---|
| `residual_prior.pt` | Diffusion prior |
| `high_frequency.pth` | High-frequency conditioning network |
| `learn_64.pth` | LEARN-FBP initializer |

Set `BRTD_CHECKPOINTS` to use another checkpoint directory.

### Original reconstruction

For the original protocol, build the matched projection matrix once.

```bash
python run.py build-operator
```

To reuse a matrix built with this protocol, set `BRTD_OPERATOR=/path/to/native64_transpose.npz` and skip the build step.

A synthetic phantom example is available without downloading CT images.

```bash
python tools/make_demo_sinogram.py --output results/demo/measurement.npy
python run.py reconstruct \
  --sinogram results/demo/measurement.npy \
  --output results/demo/reconstruction.npy \
  --seed 20260907
```

To reconstruct an existing sinogram, supply its path.

```bash
python run.py reconstruct \
  --sinogram input.npy \
  --output results/reruns/example/reconstruction.npy \
  --seed 20260907
```

`input.npy` must contain finite line integrals in the normalization and geometry specified in [Input and output](docs/REPRODUCIBILITY.md#input-and-output). Accepted shapes are `(64, 736)`, `(1, 64, 736)`, and `(1, 1, 64, 736)`. The output is a `512 × 512` image, accompanied by a JSON record containing the configuration, checkpoint identities, seed, runtime, and relative projection residual. Use a new output filename for each reconstruction.

The original numerical checks also run on CPU without checkpoints or CT data.

```bash
python run.py check-theory
```

## Repository structure

| Path | Contents |
|---|---|
| `src/brtd/measured/` | Measured-data initialization, prediction, matched fan-beam projection and transport |
| `src/brtd/` | Reconstruction, diffusion sampling, solvers, metrics, and command-line tools |
| `benchmarks/protocol/` | Frozen reconstruction parameters and numerical protocol |
| `benchmarks/manifests/` | Evaluation subsets, case ordering, and random seeds |
| `benchmarks/frozen/` | Per-image metrics and summaries from the original evaluation |
| `resources/runtime/` | Checkpoint-compatible network, wavelet, and geometry modules |
| `tools/` | Checkpoint download, verification, and synthetic measurement generation |
| `docs/MEASURED.md` | Measured-data input conventions, equations and control outputs |
| `docs/REPRODUCIBILITY.md` | Data preparation and experiment commands |

The [reproduction guide](docs/REPRODUCIBILITY.md) covers the Mayo/AAPM and LIDC-derived cohorts, BRTD ablations, and comparison methods. Raw datasets are obtained from their original providers. Additional CT-specific checkpoints for FBPConvNet, NAFNet, and ResShift are external resources.
