# Reconstructing 64 retained fan-beam views

This guide covers the measured-data path in [v2.1.0](https://github.com/wujia-xyz/BRTD/releases/tag/v2.1.0). It starts after scanner-specific rebinning. The reconstruction accepts a single slice and uses only the retained projections, their geometry and a random seed. Use the [original guide](REPRODUCIBILITY.md) for the fixed-geometry simulation and its archived benchmarks.

## Quick check

Follow the [installation instructions](../README.md#installation). Both checks below work without weights or CT images.

```bash
python tools/check_transport.py
python tools/check_transport.py --cuda
```

The CPU check compares two matrix-free fits with dense linear solves on six small systems, including steps inside and outside the radius. It also checks the zero-correction case. The CUDA check additionally tests the forward and transpose operators at both detector widths and checks the curvature bound on the 888-bin initializer input.

Download the [measured-data weights](../resources/measurement_manifest.json) and run the synthetic example. `BRTD_CHECKPOINTS` selects a different download and model directory. The downloader checks the size and SHA-256 of each file and preserves any existing file that fails verification.

```bash
python tools/download_checkpoints.py --measured
python tools/download_checkpoints.py --measured --check-only
python run.py measured --demo 736 --save-input results/736_input.npz --output results/736.npz
python run.py measured --demo 888 --save-input results/888_input.npz --output results/888.npz
python run.py measured --input results/888_input.npz --output results/888_replay.npz
```

The two demos use a Shepp–Logan phantom with simulated Poisson noise. They exercise the measured-data implementation on synthetic inputs. Use a new output path for each run. The default seed is `20260907`. Pass `--seed` to change it and use the same seed for a replay. Results may vary slightly across GPU architectures and library builds.

## Input conventions

Use `numpy.savez` to save real numeric arrays with the following keys. The CLI reads them with pickle disabled.

| Key | Shape | Meaning |
|---|---|---|
| `measurement` | `(64, 736)` or `(64, 888)` | Normalized line sums of the image variable $x=(\mathrm{HU}+1000)/2500$ |
| `angles` | `(64,)` | Source angles in radians in TorchRadon order, one for each row |
| `geometry` | `(3,)` | Source-to-isocenter distance, isocenter-to-detector distance and detector pitch, in reconstruction pixels |
| `log_scale` | scalar | Required for 888 bins. Multiply the normalized line sums by this factor to recover dimensionless log attenuation |

Use the actual retained angles and the detector ordering of the rebinned acquisition. Check the column direction and detector center before reconstructing. The fitted shift corrects a small residual offset of at most 0.75 bin. It cannot correct a reversed detector array or a different projection model.

For line integrals in log attenuation on a water-referenced grid, the conversion factor is $2.5\,\mu_{\mathrm{water}}\,\Delta$, where $\Delta$ is the pixel width in mm and $\mu_{\mathrm{water}}$ is in inverse mm. Divide the log attenuation by this factor once to obtain `measurement`. For example, 1 mm pixels and $\mu_{\mathrm{water}}=0.0186$ give `log_scale=0.0465`. The network expects a 512 × 512 image grid. Raw photon counts, a DICOM image or a full helical projection stack require separate preprocessing.

## What the code computes

The [initializer](../src/brtd/measured/initializer.py) performs 50 learned filtered backprojection (FBP) steps. On the 888-bin path the detector second-difference RMS is bounded for the initializer. Both subsequent fits still use the original retained line sums. The [four-step predictor](../src/brtd/measured/inference.py) uses a Haar-detail conditioner and three intermediate FBP corrections. The original 24 HU network offset is removed before either fit.

Let $u$ denote the initial image, $h$ the locally corrected prediction and $W$ the positive diagonal map obtained from the initial image, fitted anchor, FBP images and detector layout. The [matched projector](../src/brtd/measured/geometry.py) integrates rays with shared interpolation weights for $A$ and $A^\top$. With $D=9600I$, the [transport code](../src/brtd/measured/transport.py) approximates the following two fits using 24 conjugate-gradient iterations per data-space solve.

$$
a=u+A^\top(AA^\top+D)^{-1}(y-Au),
$$

$$
z=W(h-u)-WA^\top(AWA^\top+D)^{-1}AW(h-u).
$$

The radius $R$ depends on the initial fit and the retained measurements. Let $s$ be the weighted step size in HU. The implementation uses the larger of the energy and work estimates before taking the square root to account for finite solver accuracy. With $g=\min(1,R/s)$ the outputs are

| Output key | Reconstruction |
|---|---|
| `anchor_hu` | $a$ |
| `brtd_hu` | $a+g^2z$ |
| `clipping_hu` | $a+gz$ |
| `fixed90_hu` | $a+0.90z$ |

Each image is a 512 × 512 float32 array converted back to HU. When $s\leq R$, BRTD and ordinary clipping give the same image. The saved scalars are `radius_hu` ($R$), `step_hu` ($s$ before attenuation), `weight` ($g^2$), `detector_shift_bins` and `seed`.

```python
import numpy as np

with np.load("results/888.npz", allow_pickle=False) as run:
    print(run["brtd_hu"].shape, run["radius_hu"], run["step_hu"], run["weight"])
    with np.load("results/888_replay.npz", allow_pickle=False) as replay:
        print(np.max(np.abs(run["brtd_hu"] - replay["brtd_hu"])))
```

## Weights and scope

The new `brtd_64.pt` contains the initializer, four-step predictor, transition coefficients, local correction and spatial weighting networks. The unchanged `high_frequency.pth` comes from the original release. Both load with `weights_only=True`. The original diffusion and LEARN-FBP checkpoints serve the separate fixed-geometry protocol.

The public examples cover single-slice inference after fan-beam rebinning. No patient images, raw projections, identifiers, ROI annotations or training histories are needed to run them. Cohort statistics, alternative-predictor studies, external comparisons and the separate multi-slice helical fit require additional inputs and evaluation procedures. Use the phantom outputs for software checks only.

On Linux, Triton compiles the matched projector on first use. The supplied environment includes the CUDA development headers and assembler. If compilation fails, check that a C compiler is available, that the CUDA driver is visible in the active environment and that the conda environment is activated.
