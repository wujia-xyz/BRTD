# Third-party components

The checkpoint-compatible network in `resources/runtime/model.py` adapts modules from [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch). Its upstream MIT notice is retained in [resources/licenses/denoising-diffusion-pytorch-LICENSE.txt](resources/licenses/denoising-diffusion-pytorch-LICENSE.txt).

The optional NAFNet comparison architecture in `resources/architectures/NAFNet_arch.py` comes from [NAFNet](https://github.com/megvii-research/NAFNet), with the local layer-normalization and pooling definitions used by the CT checkpoint. Its original copyright header and the complete upstream [license file](resources/licenses/NAFNet-LICENSE.txt), including the BasicSR notice, are retained.

[TorchRadon 3.0](https://github.com/carterbox/torch-radon) is installed separately through `carterbox-torch-radon`; its native library and source are not bundled here. It is distributed under GPL-3.0. The small compatibility and geometry wrappers in `resources/runtime/` call that installed library.

The optional [ResShift](https://github.com/zsyOAOA/ResShift) comparison uses an external installation and its own CT-specific model files. ResShift's S-Lab license applies to that software. The comparison adapter does not bundle the ResShift library or its weights.

Other Python dependencies retain their respective licenses. The notices above describe third-party material and do not relicense it.
