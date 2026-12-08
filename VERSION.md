# CyNFI 0.2.0

Source distribution. No Alpha, Beta or Stable designation is established, and no prebuilt application download is provided here.

## Changes in 0.2.0

- Requires CyNNL **0.4.x** (`4b3812b`); CyNNL 0.3 is no longer accepted.
- `cynfi::vk` only records: it never submits, waits or maps memory. Transfers use `prepareNetwork`, `recordUploadNetwork`, `recordDownloadNetwork`/`applyDownloadNetwork`, `recordReinitializeNetwork`, `prepareModelPackage`/`recordUploadModelPackage` and `recordSceneCutStatsReadback`/`decodeSceneCutStats`.
- The synchronous helpers (`uploadNetworkSync`, `downloadNetworkSync`, `readSceneCutStatsSync`, `readTrainLossSync`…) and `StandaloneVkDevice` moved to the new `cynfi::vk_tools` target; `trainNfiModelGpu` moved to `cynfi/train/trainer_gpu.hpp`.
- SPIR-V can come from the host: `VkNfiSessionCreateInfo::shaderSource`, `NfiSpirvLibrary`, `nfiSpirvPrograms()`; `-DCYNFI_EMBED_SPIRV=OFF` builds the library without embedded SPIR-V. The 21 programs are listed in `src/vk/programs.inc`.
- `setWeightsFrozen`, `deterministicTraining`, and the CyNNL 0.4 host switches (`disableCooperativeVector`/`Matrix`, allocation callbacks, pipeline cache) are honoured.
- Engine build: `CYNFI_CYNGINE_TIER` (Debug/Development/Test/Shipping) and `CYNFI_CYNGINE_STRICT` (`/W4 /WX`); no download at configuration (doctest is in `third_party/`). See [docs/BuildManifest.md](docs/BuildManifest.md).
- Numerical results are unchanged on the device path; the forced common path (FP16) stays within 1e-3 mean difference of the cooperative paths.

## Included capabilities

- CPU and Vulkan interpolation/extrapolation, with ×2/×3/×4 and continuous fractions.
- CyNNL 0.4.x integration, analytical fallback and Tiny/Balanced/Ultra neural presets.
- Scene cut handling, hybrid optical flow, deterministic depth-aware warping and separate HUD composition.
- CPU/GPU training, held-out synthetic validation and `.cynfi` v2 packages with v1 loading compatibility.
- English and French documentation generated with CyDoc 0.2.0.

## Known limitations

- This is a library and command-line toolset, with no desktop graphical application or bundled pretrained model.
- Training and validation use synthetic sequences; quality on a renderer’s own content must be evaluated separately. Extrapolation can lose detail in newly visible regions.
- GPU backends require the corresponding Vulkan device features. A Vulkan 1.3 device does not imply support for every neural backend.
- GitHub CI compiles GPU code but does not execute GPU tests on hosted runners. Windows/Linux CI targets do not establish support for all platforms or devices.
- Interpolation requires the next real frame; extrapolation avoids that wait but still incurs compute cost.
- No separate confirmed bug list is maintained here. Report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyNFI/issues).

See the [manual](Documentation/Documentation.html#/en/overview) for input contracts, integration and training.
