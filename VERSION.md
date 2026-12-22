# CyNFI 0.2.0

Source distribution. No Alpha, Beta or Stable designation is established, and no prebuilt application download is provided here.

## Changes since 0.2.0 (unreleased)

Quality:

- Exposure normalization: scene-cut thresholds, photometric matching and network inputs no longer depend on the exposure or the units of the colors. Output colors are never rescaled. See [Exposure](Documentation/Documentation.html#/en/pipeline#exposure).
- Multi-resolution training: `NfiTrainConfig::resolutionScales`, `cynfi-train --scales 1,2,4`. Training submissions are kept short, so large frames do not run into the operating system's GPU timeout.
- `OpticalFlowConfig::refineEngineMotionVectors` (default `true`, unchanged behavior): `false` keeps the engine's vectors when both directions are supplied and skips the photometric search.

Speed (RTX 3090, 1080p, `Balanced`, `Auto` backend: 7.0 ms per generated frame before, 2.1 ms now):

- CoopVec blend specialized per hidden width: shorter pipeline compilation and faster evaluation.
- Warp resolve and gather merged into one pass, without the intermediate per-pixel buffers; the blend reads its visibility and depth neighborhoods from the warped colors.
- Photometric search preloads its window on the CPU and the GPU.
- Vulkan frame streaming: `VkFrameInputs::frameId0` / `frameId1` (optional, like the CPU session's) let `recordPrepareFlow` keep the luminance pyramid of the previous frame instead of building it again (flow stage at 1080p: 0.83 ms without IDs, 0.79 ms with them). `pyramidBuildCount()` reports the pyramids recorded.
- Vulkan session memory without networks: 106 bytes per pixel instead of 130 (1080p: 220 MB instead of 270 MB). Raw flow and splat keys use the memory of the warped colors. Same results, same speed.

Fixes:

- Fast pans in extrapolation no longer leave a black band at the edge of the screen. Where neither frame covers a pixel and nothing valid lies within 32 pixels, the output continues the edge of the frame along the motion.
- A small, very bright source in linear HDR (sun, muzzle flash) no longer triggers false scene cuts. The scene-cut statistics average the 1/16 luminance limited to 2 exposure-normalized units (`kSceneCutMaxLuma`, five times the reference level). The thresholds keep their values and their meaning.
- One corrupt motion vector no longer disables extrapolation for the whole frame. The guardrail now needs more than 1 % of the pixels above its limit, and the limit follows the width of the frame.
- `VkNfiSession` no longer refuses a GPU without subgroup arithmetic, unless training is enabled: the frame generation programs do not use it anymore.
- `saveCynfiFile` and `writePpm` write a temporary file, check it and rename it over the target. A full disk or a crash no longer destroys the previous model, and a truncated file is no longer reported as a success.
- `recordTrainStepFromWarp` and `recordDownloadNetwork` return `InvalidArgument` for a network that was prepared (`prepareNetwork`) but never uploaded, instead of using undefined weights.

To check when upgrading:

- In a hole (neither frame covers the pixel) `lastWarp0Buffer()` / `lastWarp1Buffer()` hold that last-resort color instead of black; the hole is still marked by -1 in `lastWarp1Buffer()`'s fourth channel. The other pixels are unchanged.
- The luminance fields of `SceneCutStats` / `CynfiSceneCutGpuResult` are averages of that limited luminance. Pairs whose 1/16 luminance stays below the limit report the same values as before.
- The memory of `lastWarp0Buffer()` / `lastWarp1Buffer()` holds intermediates during the next `recordPrepareFlow` / `recordSynthesizeFrame`: read them (or train from them) after a `recordSynthesizeFrame` and before the next `record*` call.
- `WarpConfig::extrapMaxSafeFlowPx` (140, unchanged, same `.cynfi` files) is now in pixels of a 1920 pixel wide frame: 93 px at 1280, 187 px at 2560, 280 px at 3840. Multiply a value tuned for another width by 1920 / width. `extrapSafeFlowPx()` and `extrapMaxUnsafePixels()` give the limits of a frame, `SceneCutStats::unsafeFlowPixels` the pixels above. `maxFlowMagPx` is only informative. On the GPU the pixels are counted by `recordPrepareFlow`, with the configuration set at that time.
- `VkNfiSession::kSceneCutStatsBytes` is 40 (was 32) and `CynfiSceneCutGpuResult` ends with `exposureScale` and `unsafeFlowPixels`. The push constants of `flow_fb_err` and of the `blend_*` programs changed: ship the SPIR-V of the same version as the library.
- The fourth channel of `lastWarp0Buffer()` / `lastWarp1Buffer()` is no longer alpha: analytical visibility, and visible depth (-1 for a hole).
- 20 SPIR-V programs: `warp_resolve_win` no longer exists. Hosts that ship the SPIR-V must rebuild all of it.
- A `.cynfi` file saved with `refineEngineMotionVectors = false` is refused by earlier versions; every other file is unchanged. Existing models load and work without retraining.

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
