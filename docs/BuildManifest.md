# CyNFI build manifest

[Français](BuildManifest.fr.md)

What an engine that compiles CyNFI's sources itself needs to know (Cyngine does, and never reads
CyNFI's CMake). Kept up to date with each release; this one describes **CyNFI 0.2.0** with
**CyNNL 0.4.x**.

## Libraries and sources

| Library | Sources | Depends on | For the engine? |
|---|---|---|---|
| `cynfi_core` | `src/core/format.cpp`, `scene_cut.cpp`, `optical_flow.cpp`, `warp.cpp`, `neural_blend.cpp`, `ui_composite.cpp`, `session.cpp`, `synthetic_scene.cpp` | `cynnl_core` | yes |
| `cynfi_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_source.cpp` | `cynfi_core`, `cynnl_vk` | yes |
| `cynfi_vk_tools` | `src/vk/tools/device_helper.cpp`, `src/vk/tools/sync_helpers.cpp` | `cynfi_vk` | **no**: creates its own `VkInstance` / `VkDevice` (`StandaloneVkDevice`), submits and waits |
| `cynfi_train` | `src/train/trainer.cpp`; with Vulkan, `src/train/trainer_gpu.cpp` | `cynfi_core`; with Vulkan `cynfi_vk_tools` | **no**: offline training |
| `cynfi-train` (executable) | `src/train/main_cli.cpp` | `cynfi_train` | no |

Include directory: `include/`. Tool headers live in `include/cynfi/vk/tools/` and
`include/cynfi/train/`: the engine does not copy them. CMake generates nothing for the C++ code (no
generated version header).

`src/vk/programs.inc` is included by `src/vk/shader_source.cpp` (include directory `src/vk/`).

Tests: `tests/cpu/*.cpp` (`cynfi-tests-cpu`, 16 cases, no GPU, linked to `cynfi_train`) and
`tests/vulkan/main_vk_tests.cpp` (`cynfi-tests-vulkan`, 4 cases, linked to `cynfi_vk_tools` and,
when it exists, `cynnl_vk_headless`). Benchmarks: `bench/` (optional).

## 1. Files compiled with their own options

None. No SIMD kernel, no C source, nothing excluded on any platform.

## 2. Definitions

| Definition | Where | Value |
|---|---|---|
| `CYNFI_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` only | `0` (default when absent): the host gives the SPIR-V (`NfiSpirvLibrary`, `VkNfiSessionCreateInfo::shaderSource`). `1`: CyNFI's CMake embeds every program (generated `<name>_spv.hpp` and `cynfi_builtin_spirv.hpp`, useless to the engine) |
| `CYNFI_HAS_VULKAN` | `cynfi_train` and its users | `1` when the trainer has its GPU path; absent otherwise |
| `CYNFI_TOOLS_NFI_SPIRV_DIR`, `CYNFI_TOOLS_CYNNL_SPIRV_DIR` | `src/vk/tools/device_helper.cpp` | the build's `.spv` directories (tools only) |
| `NOMINMAX` | Windows, public | always |
| `_CRT_SECURE_NO_WARNINGS` | Windows, CyNFI sources | always (private) |
| `CYNGINE_BUILD_<TIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | set by the engine | CyNFI reads none of them; `assert` follows `NDEBUG` |

CyNFI has no trace macro: `CYINSIGHTLIB_ENABLED` changes nothing. No `#pragma warning`, and the
library code includes no third-party header directly (Vulkan and volk come through CyNNL).

## 3. Shader programs

Compiled at build time by `slangc` 2026.23.1; nothing is compiled at run time. The list is
`src/vk/programs.inc` (`cynfi::vk::nfiSpirvPrograms()` returns it at run time, with each program's
use). Every program:

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <entry point>
       -profile <profile> [-capability <c>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <name>.spv
```

The kernels import CyNNL's public modules (`cynnl`, `cynnl_inline_eval`,
`cynnl_inline_eval_coopvec`, `cynnl_coopvec`): CyNNL 0.4's `shaders/public` must be on the `-I` list.

The engine puts the files in `Shaders/CyNFI/` and gives them to each session:

```cpp
cynfi::vk::NfiSpirvLibrary spirv;                 // outlives the session
spirv.loadDirectory("Shaders/CyNFI", /*requireAll=*/true);
cynfi::vk::VkNfiSessionCreateInfo info{};
info.shaderSource = &spirv;                       // cynnl::vk::IShaderBinarySource
```

From memory: `NfiSpirvLibrary::add(name, words)` / `addBytes`. Any implementation of
`cynnl::vk::IShaderBinarySource` works. CyNNL's own programs still come from
`ExternalVkContext::shaderSource` (`cynnl::vk::SpirvLibrary`, `Shaders/CyNNL/`): the two lists are
separate.

| SPIR-V | Source (`shaders/kernels/`) | Entry point | Profile | Options | Use |
|---|---|---|---|---|---|
| `luma_down4.spv` | `luma_pyramid.slang` | `mainLumaDown4` | `spirv_1_5` | — | required |
| `luma_down2.spv` | `luma_pyramid.slang` | `mainLumaDown2` | `spirv_1_5` | — | required |
| `scene_cut_stats.spv` | `luma_pyramid.slang` | `mainSceneCutStats` | `spirv_1_5` | — | required |
| `flow_refine_level.spv` | `hybrid_flow.slang` | `mainRefineFlowLevel` | `spirv_1_5` | — | required |
| `flow_hybrid_fuse.spv` | `hybrid_flow.slang` | `mainHybridFlowFuse` | `spirv_1_5` | — | required |
| `flow_fb_gate.spv` | `hybrid_flow.slang` | `mainFlowFbGate` | `spirv_1_5` | — | required |
| `flow_fb_err.spv` | `hybrid_flow.slang` | `mainFlowFbErr` | `spirv_1_5` | — | required |
| `warp_clear.spv` | `warp_z.slang` | `mainWarpClear` | `spirv_1_5` | — | required |
| `warp_splat_key.spv` | `warp_z.slang` | `mainWarpSplatKey` | `spirv_1_5` | — | required |
| `warp_splat_index.spv` | `warp_z.slang` | `mainWarpSplatIndex` | `spirv_1_5` | — | required |
| `warp_resolve_win.spv` | `warp_z.slang` | `mainWarpResolveWin` | `spirv_1_5` | — | required |
| `warp_gather.spv` | `warp_z.slang` | `mainWarpGather` | `spirv_1_5` | — | required |
| `blend_analytical.spv` | `neural_blend_inline.slang` | `mainBlendAnalytical` | `spirv_1_5` | — | required |
| `blend_inline_fp16.spv` | `neural_blend_inline.slang` | `mainBlendInlineFp16` | `spirv_1_5` | — | required (common path) |
| `blend_inline_dp4a.spv` | `neural_blend_dp4a.slang` | `mainBlendInlineDp4a` | `spirv_1_6` | `-capability sm_6_4` | optional |
| `blend_inline_coopmat.spv` | `neural_blend_coopmat.slang` | `mainBlendInlineCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` | optional |
| `blend_inline_coopvec.spv` | `neural_blend_coopvec.slang` | `mainBlendInlineCoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` | optional |
| `ui_composite.spv` | `ui_composite.slang` | `mainCompositeUi` | `spirv_1_5` | — | required |
| `train_extract_features.spv` | `nfi_train_kernels.slang` | `mainExtractTrainFeatures` | `spirv_1_5` | — | training |
| `train_reconstruct.spv` | `nfi_train_kernels.slang` | `mainReconstructFromLogits` | `spirv_1_5` | — | training |
| `train_output_grad.spv` | `nfi_train_kernels.slang` | `mainComputeNfiOutputGrad` | `spirv_1_5` | — | training |

Use: without embedded SPIR-V, a missing **required** program makes `VkNfiSession::create` fail; a
missing **training** program makes it fail when `enableTraining` is set; a missing **optional**
program disables that blend path (`activeBackend()` says so). NVIDIA's CoopVec path
(`blend_inline_coopvec`) takes the driver a long time to compile the first time: give a pipeline
cache (`ExternalVkContext::pipelineCache`) the engine keeps between runs.

Slang reports `E39001` (overlapping explicit bindings) for the files that group several entry
points (`hybrid_flow.slang`, `warp_z.slang`, `luma_pyramid.slang`...): each entry point only uses its
own bindings, the warning has no effect; do not pass `-warnings-as-errors` for these files.

### Public module (imported by the host's shaders)

`shaders/public/cynfi.slang` (`import cynfi;`): feature extraction, reconstruction, UI composite.
It declares **no binding** (every buffer is a function parameter), imports nothing, and every name
starts with `cynfi` / `Cynfi` / `CYNFI`. Its structs only hold 4-byte scalars: the same layout in
std430 and in scalar layout. The test build checks it: `tests/vulkan` compiles
`shaders/tests/cyveyl_import_probe.slang`, which imports `cynnl` and `cynfi` with Cyveyl's options
(`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) and host bindings (set 3).

## 4. System libraries

| Platform | Libraries |
|---|---|
| Windows | none beyond CyNNL's |
| Linux | none beyond CyNNL's (`pthread`, `dl`) |

## 5. Dependencies

| Dependency | Version | Targets |
|---|---|---|
| CyNNL | **0.4.x** (checked with 0.4.0, commit `4b3812b`) | `cynnl_core` for `cynfi_core`; `cynnl_vk` for `cynfi_vk`; `cynnl_vk_headless` for the Vulkan tests when it exists |

Third-party code, in `third_party/` with its licence (see `third_party/README.md`): doctest 2.4.11
(tests only). Vulkan-Headers and volk come from CyNNL (Cyveyl's, 1.4.350, `VK_NO_PROTOTYPES`).
Configuring downloads nothing (`FETCHCONTENT_FULLY_DISCONNECTED=ON`).

## 6. Unity builds

See "Checks" below: `CMAKE_UNITY_BUILD=ON` is checked on `cynfi_core` and `cynfi_vk`.

## Engine conditions (what the code follows)

- **No submission, no wait** in `cynfi_vk`: every call records into the host's command buffer.
  Network upload, readback and reset: `prepareNetwork`, then `recordUploadNetwork` /
  `recordDownloadNetwork` + `applyDownloadNetwork` / `recordReinitializeNetwork`, with
  `StagingRange`s the host owns; scene-cut statistics: `recordSceneCutStatsReadback` +
  `decodeSceneCutStats`. The synchronous forms are in `cynfi_vk_tools`
  (`cynfi/vk/tools/sync_helpers.hpp`).
- **One context**: `VkNfiSession::create` takes the host's `cynnl::vk::VkContext` and creates none.
  Every Vulkan object goes through CyNNL, hence through `ExternalVkContext::allocationCallbacks`.
- **Threads**: none created. The CPU path parallelises with `cynnl::parallelFor`, which uses the
  host's executor (`cynnl::setParallelExecutor`).
- **Memory**: nothing is kept once the last session is destroyed (no singleton, no static
  container). The `VkNfiSession` object and `NfiSpirvLibrary` use `cynnl::setHostAllocator`; GPU
  memory of a session: `allocatedDeviceMemoryBytes()`. The CPU reference path (`CpuNfiSession`)
  keeps public `std::vector`s, freed with it.
- **Two paths**: chosen from what the `VkContext` enabled (CoopVec, then CoopMat, then FP16);
  `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` force the common path
  (FP16) for the whole context, `setBackend(Backend::GpuFp16)` for one session; `activeBackend()`
  and `backendName()` report it. A `.cynfi` file loads on both.
- **Determinism**: `setWeightsFrozen(true)` (no training step is recorded),
  `recordReinitializeNetwork(cmd, slot, staging, seed)`, `deterministicTraining` for reproducible
  training.
- **Conventions**: written at the top of `include/cynfi/vk/session.hpp` (pixels, depth 0 near
  1 far, motion in pixels in both directions, no world unit).

## Checks

Build with the engine's toolchain (Construction.md) and `-DCYNFI_CYNGINE_TIER=<Tier>` (`Debug`,
`Development`, `Test`, `Shipping`): it sets `CYNFI_CYNGINE_STRICT` (`/W4 /WX`, `/utf-8 /EHsc /Zi`,
`-ffp-contract=off -fno-fast-math`, `/MD`, `_ITERATOR_DEBUG_LEVEL=0`, position-independent code;
`-Wall -Wextra -Wpedantic -Werror`, `-fuse-ld=lld`, static libstdc++ on Linux), applies the tier to
CyNFI **and** to the CyNNL targets it configures (CyNNL refuses `CYNNL_CYNGINE_TIER` when it is not
the top-level project), and passes `CYNNL_CYNGINE_STRICT`. `-DCYNFI_EMBED_SPIRV=OFF` builds without
embedded SPIR-V (CyNNL follows unless `CYNNL_EMBED_SPIRV` is given); tools and tests then load the
`.spv` files from the build directories (`$CYNFI_SPIRV_DIR` / `$CYNNL_SPIRV_DIR` for others).

Checked for 0.2.0 (Clang 23.1.7, slangc 2026.23.1, CMake 4.5.1, Ninja):

| Platform | Tiers | CPU tests | Vulkan tests |
|---|---|---|---|
| Windows 10, engine toolchain | Debug, Development, Test, Shipping | 16/16 each | Development and Shipping: 4/4 on NVIDIA RTX 3090 (CoopVec, plus the forced common path) and AMD iGPU (CoopMat), Khronos validation on |
| Windows, `CMAKE_UNITY_BUILD=ON` + `CYNFI_EMBED_SPIRV=OFF` | Development | 16/16 | 4/4 on NVIDIA and AMD, validation on, SPIR-V loaded from files |
| Linux (WSL Ubuntu 24.04), engine toolchain | Debug, Development, Test, Shipping | 16/16 each | 4/4 each on llvmpipe (common path only) |

Windows Shipping link: with ThinLTO and `/DEBUG` (what `/Zi` in every tier implies), `lld-link`
23.1.7 did not finish the PDB of any CyNFI executable in 45 minutes, while the same link with
`/DEBUG:NONE` takes about 2 seconds. Other projects built with the same toolchain show the same
behaviour, so this is a toolchain matter, not CyNFI's; the Shipping results above come from links
with `/DEBUG:NONE` (objects unchanged). Libraries are not affected (no link step).
