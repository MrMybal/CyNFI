---
id: troubleshooting
title: Troubleshooting
description: Resolve configuration errors, unsupported backends and visible artifacts.
section: Reference
order: 7
revision: 3
parent: overview
---

## Configuration fails {#configure}

If CMake reports a missing or incompatible CyNNL, set `CYNNL_DIR` to a 0.4.x source checkout containing `CMakeLists.txt`. For installed packages, select `CYNFI_USE_INSTALLED_CYNNL=ON` and set `CMAKE_PREFIX_PATH`. A successful configuration exposes `cynnl::core` and, for GPU builds, `cynnl::vk`.

If slangc is not found, set `CYNNL_SLANGC_PATH` or check CyNNL's Slang configuration. With `CYNFI_EMBED_SPIRV=OFF`, a session whose `shaderSource` lacks a required program fails with `Unsupported`; load the directory given by `CYNFI_SPIRV_OUTPUT_DIR`. Use the CPU preset to work without Vulkan. Do not turn a failed dependency checkout into a skipped successful build.

## A call returns InvalidArgument {#arguments}

Check frame dimensions, span sizes, finite fractions, configuration ranges and GPU buffer alignment. Optional inputs must be empty or complete. `searchRadiusCoarse` cannot exceed 8. Read the status message, correct the argument, and retry with a fresh command buffer after a GPU recording error.

## A backend is unavailable {#backend}

Check whether the requested backend belongs to the CPU or GPU session, whether the corresponding network is loaded, and whether the device exposes the required Vulkan features. Try `Analytical` as a baseline, then a supported neural path. Inspect the active backend and diagnostic flags rather than assuming Auto always chooses the same implementation.

## Ghosting or incorrect movement {#artifacts}

Check motion-vector direction and pixel units, linear depth, matching frame dimensions and overlay alpha mode. Check scene cut and extrapolation guardrail diagnostics. Compare with the analytical backend, inspect occlusion regions and evaluate on held-out content. Extrapolation cannot recover every newly visible detail; increasing a multiplier does not add real observations.

## Profile a slow integration {#performance}

Prepare flow once for each real pair, reuse it for all generated fractions, and avoid synchronous readbacks in the frame loop. Stable frame IDs enable luminance-pyramid reuse, on CPU and GPU. On GPU, measure the four stage intervals independently. Compare analytical and neural paths with the same input and resolution.

## Report a problem {#report}

Use the [issue tracker](https://github.com/MrMybal/CyNFI/issues). Include a minimal reproduction, CyNFI/CyNNL versions, compiler, OS, dimensions, backend, device/driver when relevant, and the error text. Remove private input data and machine-specific paths from attachments.
