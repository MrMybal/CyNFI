---
id: build
title: Build and integrate
description: Configure CPU or Vulkan and select the CMake targets.
section: Getting started
order: 1
revision: 3
parent: overview
---

## Requirements {#requirements}

Use CMake 3.24+, Ninja, a C++20 compiler and CyNNL 0.4.x. Windows needs an x64 Visual Studio developer shell for MSVC. Linux needs a C++20 toolchain. Configuration downloads nothing: doctest is in `third_party/`, and CyNNL ships the Vulkan headers and volk and resolves the pinned slangc. For an engine build, add `-DCYNFI_CYNGINE_TIER=<Debug|Development|Test|Shipping>` with the engine toolchain file (see `docs/BuildManifest.md`). Windows and Linux are CI targets; other platforms need separate validation.

## CPU build {#cpu-build}

The CyNNL repository is currently private. Obtain source access or use an installed CyNNL 0.4 package as described below. GitHub Actions uses the `CYNNL_TOKEN` repository secret for access to this dependency.

CyNNL 0.3 and earlier are incompatible. These clone commands require the pinned 0.4 commit to be available remotely. Until it is published, use a local CyNNL 0.4 checkout through `CYNNL_DIR` or an installed 0.4 package. Remote CI depends on that publication.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 4b3812b8ad0faa3276dbea9f70422735d066866f
git clone https://github.com/MrMybal/CyNFI.git
cd CyNFI
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

`cpu-debug` selects a debug configuration. CPU-only compilation needs no Vulkan SDK or GPU. Executable paths use `.exe` on Windows.

## Vulkan build {#gpu-build}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
./build/vk-release/tests/vulkan/cynfi-tests-vulkan --validation
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

The runtime needs Vulkan 1.3 and the features used by the selected backend. CyNNL resolves Slang and Vulkan dependencies. `--validation` also needs the Khronos validation layer. Build-only hosted CI cannot establish runtime GPU compatibility.

## CMake integration {#targets}

```cmake
set(CYNFI_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNFI)
add_executable(my-app main.cpp)
target_link_libraries(my-app PRIVATE cynfi::core)
```

Set `CYNNL_DIR` to the CyNNL 0.4 source directory, or select `CYNFI_USE_INSTALLED_CYNNL=ON` and configure `CMAKE_PREFIX_PATH` for an installed package. If the parent already defines `cynnl::core`, CyNFI reuses it.

| Target | Purpose |
| --- | --- |
| `cynfi::core` | CPU sessions, flow, warp, model serialization |
| `cynfi::train` | Training; links the core and optional GPU implementation |
| `cynfi::vk` | Optional Vulkan session; also requires `cynnl::vk` |
| `cynfi-train` | Command-line trainer |
| `cynfi-tests-cpu`, `cynfi-tests-vulkan` | CPU tests and optional GPU parity tests |
| `cynfi-bench` | Optional Vulkan benchmark |

Top-level builds enable tests, CLI and benchmarks by default; as a subdirectory these default to off. `CYNFI_ENABLE_VULKAN` defaults to on in either case. Override `CYNFI_BUILD_TESTS`, `CYNFI_BUILD_CLI` and `CYNFI_BUILD_BENCHMARKS` as needed.
