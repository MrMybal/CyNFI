<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (open downloaded HTML)</a><br>
      <a href="https://github.com/MrMybal/CyNFI">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNFI</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.2.0</strong></a><br><strong>Source distribution</strong></p>
      <p><sub>C++20 · CPU / Vulkan 1.3 optional</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNFI — Cy Neural Frame Interpolation</h1>

CyNFI is an engine-independent C++20 library for developers integrating frame interpolation and extrapolation into a renderer. It combines engine motion vectors, photometric optical flow, depth-aware warping and a small neural network built on [CyNNL 0.4](https://github.com/MrMybal/CyNNL).

> **0.2.0 · Source distribution**
>
> Build the library and training tools from source. No Alpha, Beta or Stable designation has been established. Read the [version notes and limitations](VERSION.md).

[![Synthetic scene reconstructed by CyNFI at interpolation fraction 0.5](assets/screenshots/interpolation.png)](assets/screenshots/interpolation.png)

## About CyNFI

Give CyNFI two rendered frames and optionally their depth, motion vectors and separate HUD overlay. Generate one frame at any supported fraction, or produce the intermediate frames for ×2, ×3 and ×4 output. Interpolation uses both endpoints; extrapolation predicts after the latest endpoint without waiting for another rendered frame. “Zero latency” refers to that scheduling choice: computation still takes time.

Start with the analytical CPU backend, then load trained `.cynfi` models or integrate the Vulkan session into your command buffers. The supplied synthetic scene and trainer support local experiments without Python, PyTorch or CUDA.

## Features

- Scene cut detection, hybrid geometric/photometric flow and bidirectional consistency checks.
- Results independent of the exposure and the units of the input colors.
- Deterministic closest-depth splatting, bilinear gathering and depth-aware hole refinement.
- Neural visibility and normalized 3×3 kernels, with an analytical fallback.
- `Tiny` (2×16), `Balanced` (2×32) and `Ultra` (3×64) presets; 32 inputs and 10 outputs.
- CPU FP32, FP16 and DP4a paths; optional Vulkan FP16, DP4a, cooperative matrix and cooperative vector paths, depending on the device.
- Separate straight or premultiplied HUD composition, multi-resolution CPU/GPU training and versioned model packages.
- Searchable English/French HTML manual, readable from local files, generated with **CyDoc 0.2.0**.

---

## Installation

This repository distributes source code. Use a C++20 compiler, CMake 3.24+, Ninja and CyNNL **0.4.x**. The CPU build needs no Vulkan SDK or GPU. Windows and Linux are the configured CI targets; other platforms require their own validation.

CyNNL is currently a private repository; source builds require access to it or an installed CyNNL 0.4 package. GitHub Actions needs a `CYNNL_TOKEN` repository secret with read access to that dependency.

CyNNL 0.3 and earlier are incompatible. The clone instructions below require the pinned 0.4 commit to be available remotely. Until it is published, point `CYNNL_DIR` at a local CyNNL 0.4 checkout or use an installed 0.4 package; remote CI remains dependent on that publication.

For GPU execution, use a Vulkan 1.3 device and compatible driver. CyNNL supplies the Slang compiler, Vulkan headers and volk during configuration; nothing else is downloaded (doctest is in `third_party/`). Optional accelerated backends require their corresponding device features.

Download or clone the full repository to read the manual: open `Documentation/Documentation.html` with its adjacent `DocData/` directory. GitHub's file viewer displays HTML source rather than running this reader.

## Source, build and required libraries

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 4b3812b8ad0faa3276dbea9f70422735d066866f
git clone https://github.com/MrMybal/CyNFI.git
cd CyNFI
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

On Windows, run these commands from an x64 Visual Studio developer shell. To reproduce an engine build (Clang 23.1.7, `/W4 /WX`, one of the four tiers), add `-DCYNFI_CYNGINE_TIER=Development` with the engine toolchain file; see the [build manifest](docs/BuildManifest.md).

<details>
<summary>Vulkan build, training and integration</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
./build/vk-release/tests/vulkan/cynfi-tests-vulkan --validation
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

Windows executables use the `.exe` suffix. The validation command needs the Khronos validation layer. For CPU training, use `./build/cpu-release/cynfi-train --backend cpu` with the same model options.

Consumers use `add_subdirectory()` and link `cynfi::core` or `cynfi::vk` (runtime: records into your command buffers, never submits or waits). `cynfi::vk_tools` (standalone device, synchronous helpers) and `cynfi::train` (offline trainer) are for tools and tests. `-DCYNFI_EMBED_SPIRV=OFF` leaves the SPIR-V out of the library: give it with `VkNfiSessionCreateInfo::shaderSource` (`NfiSpirvLibrary::loadDirectory`). An installed CyNNL 0.4 package can be selected with `-DCYNFI_USE_INSTALLED_CYNNL=ON` and `CMAKE_PREFIX_PATH`. See the [build guide](Documentation/Documentation.html#/en/build), [CPU integration](Documentation/Documentation.html#/en/cpu) and [Vulkan integration](Documentation/Documentation.html#/en/vulkan).

</details>

---

## License

CyNFI uses the [MIT license](LICENSE). Retain applicable notices when distributing dependencies or the generated manual.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4](https://github.com/MrMybal/CyNNL) | [MIT](.CyDocBuild/assets/licenses/CyNNL.txt) | Neural inference and training; required C++ dependency |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](.CyDocBuild/assets/licenses/doctest.txt) | Tests only |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.350) | [MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.350/LICENSES) | Optional Vulkan build headers |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](.CyDocBuild/assets/licenses/volk.txt) | Optional Vulkan runtime loader |
| [Slang](https://github.com/shader-slang/slang) | [MIT / component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Build-time shader compiler, supplied by CyNNL |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Manual compilation, highlighting and bundling; no C++ runtime dependency |

The table indexes the main components and does not replace their complete license notices.

## References

- [English manual — open the downloaded HTML](Documentation/Documentation.html#/en/overview)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNFI)
- [Issue tracker](https://github.com/MrMybal/CyNFI/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL)
