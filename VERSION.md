# CyNFI 0.1.0

Source distribution. No Alpha, Beta or Stable designation is established, and no prebuilt application download is provided here.

## Included capabilities

- CPU and Vulkan interpolation/extrapolation, with ×2/×3/×4 and continuous fractions.
- CyNNL 0.3.x integration, analytical fallback and Tiny/Balanced/Ultra neural presets.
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
