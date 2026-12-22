---
id: training
title: Train and evaluate
description: Train a model with held-out sequences and interpret the results.
section: Workflows
order: 5
revision: 3
parent: overview
---

## Train a model {#train}

Build the CLI, then run this small CPU experiment from the repository root:

```sh
./build/cpu-release/cynfi-train --backend cpu --mode both --preset tiny --epochs 2 --seqs 2 --val-seqs 1 --width 64 --height 36 --out build/tiny.cynfi
```

For Vulkan training, use the `vk-release` executable and `--backend gpu`; `--device` selects a device index. Windows executables have the `.exe` suffix. The output package contains the requested interpolation and/or extrapolation network. The trainer generates its own synthetic 3D sequences; it is not a video-dataset importer.

## Options {#options}

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend auto\|gpu\|cpu` | `auto` | Training implementation |
| `--mode interp\|extrap\|both` | `both` | Networks to train |
| `--preset tiny\|balanced\|ultra` | `balanced` | 2×16, 2×32 or 3×64 hidden layers |
| `--epochs` | `20` | Epoch count |
| `--seqs` | `6` | Training sequences |
| `--val-seqs` | `2` | Held-out sequences; zero disables held-out evaluation |
| `--width`, `--height` | `256`, `144` | Synthetic image dimensions |
| `--scales` | `1` | Resolution multiples, e.g. `1,2,4`: sequence *s* uses scale *s* modulo the count |
| `--lr` | `0.004` | Adam learning rate, finite and positive |
| `--device` | `-1` | Automatic GPU selection or a nonnegative index |
| `--out` | `cynfi_model.cynfi` | Output model file |

## Cover the target resolutions {#resolutions}

The network only sees a few pixels around the output pixel. A model trained at 256×144 alone loses quality at 1080p. Mix resolutions with `--scales`, with enough sequences for each one and enough epochs:

```sh
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

This takes several minutes on a desktop GPU and keeps the samples in RAM (about 3 GB here; adding a 1080p scale takes much more). Every held-out window is evaluated at each scale. Exposure needs no such mix: network inputs are already [exposure-normalized](doc:pipeline#exposure).

## Understand the result {#evaluation}

Training reports loss, time, backend, analytical quality and neural quality. Keep training-set and held-out figures separate. The held-out windows never participate in weight updates; they remain synthetic and do not establish generalization to real games. Compare interpolation and extrapolation separately, including disocclusions, shading changes and UI.

The custom loss differentiates visibility sigmoid and kernel softmax through reconstruction, Charbonnier color error and a four-neighbor spatial gradient term. CyNNL 0.4 consumes the output gradient through its external-loss training API. Presets use 32 input features, 10 output logits, Adam and EMA weights.

## Measure GPU stages {#benchmark}

```sh
./build/vk-release/bench/cynfi-bench --device 0 --iters 15 --model build/model.cynfi --dump-images build/ppm_dumps
```

The benchmark uses GPU timestamp queries and can export PPM comparisons. Record device, resolution, preset, backend and frame multiplier with results. Flow preparation can be shared across generated frames, so per-frame time changes with ×2/×3/×4. An analytical backend removes neural evaluation, not the cost of flow, warp and composition.
