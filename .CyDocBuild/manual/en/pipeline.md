---
id: pipeline
title: Inputs and pipeline
description: Supply colors, depth, motion vectors and HUD data consistently.
section: Integration
order: 2
revision: 3
parent: overview
---

## Input contract {#inputs}

`CpuFrameInputs` contains `width`, `height`, required `color0` and `color1`, and optional `depth0`, `depth1`, `mv0To1`, `mv1To0`, `mvPrev1To0` and `uiOverlay`. Required spans and output contain `width × height` pixels. Each optional span is empty or has exactly that size. Vulkan uses equivalent `BufferSlice` views.

| Data | Layout and convention |
| --- | --- |
| Colors / output / UI | `Float4`, RGBA32F, 16 bytes per pixel |
| Depth | `float`, linear 0 near to 1 far |
| Motion vectors | `Float2`, pixel displacement, 8 bytes per pixel; direction follows the field name |
| `uiPremultiplied` | Whether the separate overlay colors have premultiplied alpha |

Use matching coordinates and dimensions for both frames and optional inputs. Exclude HUD elements from the scene colors if compositing them separately. A conventional reversed/nonlinear depth buffer must be converted to the expected linear depth representation.

Motion vectors that are NaN/Inf become zero; finite vectors are clamped to ±8192 pixels. Blend feature colors are limited to ±65000 for FP16 safety. Nonfinite neural output falls back to the analytical blend for that pixel. Fractions must be finite and are clamped to [0,1] for interpolation or [0,1.5] for extrapolation. These guards do not correct inconsistent input conventions.

## Exposure {#exposure}

Colors are linear and can use any exposure or unit. Each frame pair gets one scale, computed on the 1/16 luminance of both frames (`SceneCutStats::exposureScale`), that brings it to a reference level. Scene-cut thresholds, photometric matching costs and the colors the network reads use that scale. Output colors are never rescaled: multiplying both inputs by a factor multiplies the output by the same factor. Both frames of a pair must share the same exposure.

Scene-cut statistics limit the luminance of each 1/16 cell to 2 exposure-normalized units (`kSceneCutMaxLuma`), so that a sun or a muzzle flash crossing the screen is not taken for a cut.

## Processing stages {#stages}

1. Build a luminance pyramid and detect scene cuts. Cut handling selects an endpoint rather than blending unrelated scenes.
2. Combine engine motion with coarse-to-fine photometric refinement at 1/16, 1/8, 1/4 and full resolution, then apply bidirectional consistency checks. When the engine supplies motion vectors in both directions, `OpticalFlowConfig::refineEngineMotionVectors = false` skips the photometric search: much cheaper, but moving shadows and reflections then follow the geometry.
3. Warp with closest-depth splatting. The depth/error key wins first, then the smallest source index breaks ties, making the winner deterministic. Gather warped samples bilinearly.
4. Estimate visibility and a normalized depth-aware 3×3 refinement kernel, using a trained network or analytical weights.
5. Composite the separate UI overlay.

In extrapolation, a frame that moves too fast falls back to I1: the guardrail triggers when more than 1 % of the pixels move by more than `WarpConfig::extrapMaxSafeFlowPx`. This value is in pixels of a 1920 pixel wide frame: the default of 140 means 93 px at 1280 and 280 px at 3840. A few corrupt vectors do not trigger it. Where neither frame covers a pixel, the output continues the edge of the frame along the motion.

The neural features have 32 components. Ten output logits represent one visibility value after sigmoid and nine kernel weights after softmax. The reconstructed color is a convex combination of warped samples; it cannot invent missing scene detail.

## Compare outputs {#comparison}

These are real synthetic-scene exports produced by the benchmark, converted losslessly from PPM to PNG. They illustrate one scene, not a general quality guarantee.

```image
{"id":"interpolation","src":"assets/interpolation.png","compare":"assets/linear-blend.png","labels":["CyNFI interpolation","Linear blend"],"alt":"Moving objects, floor, shadow and HUD in a synthetic scene","controls":"minimal"}
```

Use the comparison handle to inspect the generated image and a simple linear blend. Evaluate newly visible regions, moving shadows, reflections and HUD separately with your own renderer.
