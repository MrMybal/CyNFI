// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/optical_flow.hpp"
#include "cynfi/core/types.hpp"

#include <cstdint>
#include <vector>

namespace cynfi {

// Packed per-pixel metadata after Z-aware warping (matches GPU struct layout)
struct WarpAuxPixel {
    float depth0 = 1.0f;  // Warped depth from I0 (smaller = closer)
    float depth1 = 1.0f;  // Warped depth from I1 (smaller = closer)
    float valid0 = 0.0f;  // 1.0 if I0 splatted here, 0.0 otherwise
    float valid1 = 0.0f;  // 1.0 if I1 splatted here, 0.0 otherwise
    float fbErr0 = 0.0f;  // Warped FB error from frame 0
    float fbErr1 = 0.0f;  // Warped FB error from frame 1
    float flowMag = 0.0f; // Local motion magnitude (pixels)
    float photoW  = 0.0f; // Photometric override weight (shadow/reflection hint)
};
static_assert(sizeof(WarpAuxPixel) == 32);

struct WarpResult {
    uint32_t width  = 0;
    uint32_t height = 0;

    std::vector<Float4>       warp0; // I0 warped to target time
    std::vector<Float4>       warp1; // I1 warped to target time
    // Where neither frame lands (valid0 = valid1 = 0) both hold the same last-resort colour: the
    // source frames read along the pixel's own motion, clamped to the frame.
    std::vector<WarpAuxPixel> aux;   // Per-pixel depth, validity, FB error, motion magnitude

    // Exposure scale of the frame pair (HybridFlowResult::exposureScale): applied to the colours the
    // network sees, never to warp0 / warp1 or to the output.
    float exposureScale = 1.0f;

    // Reusable working buffers of the CPU warp (kept here so a session reuses them every frame
    // instead of reallocating ~15 W*H arrays). Contents are unspecified between calls.
    struct Scratch {
        std::vector<Float2>   disp0, disp1;
        std::vector<uint32_t> zKey, winIdx;
        std::vector<float>    d0, v0, fb0, mag0, pw0;
        std::vector<float>    d1, v1, fb1, mag1, pw1;
    } scratch;
};

// Interpolation Z-aware bidirectional warp:
//   Projects I0 forward by +t * F_{0->1} and I1 backward by +(1-t) * F_{1->0}
//   with deterministic closest-Z splatting (foreground always over background)
//   followed by clean bilinear gather.
// Splat order: smallest depth wins (exact float compare; NaN depth = far); ties, and frames
// without depth (then the lowest forward-backward error wins), go to the lowest source pixel
// index. Depth is used only when both depth0 and depth1 are supplied. Identical on the GPU.
void bidirWarpZCpu(const CpuFrameInputs& inputs,
                   const HybridFlowResult& flow,
                   float t,
                   const WarpConfig& cfg,
                   WarpResult& outWarp);

// Extrapolation Z-aware forward warp (zero added latency):
//   Projects I1 forward by +dt * (-F_{1->0}) (+ optional acceleration from mvPrev1To0)
//   and secondary reprojection of I0 by +(1+dt) * F_{0->1} to fill revealed background.
void extrapWarpZCpu(const CpuFrameInputs& inputs,
                    const HybridFlowResult& flow,
                    float dt,
                    const WarpConfig& cfg,
                    WarpResult& outWarp);

} // namespace cynfi
