// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynfi {

struct HybridFlowResult {
    uint32_t width  = 0;
    uint32_t height = 0;

    std::vector<Float2> flow0To1; // Full-res hybrid F_{0->1} (pixels)
    std::vector<Float2> flow1To0; // Full-res hybrid F_{1->0} (pixels)
    std::vector<float>  fbErr0;   // Forward-backward consistency error at frame 0 (pixels)
    std::vector<float>  fbErr1;   // Forward-backward consistency error at frame 1 (pixels)
    std::vector<float>  photoWeight0; // [0,1] how much photometric flow overrode MV at frame 0
    std::vector<float>  photoWeight1; // [0,1] how much photometric flow overrode MV at frame 1
    float exposureScale = 1.0f;       // computeExposureScale of the pair (copied to WarpResult)
    float maxFlowMagPx = 0.0f;        // max over pixels of max(|F01|, |F10|)

    // Reusable working buffers (pyramid flows, sanitized MVs, gate copies). Unspecified between calls.
    struct Scratch {
        std::vector<Float2> mv01, mv10;
        std::vector<Float2> f01_16, f01_8, f01_4;
        std::vector<Float2> f10_16, f10_8, f10_4;
        std::vector<Float2> gated01, gated10;
        std::vector<float>  rowMaxMag;
    } scratch;
};

// Computes 1/16 -> 1/8 -> 1/4 coarse-to-fine photometric flow, fuses with optional engine MVs
// where geometric MVs diverge from photometry (dynamic shadows, glossy reflections, particles),
// and produces bidirectional F_{0->1}, F_{1->0} + forward-backward consistency error maps.
void computeHybridOpticalFlowCpu(const CpuFrameInputs& inputs,
                                 const LumaPyramid& pyr0,
                                 const LumaPyramid& pyr1,
                                 const OpticalFlowConfig& cfg,
                                 HybridFlowResult& outFlow);

// Pixels where max(|F01|, |F10|) > limitPx (extrapolation guardrail, see extrapSafeFlowPx).
[[nodiscard]] uint32_t countFlowAbove(const HybridFlowResult& flow, float limitPx);

// Visualize 2D optical flow as HSV-like RGBA image for diagnostics / PPM export.
void visualizeFlowToRgba(std::span<const Float2> flow,
                         uint32_t width,
                         uint32_t height,
                         float maxMagPx,
                         std::vector<Float4>& outRgba);

} // namespace cynfi
