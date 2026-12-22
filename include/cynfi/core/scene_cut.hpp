// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynfi {

struct LumaPyramid {
    uint32_t fullW = 0, fullH = 0;
    uint32_t w4 = 0,  h4 = 0;  // 1/4 resolution
    uint32_t w8 = 0,  h8 = 0;  // 1/8 resolution
    uint32_t w16 = 0, h16 = 0; // 1/16 resolution

    std::vector<float> luma4;
    std::vector<float> luma8;
    std::vector<float> luma16;
};

// The luma statistics are averages of the 1/16 luma limited to kSceneCutMaxLuma / exposureScale (non
// finite: 0), in the units of the input colours.
struct SceneCutStats {
    float meanLuma0      = 0.0f;
    float meanLuma1      = 0.0f;
    float meanLumaDiff   = 0.0f;
    float rawLumaSad     = 0.0f;
    float warpedLumaSad  = 0.0f;
    float mvDivergence   = 0.0f;
    float maxFlowMagPx   = 0.0f; // largest motion of the frame, one pixel is enough (information only)
    bool  isSceneCut     = false;
    float exposureScale  = 1.0f; // computeExposureScale of the pair; the luma fields above are not scaled
    // Pixels moving by more than extrapSafeFlowPx, in either direction of the hybrid flow: the
    // extrapolation guardrail compares them with extrapMaxUnsafePixels. Counted with the WarpConfig of
    // the flow stage (recordPrepareFlow on the GPU).
    uint32_t unsafeFlowPixels = 0;
};

void buildLumaPyramidCpu(std::span<const Float4> rgba,
                         uint32_t width,
                         uint32_t height,
                         LumaPyramid& outPyr);

// Scale that brings a frame pair to kExposureRefLuma: kExposureRefLuma / exp(sum(w ln Y) / sum(w))
// over the 1/16 luma of both frames, w = Y^(1/4). Multiplying both frames by k divides it by k. The
// weight keeps black areas and small very bright highlights from dominating. 1 for a black pair.
[[nodiscard]] float computeExposureScale(const LumaPyramid& pyr0, const LumaPyramid& pyr1);

[[nodiscard]] SceneCutStats detectSceneCutCpu(const LumaPyramid& pyr0,
                                              const LumaPyramid& pyr1,
                                              std::span<const Float2> mv0To1,
                                              std::span<const Float2> mv1To0,
                                              const SceneCutConfig& cfg);

} // namespace cynfi
