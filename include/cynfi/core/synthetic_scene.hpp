// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"

#include <cstdint>
#include <vector>

namespace cynfi {

struct SyntheticFrameData {
    uint32_t width  = 0;
    uint32_t height = 0;
    float    time   = 0.0f;

    std::vector<Float4>  color;               // Linear RGB + A=1
    std::vector<float>   depth;               // Linear depth in [0=near, 1=far]
    std::vector<Float2>  mvToNext;            // Exact geometric pixel displacement to (time + dtStep)
    std::vector<Float2>  mvToPrev;            // Exact geometric pixel displacement to (time - dtStep)
    std::vector<Float4>  uiOverlay;           // Crisp HUD reticle + corner telemetry bars (RGBA)
    std::vector<uint8_t> shadowReflMask;      // 1 on dynamic moving cast shadow or glossy reflection pixels
    std::vector<uint8_t> foregroundMask;      // 1 on fast moving foreground occluder
};

struct SyntheticSceneConfig {
    uint32_t width  = 256;
    uint32_t height = 144;
    float    frameDt = 1.0f;       // Time delta between consecutive real frames (I0 -> I1)
    bool     includeHud = true;
    bool     sceneCutAlt = false;  // When true, switches to an alternate camera/palette (hard scene cut!)
};

// High-frequency analytical 3D scene generator:
//   - Moving panning/dollying camera (creates screen-border disocclusions in Extrapolation)
//   - Richly textured 3D room (checker/brick floor & back wall)
//   - Fast moving foreground textured box/capsule (creates large disocclusions)
//   - Orbiting dynamic light casting a sharp moving shadow across the floor/wall
//     (where geometric MVs alone fail -> proves HybridOpticalFlow!)
//   - Glossy reflective sphere reflecting a moving bright colorful orb & room
//     (where geometric MVs reflect sphere rigid motion, NOT moving reflection!)
//   - Crisp HUD reticle & corner bars in separate uiOverlay buffer
[[nodiscard]] SyntheticFrameData renderSyntheticScene3D(float time, const SyntheticSceneConfig& cfg);

// Computes ground-truth disocclusion mask between frame0 and frame1 warped to targetTime:
// marks pixels near moving foreground trailing/leading disocclusion edges.
[[nodiscard]] std::vector<uint8_t> computeDisocclusionMask(const SyntheticFrameData& frame0,
                                                           const SyntheticFrameData& frame1,
                                                           const SyntheticFrameData& gtTarget);

} // namespace cynfi
