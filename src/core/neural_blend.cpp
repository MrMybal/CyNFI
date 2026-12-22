// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/neural_blend.hpp"

#include <algorithm>
#include <cmath>

namespace cynfi {

namespace {

inline float sigmoidSafe(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline Float3 toFloat3(const Float4& c) noexcept {
    return {c.r, c.g, c.b};
}

// Exposure-normalised network input colour (cynfiFeatureColor in cynfi.slang).
inline Float3 featureColor(const Float3& c, float exposureScale) noexcept {
    const auto f = [exposureScale](float v) {
        return std::clamp(v * exposureScale, -kMaxFeatureColor, kMaxFeatureColor);
    };
    return {f(c.x), f(c.y), f(c.z)};
}

inline float luma3(const Float3& c) noexcept {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

inline Float3 lerp3(const Float3& a, const Float3& b, float t) noexcept {
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
}

// Compute analytical visibility prior m in [0,1] and base color + effective depth for a single warped pixel.
struct PixelBaseInfo {
    Float3 color{};
    float  depth = 1.0f;
    float  visM  = 0.5f;
    bool   valid = false;
};

PixelBaseInfo evaluatePixelBase(const WarpResult& warp,
                                uint32_t idx,
                                float tOrDt,
                                GenerationMode mode,
                                const WarpConfig& warpCfg) noexcept {
    const WarpAuxPixel& a = warp.aux[idx];
    const Float3 c0 = toFloat3(warp.warp0[idx]);
    const Float3 c1 = toFloat3(warp.warp1[idx]);
    const bool v0 = (a.valid0 > 0.5f);
    const bool v1 = (a.valid1 > 0.5f);

    PixelBaseInfo info{};
    if (mode == GenerationMode::Interpolation) {
        if (v0 && v1) {
            info.valid = true;
            const float zDiff = a.depth0 - a.depth1;
            if (zDiff < -warpCfg.depthOcclusionEps) {
                // Frame 0 is significantly closer (foreground)
                info.visM = 0.05f;
                info.depth = a.depth0;
            } else if (zDiff > warpCfg.depthOcclusionEps) {
                // Frame 1 is significantly closer (foreground)
                info.visM = 0.95f;
                info.depth = a.depth1;
            } else {
                const float w0 = (1.0f - tOrDt) / (1.0f + a.fbErr0);
                const float w1 = tOrDt / (1.0f + a.fbErr1);
                info.visM = w1 / std::max(w0 + w1, 1e-6f);
                info.depth = std::min(a.depth0, a.depth1);
            }
            info.color = lerp3(c0, c1, info.visM);
        } else if (v0) {
            info.valid = true;
            info.visM = 0.0f;
            info.depth = a.depth0;
            info.color = c0;
        } else if (v1) {
            info.valid = true;
            info.visM = 1.0f;
            info.depth = a.depth1;
            info.color = c1;
        } else {
            info.valid = false;
            info.visM = tOrDt;
            info.depth = 1.0f;
            info.color = {0.0f, 0.0f, 0.0f};
        }
    } else {
        // Extrapolation: I1 (warp1) is primary; I0 (warp0) is secondary background support
        if (v1 && v0) {
            info.valid = true;
            if (a.depth1 <= a.depth0 + warpCfg.depthOcclusionEps) {
                // Trust closer primary I1; only small secondary blend if consistent
                const float secW = (std::fabs(a.depth1 - a.depth0) <= warpCfg.depthOcclusionEps)
                                 ? std::clamp(a.fbErr1 * 0.08f, 0.0f, 0.25f)
                                 : 0.0f;
                info.visM = 1.0f - secW;
                info.depth = a.depth1;
            } else {
                // I0 landed closer than I1
                info.visM = 0.15f;
                info.depth = a.depth0;
            }
            info.color = lerp3(c0, c1, info.visM);
        } else if (v1) {
            info.valid = true;
            info.visM = 1.0f;
            info.depth = a.depth1;
            info.color = c1;
        } else if (v0) {
            info.valid = true;
            info.visM = 0.0f;
            info.depth = a.depth0;
            info.color = c0;
        } else {
            info.valid = false;
            info.visM = 0.5f;
            info.depth = 1.0f;
            info.color = {0.0f, 0.0f, 0.0f};
        }
    }
    return info;
}

// Depth-aware background-only spatial gather around (x, y) at a given stride.
// Rejects foreground neighbors when preferBackground == true so moving foreground never stretches into holes!
struct ScaleGatherResult {
    Float3 color{};
    float  validFrac = 0.0f;
    float  minDepth  = 1.0f;
    float  maxDepth  = 0.0f;
    float  lumaVar   = 0.0f;
    std::array<PixelBaseInfo, 9> samples{};
};

ScaleGatherResult gatherNeighborhood3x3(const WarpResult& warp,
                                        uint32_t x,
                                        uint32_t y,
                                        int32_t stride,
                                        bool preferBackground,
                                        float tOrDt,
                                        GenerationMode mode,
                                        const WarpConfig& warpCfg) noexcept {
    ScaleGatherResult res{};
    uint32_t validCnt = 0;
    float maxZ = 0.0f;
    float minZ = 1.0f;

    uint32_t k = 0;
    for (int32_t oy = -1; oy <= 1; ++oy) {
        const int32_t ny = std::clamp(static_cast<int32_t>(y) + oy * stride,
                                      0, static_cast<int32_t>(warp.height - 1u));
        for (int32_t ox = -1; ox <= 1; ++ox) {
            const int32_t nx = std::clamp(static_cast<int32_t>(x) + ox * stride,
                                          0, static_cast<int32_t>(warp.width - 1u));
            const uint32_t nIdx = static_cast<uint32_t>(ny) * warp.width + static_cast<uint32_t>(nx);
            res.samples[k] = evaluatePixelBase(warp, nIdx, tOrDt, mode, warpCfg);
            if (res.samples[k].valid) {
                ++validCnt;
                maxZ = std::max(maxZ, res.samples[k].depth);
                minZ = std::min(minZ, res.samples[k].depth);
            }
            ++k;
        }
    }

    res.validFrac = static_cast<float>(validCnt) * (1.0f / 9.0f);
    res.minDepth = (validCnt > 0u) ? minZ : 1.0f;
    res.maxDepth = (validCnt > 0u) ? maxZ : 1.0f;
    if (validCnt == 0u) {
        return res;
    }

    float sumW = 0.0f;
    Float3 sumC{0.0f, 0.0f, 0.0f};
    float sumL = 0.0f;
    float sumL2 = 0.0f;
    const float bgThresh = maxZ - warpCfg.depthOcclusionEps;

    for (uint32_t i = 0; i < 9u; ++i) {
        if (!res.samples[i].valid) continue;
        float w = 1.0f;
        if (preferBackground && res.samples[i].depth < bgThresh) {
            w = 0.02f;
        }
        sumC.x += w * res.samples[i].color.x;
        sumC.y += w * res.samples[i].color.y;
        sumC.z += w * res.samples[i].color.z;
        const float l = luma3(res.samples[i].color);
        sumL += w * l;
        sumL2 += w * l * l;
        sumW += w;
    }

    if (sumW > 1e-6f) {
        const float invW = 1.0f / sumW;
        res.color = {sumC.x * invW, sumC.y * invW, sumC.z * invW};
        const float meanL = sumL * invW;
        res.lumaVar = std::sqrt(std::max(0.0f, sumL2 * invW - meanL * meanL));
    }
    return res;
}

// Fast 5-tap cross gather at stride 2 (reuses center sample -> only 4 VRAM reads instead of 9!)
ScaleGatherResult gatherCross5Stride2(const WarpResult& warp,
                                      uint32_t x,
                                      uint32_t y,
                                      const PixelBaseInfo& centerSample,
                                      bool preferBackground,
                                      float tOrDt,
                                      GenerationMode mode,
                                      const WarpConfig& warpCfg) noexcept {
    ScaleGatherResult res{};
    static constexpr int32_t kOx[4] = {-2, 2, 0, 0};
    static constexpr int32_t kOy[4] = {0, 0, -2, 2};

    PixelBaseInfo pts[5];
    pts[0] = centerSample;
    uint32_t validCnt = centerSample.valid ? 1u : 0u;
    float maxZ = centerSample.valid ? centerSample.depth : 0.0f;
    float minZ = centerSample.valid ? centerSample.depth : 1.0f;

    for (uint32_t i = 0; i < 4u; ++i) {
        const int32_t nx = std::clamp(static_cast<int32_t>(x) + kOx[i], 0, static_cast<int32_t>(warp.width - 1u));
        const int32_t ny = std::clamp(static_cast<int32_t>(y) + kOy[i], 0, static_cast<int32_t>(warp.height - 1u));
        const uint32_t nIdx = static_cast<uint32_t>(ny) * warp.width + static_cast<uint32_t>(nx);
        pts[1u + i] = evaluatePixelBase(warp, nIdx, tOrDt, mode, warpCfg);
        if (pts[1u + i].valid) {
            ++validCnt;
            maxZ = std::max(maxZ, pts[1u + i].depth);
            minZ = std::min(minZ, pts[1u + i].depth);
        }
    }

    res.validFrac = static_cast<float>(validCnt) * 0.2f;
    res.minDepth = (validCnt > 0u) ? minZ : 1.0f;
    res.maxDepth = (validCnt > 0u) ? maxZ : 1.0f;
    if (validCnt == 0u) return res;

    float sumW = 0.0f;
    Float3 sumC{0.0f, 0.0f, 0.0f};
    const float bgThresh = maxZ - warpCfg.depthOcclusionEps;
    for (uint32_t i = 0; i < 5u; ++i) {
        if (!pts[i].valid) continue;
        const float w = (preferBackground && pts[i].depth < bgThresh) ? 0.02f : 1.0f;
        sumC.x += w * pts[i].color.x;
        sumC.y += w * pts[i].color.y;
        sumC.z += w * pts[i].color.z;
        sumW += w;
    }
    if (sumW > 1e-6f) {
        const float invW = 1.0f / sumW;
        res.color = {sumC.x * invW, sumC.y * invW, sumC.z * invW};
    }
    return res;
}

// Wide radial background-only fallback for large disocclusion or screen-border holes.
Float3 gatherWideBackgroundFill(const WarpResult& warp,
                                uint32_t x,
                                uint32_t y,
                                float tOrDt,
                                GenerationMode mode,
                                const WarpConfig& warpCfg) noexcept {
    static constexpr int32_t kRadii[4] = {4, 8, 16, 32};
    static constexpr int32_t kDx[8]    = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int32_t kDy[8]    = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int32_t r : kRadii) {
        PixelBaseInfo found[8];
        uint32_t cnt = 0;
        float maxZ = 0.0f;
        for (uint32_t d = 0; d < 8u; ++d) {
            const int32_t nx = std::clamp(static_cast<int32_t>(x) + kDx[d] * r,
                                          0, static_cast<int32_t>(warp.width - 1u));
            const int32_t ny = std::clamp(static_cast<int32_t>(y) + kDy[d] * r,
                                          0, static_cast<int32_t>(warp.height - 1u));
            const uint32_t nIdx = static_cast<uint32_t>(ny) * warp.width + static_cast<uint32_t>(nx);
            const PixelBaseInfo p = evaluatePixelBase(warp, nIdx, tOrDt, mode, warpCfg);
            if (p.valid) {
                found[cnt++] = p;
                maxZ = std::max(maxZ, p.depth);
            }
        }
        if (cnt > 0u) {
            float sumW = 0.0f;
            Float3 sumC{0.0f, 0.0f, 0.0f};
            const float bgThresh = maxZ - warpCfg.depthOcclusionEps;
            for (uint32_t i = 0; i < cnt; ++i) {
                const float w = (found[i].depth >= bgThresh) ? 1.0f : 0.02f;
                sumC.x += w * found[i].color.x;
                sumC.y += w * found[i].color.y;
                sumC.z += w * found[i].color.z;
                sumW += w;
            }
            const float invW = 1.0f / std::max(sumW, 1e-6f);
            return {sumC.x * invW, sumC.y * invW, sumC.z * invW};
        }
    }
    // Nothing within 32 px: the warp left the continued frame edge in the hole (never black).
    return toFloat3(warp.warp1[static_cast<size_t>(y) * warp.width + x]);
}

// Multi-scale gathers and the (c0Safe, c1Safe, visibility) candidate pair of pixel (x, y): all the
// analytical blend needs, and the first half of extractPixelFeaturesAndContext.
struct BlendCandidates {
    ScaleGatherResult g2{};
    ScaleGatherResult g4{};
    Float3 bgFill2{};
    Float3 bgFill4{};
    Float3 c0Safe{};
    Float3 c1Safe{};
    float  vis = 0.5f;
    bool   v0 = false;
    bool   v1 = false;
    bool   isHole = false;
};

void computeBlendCandidates(const WarpResult& warp, uint32_t x, uint32_t y, float tOrDt,
                            GenerationMode mode, const WarpConfig& warpCfg, BlendCandidates& bc) noexcept {
    const uint32_t idx = y * warp.width + x;
    const WarpAuxPixel& aux = warp.aux[idx];
    const Float3 c0Raw = toFloat3(warp.warp0[idx]);
    const Float3 c1Raw = toFloat3(warp.warp1[idx]);
    bc.v0 = (aux.valid0 > 0.5f);
    bc.v1 = (aux.valid1 > 0.5f);
    bc.isHole = (!bc.v0 && !bc.v1);

    bc.g2 = gatherNeighborhood3x3(warp, x, y, 1, bc.isHole, tOrDt, mode, warpCfg);
    const PixelBaseInfo& centerBase = bc.g2.samples[4];
    bc.g4 = gatherCross5Stride2(warp, x, y, centerBase, bc.isHole, tOrDt, mode, warpCfg);

    bc.bgFill2 = (bc.g2.validFrac > 0.0f) ? bc.g2.color
               : ((bc.g4.validFrac > 0.0f) ? bc.g4.color
                                           : gatherWideBackgroundFill(warp, x, y, tOrDt, mode, warpCfg));
    bc.bgFill4 = (bc.g4.validFrac > 0.0f) ? bc.g4.color : bc.bgFill2;

    // Safe in-gamut candidate pair (c0Safe, c1Safe) for smooth Sigmoid visibility blending
    if (bc.v0 && bc.v1) {
        bc.c0Safe = c0Raw;
        bc.c1Safe = c1Raw;
    } else if (bc.v0) {
        bc.c0Safe = c0Raw;
        bc.c1Safe = bc.bgFill2;
    } else if (bc.v1) {
        bc.c0Safe = bc.bgFill2;
        bc.c1Safe = c1Raw;
    } else {
        bc.c0Safe = bc.bgFill2;
        bc.c1Safe = bc.bgFill4;
    }
    bc.vis = centerBase.visM;
}

} // namespace

void extractPixelFeaturesAndContext(const WarpResult& warp,
                                    uint32_t x,
                                    uint32_t y,
                                    float tOrDt,
                                    GenerationMode mode,
                                    const WarpConfig& warpCfg,
                                    const NfiLossConfig& lossCfg,
                                    std::span<float, kNfiFeatureDim> outFeatures,
                                    PixelBlendContext& outCtx) noexcept {
    const uint32_t idx = y * warp.width + x;
    const WarpAuxPixel& aux = warp.aux[idx];
    BlendCandidates bc{};
    computeBlendCandidates(warp, x, y, tOrDt, mode, warpCfg, bc);
    const ScaleGatherResult& g2 = bc.g2;
    const ScaleGatherResult& g4 = bc.g4;
    const Float3 bgFill2 = bc.bgFill2;
    const Float3 bgFill4 = bc.bgFill4;
    const bool v0 = bc.v0;
    const bool v1 = bc.v1;
    const bool isHole = bc.isHole;

    outCtx.c0Safe = bc.c0Safe;
    outCtx.c1Safe = bc.c1Safe;
    outCtx.analyticalVis = bc.vis;
    outCtx.isHole = isHole;

    // Build 3x3 spatial refinement/inpainting tap colors + depth-aware mask biases
    // Fast path (!isHole, 98%+ of pixels): directly reuses g2.samples[0..8] with ZERO extra memory reads!
    if (!isHole) {
        for (uint32_t k = 0; k < 9u; ++k) {
            if (k == 4u) {
                outCtx.tapColors[4] = lerp3(outCtx.c0Safe, outCtx.c1Safe, outCtx.analyticalVis);
                outCtx.tapMaskBias[4] = 0.0f;
            } else if (g2.samples[k].valid) {
                outCtx.tapColors[k] = g2.samples[k].color;
                outCtx.tapMaskBias[k] = 0.0f;
            } else {
                outCtx.tapColors[k] = bgFill4;
                outCtx.tapMaskBias[k] = -8.0f;
            }
        }
    } else {
        const int32_t tapStride = (g2.validFrac < 0.25f) ? 4 : 2;
        const float localMaxZ = std::max(g2.maxDepth, g4.maxDepth);
        const float bgThresh = localMaxZ - warpCfg.depthOcclusionEps;

        uint32_t k = 0;
        for (int32_t oy = -1; oy <= 1; ++oy) {
            const int32_t ny = std::clamp(static_cast<int32_t>(y) + oy * tapStride,
                                          0, static_cast<int32_t>(warp.height - 1u));
            for (int32_t ox = -1; ox <= 1; ++ox) {
                const int32_t nx = std::clamp(static_cast<int32_t>(x) + ox * tapStride,
                                              0, static_cast<int32_t>(warp.width - 1u));
                if (k == 4u) {
                    outCtx.tapColors[4] = lerp3(outCtx.c0Safe, outCtx.c1Safe, outCtx.analyticalVis);
                    outCtx.tapMaskBias[4] = 0.0f;
                } else {
                    const uint32_t nIdx = static_cast<uint32_t>(ny) * warp.width + static_cast<uint32_t>(nx);
                    const PixelBaseInfo nb = evaluatePixelBase(warp, nIdx, tOrDt, mode, warpCfg);
                    if (nb.valid) {
                        const bool isFgAtHole = (nb.depth < bgThresh);
                        outCtx.tapColors[k] = isFgAtHole ? bgFill2 : nb.color;
                        outCtx.tapMaskBias[k] = isFgAtHole ? -8.0f : 0.0f;
                    } else {
                        outCtx.tapColors[k] = bgFill4;
                        outCtx.tapMaskBias[k] = -8.0f;
                    }
                }
                ++k;
            }
        }
    }

    // Importance weighting for training loss (boosts disocclusions & dynamic shadows/reflections)
    const float bgDepthGap = std::clamp((g2.maxDepth - g2.minDepth) * 10.0f, 0.0f, 1.0f);
    const float colorDiff = (std::fabs(outCtx.c1Safe.x - outCtx.c0Safe.x) +
                             std::fabs(outCtx.c1Safe.y - outCtx.c0Safe.y) +
                             std::fabs(outCtx.c1Safe.z - outCtx.c0Safe.z)) * (1.0f / 3.0f) * warp.exposureScale;
    float impW = 1.0f;
    if (isHole || (v0 != v1) || bgDepthGap > 0.12f) {
        impW += lossCfg.disocclusionBoost;
    }
    if (aux.photoW > 0.2f || colorDiff > 0.08f) {
        impW += lossCfg.shadowReflBoost;
    }
    outCtx.importanceWeight = impW;

    // Pack exact 32-dim local multi-scale feature vector (matches Slang shader 1:1!)
    const uint32_t bx = std::min(x, warp.width - 1u - x);
    const uint32_t by = std::min(y, warp.height - 1u - y);
    const float borderDist = std::clamp(static_cast<float>(std::min(bx, by)) * (1.0f / 32.0f), 0.0f, 1.0f);

    const Float3 f0  = featureColor(outCtx.c0Safe, warp.exposureScale);
    const Float3 f1  = featureColor(outCtx.c1Safe, warp.exposureScale);
    const Float3 fb2 = featureColor(bgFill2, warp.exposureScale);
    const Float3 fb4 = featureColor(bgFill4, warp.exposureScale);

    outFeatures[0]  = f0.x;
    outFeatures[1]  = f0.y;
    outFeatures[2]  = f0.z;
    outFeatures[3]  = f1.x;
    outFeatures[4]  = f1.y;
    outFeatures[5]  = f1.z;
    outFeatures[6]  = f1.x - f0.x;
    outFeatures[7]  = f1.y - f0.y;
    outFeatures[8]  = f1.z - f0.z;
    outFeatures[9]  = aux.depth0;
    outFeatures[10] = aux.depth1;
    outFeatures[11] = std::clamp((aux.depth0 - aux.depth1) * 10.0f, -1.0f, 1.0f);
    outFeatures[12] = aux.valid0;
    outFeatures[13] = aux.valid1;
    outFeatures[14] = isHole ? 1.0f : 0.0f;
    outFeatures[15] = std::clamp(aux.fbErr0 * 0.25f, 0.0f, 1.0f);
    outFeatures[16] = std::clamp(aux.fbErr1 * 0.25f, 0.0f, 1.0f);
    outFeatures[17] = tOrDt;
    outFeatures[18] = (mode == GenerationMode::Extrapolation) ? 1.0f : 0.0f;
    outFeatures[19] = std::clamp(aux.flowMag * 0.05f, 0.0f, 1.0f);
    outFeatures[20] = fb2.x;
    outFeatures[21] = fb2.y;
    outFeatures[22] = fb2.z;
    outFeatures[23] = g2.validFrac;
    outFeatures[24] = fb4.x;
    outFeatures[25] = fb4.y;
    outFeatures[26] = fb4.z;
    outFeatures[27] = g4.validFrac;
    outFeatures[28] = std::min(g2.lumaVar * warp.exposureScale, kMaxFeatureColor);
    outFeatures[29] = bgDepthGap;
    outFeatures[30] = borderDist;
    outFeatures[31] = outCtx.analyticalVis;
}

Float3 reconstructFromLogits(const PixelBlendContext& ctx,
                             std::span<const float, kNfiOutputDim> logits,
                             float* outVis,
                             std::array<float, 9>* outWeights) noexcept {
    const float m = sigmoidSafe(logits[0]);
    if (outVis != nullptr) {
        *outVis = m;
    }

    const Float3 t4 = lerp3(ctx.c0Safe, ctx.c1Safe, m);

    // Numerically stable Softmax over 9 spatial taps (guarantees sum(w) == 1.0 exactly)
    float shifted[9];
    float maxVal = -1e30f;
    for (uint32_t j = 0; j < 9u; ++j) {
        shifted[j] = logits[1u + j] + ctx.tapMaskBias[j];
        maxVal = std::max(maxVal, shifted[j]);
    }

    std::array<float, 9> w{};
    float sumExp = 0.0f;
    for (uint32_t j = 0; j < 9u; ++j) {
        w[j] = std::exp(shifted[j] - maxVal);
        sumExp += w[j];
    }
    const float invSum = 1.0f / std::max(sumExp, 1e-12f);
    for (uint32_t j = 0; j < 9u; ++j) {
        w[j] *= invSum;
    }
    if (outWeights != nullptr) {
        *outWeights = w;
    }

    Float3 acc{0.0f, 0.0f, 0.0f};
    for (uint32_t j = 0; j < 9u; ++j) {
        const Float3 tap = (j == 4u) ? t4 : ctx.tapColors[j];
        acc.x += w[j] * tap.x;
        acc.y += w[j] * tap.y;
        acc.z += w[j] * tap.z;
    }
    return acc;
}

void runAnalyticalBlendCpu(const WarpResult& warp,
                           float tOrDt,
                           GenerationMode mode,
                           const WarpConfig& warpCfg,
                           std::span<Float4> outColor) {
    // Only the candidate pair and the visibility are needed: no taps, no features.
    cynnl::parallelFor(warp.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        BlendCandidates bc{};
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < warp.width; ++x) {
                computeBlendCandidates(warp, x, y, tOrDt, mode, warpCfg, bc);
                const Float3 c = lerp3(bc.c0Safe, bc.c1Safe, bc.vis);
                outColor[static_cast<size_t>(y) * warp.width + x] = {c.x, c.y, c.z, 1.0f};
            }
        }
    }, 32u);
}

void runNeuralBlendCpu(const WarpResult& warp,
                       float tOrDt,
                       GenerationMode mode,
                       const WarpConfig& warpCfg,
                       const cynnl::CpuNetwork& net,
                       bool useEmaWeights,
                       cynnl::CpuPrecisionMode precision,
                       std::span<Float4> outColor) {
    const uint32_t W = warp.width;
    const uint32_t H = warp.height;
    const NfiLossConfig dummyLoss{};

    // Row tiles of ~64K pixels: features + logits + contexts stay a few MB instead of
    // N * (32 + 10) floats (~350 MB at 4K), and the tile stays hot in cache between the passes.
    constexpr uint32_t kTilePixels = 65536u;
    const uint32_t tileRows = std::max(1u, kTilePixels / std::max(W, 1u));
    const size_t maxTile = static_cast<size_t>(tileRows) * W;
    std::vector<float> features(maxTile * kNfiFeatureDim);
    std::vector<float> logits(maxTile * kNfiOutputDim);
    std::vector<PixelBlendContext> contexts(maxTile);

    for (uint32_t y0 = 0; y0 < H; y0 += tileRows) {
        const uint32_t rows = std::min(tileRows, H - y0);
        const uint32_t n = rows * W;

        cynnl::parallelFor(rows, [&](uint32_t rBegin, uint32_t rEnd, uint32_t) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
                for (uint32_t x = 0; x < W; ++x) {
                    const uint32_t local = r * W + x;
                    extractPixelFeaturesAndContext(
                        warp, x, y0 + r, tOrDt, mode, warpCfg, dummyLoss,
                        std::span<float, kNfiFeatureDim>(features.data() + static_cast<size_t>(local) * kNfiFeatureDim,
                                                         kNfiFeatureDim),
                        contexts[local]);
                }
            }
        }, 4u);

        net.infer(std::span<const float>(features.data(), static_cast<size_t>(n) * kNfiFeatureDim),
                  std::span<float>(logits.data(), static_cast<size_t>(n) * kNfiOutputDim),
                  n, useEmaWeights, precision, 0u);

        const size_t outBase = static_cast<size_t>(y0) * W;
        cynnl::parallelFor(n, [&](uint32_t iBegin, uint32_t iEnd, uint32_t) {
            for (uint32_t i = iBegin; i < iEnd; ++i) {
                const std::span<const float, kNfiOutputDim> z(logits.data() + static_cast<size_t>(i) * kNfiOutputDim,
                                                              kNfiOutputDim);
                bool finite = true;
                for (float v : z) finite = finite && std::isfinite(v);
                // A diverged / overflowed network must not output NaN pixels: analytical blend instead
                // (same rule as cynfiBlendEpilogue on the GPU).
                const Float3 c = finite ? reconstructFromLogits(contexts[i], z)
                                        : lerp3(contexts[i].c0Safe, contexts[i].c1Safe, contexts[i].analyticalVis);
                outColor[outBase + i] = {c.x, c.y, c.z, 1.0f};
            }
        }, 512u);
    }
}

void extractFrameBlendContexts(const WarpResult& warp,
                               float tOrDt,
                               GenerationMode mode,
                               const WarpConfig& warpCfg,
                               const NfiLossConfig& lossCfg,
                               std::span<PixelBlendContext> outContexts,
                               std::span<float> outFeatures) {
    const uint32_t W = warp.width;
    const uint32_t H = warp.height;
    const size_t N = static_cast<size_t>(W) * H;
    if (outContexts.size() < N) return;
    const bool keepFeatures = outFeatures.size() >= N * kNfiFeatureDim;
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        std::array<float, kNfiFeatureDim> scratchFeat{};
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                std::span<float, kNfiFeatureDim> feat =
                    keepFeatures ? std::span<float, kNfiFeatureDim>(outFeatures.data() + idx * kNfiFeatureDim,
                                                                    kNfiFeatureDim)
                                 : std::span<float, kNfiFeatureDim>(scratchFeat);
                extractPixelFeaturesAndContext(warp, x, y, tOrDt, mode, warpCfg, lossCfg, feat,
                                               outContexts[idx]);
            }
        }
    }, 32u);
}

NfiLossResult computeNfiOutputGradCpu(const WarpResult& warp,
                                      std::span<const float> logits,
                                      std::span<const Float4> gtColor,
                                      float tOrDt,
                                      GenerationMode mode,
                                      const WarpConfig& warpCfg,
                                      const NfiLossConfig& lossCfg,
                                      std::span<float> outGrad,
                                      std::span<Float4> outRecon) {
    const size_t N = static_cast<size_t>(warp.width) * warp.height;
    if (N == 0u) return {};
    std::vector<PixelBlendContext> contexts(N);
    extractFrameBlendContexts(warp, tOrDt, mode, warpCfg, lossCfg, contexts);
    return computeNfiOutputGradFromContextsCpu(contexts, warp.width, warp.height, logits, gtColor,
                                               lossCfg, outGrad, outRecon);
}

NfiLossResult computeNfiOutputGradFromContextsCpu(std::span<const PixelBlendContext> contexts,
                                                  uint32_t width,
                                                  uint32_t height,
                                                  std::span<const float> logits,
                                                  std::span<const Float4> gtColor,
                                                  const NfiLossConfig& lossCfg,
                                                  std::span<float> outGrad,
                                                  std::span<Float4> outRecon) {
    const uint32_t W = width;
    const uint32_t H = height;
    const uint32_t N = W * H;
    NfiLossResult res{};
    if (N == 0u || contexts.size() < N || logits.size() < static_cast<size_t>(N) * kNfiOutputDim ||
        gtColor.size() < N) {
        return res;
    }

    std::vector<Float3> recon(N);
    std::vector<float> vis(N);
    std::vector<std::array<float, 9>> weights(N);

    // Pass 1: reconstruct I_hat(z) for all pixels from the cached contexts
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const uint32_t idx = y * W + x;
                recon[idx] = reconstructFromLogits(
                    contexts[idx],
                    std::span<const float, kNfiOutputDim>(logits.data() + static_cast<size_t>(idx) * kNfiOutputDim,
                                                          kNfiOutputDim),
                    &vis[idx], &weights[idx]);
                if (!outRecon.empty()) {
                    outRecon[idx] = {recon[idx].x, recon[idx].y, recon[idx].z, 1.0f};
                }
            }
        }
    }, 32u);

    // Pass 2: Evaluate Charbonnier + 4-neighbor Spatial Gradient loss & exact analytical dL/dz
    // Floor: charbonnierEps == 0 with diff == 0 would give 0/0 = NaN (same floor in nfi_train_kernels.slang).
    const float eps2 = std::max(lossCfg.charbonnierEps * lossCfg.charbonnierEps, kNfiMinCharbonnierEps2);
    const float inv3 = 1.0f / 3.0f;
    const double invN = 1.0 / static_cast<double>(N);

    // Per-row partial sums, added in row order afterwards: deterministic for any thread count.
    std::vector<double> rowCharb(H, 0.0);
    std::vector<double> rowGrad(H, 0.0);

    auto charbLossAndGrad = [eps2](float diff) -> std::pair<float, float> {
        const float s = std::sqrt(diff * diff + eps2);
        return {s, diff / s};
    };

    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
    for (uint32_t y = yBegin; y < yEnd; ++y) {
        double charbSum = 0.0;
        double gradSum  = 0.0;
        for (uint32_t x = 0; x < W; ++x) {
            const uint32_t idx = y * W + x;
            const Float3 I = recon[idx];
            const Float3 G = toFloat3(gtColor[idx]);
            const float impW = contexts[idx].importanceWeight;

            // Per-pixel Charbonnier loss and gradient (un-divided by N -> d(L_sum)/dI)
            auto [lr, gr] = charbLossAndGrad(I.x - G.x);
            auto [lg, gg] = charbLossAndGrad(I.y - G.y);
            auto [lb, gb] = charbLossAndGrad(I.z - G.z);
            charbSum += static_cast<double>(impW * inv3 * (lr + lg + lb));

            Float3 gI{impW * inv3 * gr, impW * inv3 * gg, impW * inv3 * gb};

            // Spatial gradient loss (exact 4-neighbor derivative w.r.t. I(x,y))
            const float lam = lossCfg.spatialGradWeight;
            if (lam > 0.0f) {
                const float cScale = lam * inv3;
                // Right edge: e_x(x, y) = (I(x+1,y) - I(x,y)) - (G(x+1,y) - G(x,y))
                if (x + 1u < W) {
                    const uint32_t rIdx = idx + 1u;
                    const Float3 Ir = recon[rIdx];
                    const Float3 Gr = toFloat3(gtColor[rIdx]);
                    auto [er, dr] = charbLossAndGrad((Ir.x - I.x) - (Gr.x - G.x));
                    auto [eg, dg] = charbLossAndGrad((Ir.y - I.y) - (Gr.y - G.y));
                    auto [eb, db] = charbLossAndGrad((Ir.z - I.z) - (Gr.z - G.z));
                    gradSum += static_cast<double>(cScale * (er + eg + eb));
                    gI.x -= cScale * dr;
                    gI.y -= cScale * dg;
                    gI.z -= cScale * db;
                }
                // Left edge: e_x(x-1, y) = (I(x,y) - I(x-1,y)) - (G(x,y) - G(x-1,y))
                if (x > 0u) {
                    const uint32_t lIdx = idx - 1u;
                    const Float3 Il = recon[lIdx];
                    const Float3 Gl = toFloat3(gtColor[lIdx]);
                    auto [er, dr] = charbLossAndGrad((I.x - Il.x) - (G.x - Gl.x));
                    auto [eg, dg] = charbLossAndGrad((I.y - Il.y) - (G.y - Gl.y));
                    auto [eb, db] = charbLossAndGrad((I.z - Il.z) - (G.z - Gl.z));
                    (void)er; (void)eg; (void)eb;
                    gI.x += cScale * dr;
                    gI.y += cScale * dg;
                    gI.z += cScale * db;
                }
                // Bottom edge: e_y(x, y) = (I(x,y+1) - I(x,y)) - (G(x,y+1) - G(x,y))
                if (y + 1u < H) {
                    const uint32_t bIdx = idx + W;
                    const Float3 Ib = recon[bIdx];
                    const Float3 Gb = toFloat3(gtColor[bIdx]);
                    auto [er, dr] = charbLossAndGrad((Ib.x - I.x) - (Gb.x - G.x));
                    auto [eg, dg] = charbLossAndGrad((Ib.y - I.y) - (Gb.y - G.y));
                    auto [eb, db] = charbLossAndGrad((Ib.z - I.z) - (Gb.z - G.z));
                    gradSum += static_cast<double>(cScale * (er + eg + eb));
                    gI.x -= cScale * dr;
                    gI.y -= cScale * dg;
                    gI.z -= cScale * db;
                }
                // Top edge: e_y(x, y-1) = (I(x,y) - I(x,y-1)) - (G(x,y) - G(x,y-1))
                if (y > 0u) {
                    const uint32_t tIdx = idx - W;
                    const Float3 It = recon[tIdx];
                    const Float3 Gt = toFloat3(gtColor[tIdx]);
                    auto [er, dr] = charbLossAndGrad((I.x - It.x) - (G.x - Gt.x));
                    auto [eg, dg] = charbLossAndGrad((I.y - It.y) - (G.y - Gt.y));
                    auto [eb, db] = charbLossAndGrad((I.z - It.z) - (G.z - Gt.z));
                    (void)er; (void)eg; (void)eb;
                    gI.x += cScale * dr;
                    gI.y += cScale * dg;
                    gI.z += cScale * db;
                }
            }

            // Backprop through Sigmoid visibility m and Softmax 3x3 kernel w[0..8]
            const PixelBlendContext& ctx = contexts[idx];
            const float m = vis[idx];
            const auto& w = weights[idx];
            const Float3 t4 = lerp3(ctx.c0Safe, ctx.c1Safe, m);

            const float dLm = gI.x * (w[4] * (ctx.c1Safe.x - ctx.c0Safe.x)) +
                              gI.y * (w[4] * (ctx.c1Safe.y - ctx.c0Safe.y)) +
                              gI.z * (w[4] * (ctx.c1Safe.z - ctx.c0Safe.z));
            const float gZ0 = dLm * (m * (1.0f - m));

            const size_t base = static_cast<size_t>(idx) * kNfiOutputDim;
            if (outGrad.empty()) continue;
            outGrad[base + 0u] = gZ0;

            for (uint32_t j = 0; j < 9u; ++j) {
                const Float3 tap = (j == 4u) ? t4 : ctx.tapColors[j];
                const float dotDiff = gI.x * (tap.x - I.x) +
                                      gI.y * (tap.y - I.y) +
                                      gI.z * (tap.z - I.z);
                outGrad[base + 1u + j] = w[j] * dotDiff;
            }
        }
        rowCharb[y] = charbSum;
        rowGrad[y] = gradSum;
    }
    }, 16u);

    double charbSum = 0.0;
    double gradSum  = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        charbSum += rowCharb[y];
        gradSum += rowGrad[y];
    }

    res.charbonnierLoss = charbSum * invN;
    res.spatialGradLoss = gradSum * invN;
    res.totalLoss = res.charbonnierLoss + res.spatialGradLoss;
    return res;
}

GradCheckReport verifyOutputGradientsFiniteDiff(const WarpResult& warp,
                                                      std::span<const float> logits,
                                                      std::span<const Float4> gtColor,
                                                      float tOrDt,
                                                      GenerationMode mode,
                                                      const WarpConfig& warpCfg,
                                                      const NfiLossConfig& lossCfg,
                                                      float eps,
                                                      double relTol) {
    GradCheckReport rep{};
    const size_t total = static_cast<size_t>(warp.width) * warp.height * kNfiOutputDim;
    const double invN = 1.0 / static_cast<double>(static_cast<size_t>(warp.width) * warp.height);
    std::vector<float> analytic(total);
    (void)computeNfiOutputGradCpu(warp, logits, gtColor, tOrDt, mode, warpCfg, lossCfg, analytic);

    std::vector<float> perturbed(logits.begin(), logits.end());

    for (size_t i = 0; i < total; ++i) {
        const float orig = perturbed[i];
        perturbed[i] = orig + eps;
        const double lPlus = computeNfiOutputGradCpu(
            warp, perturbed, gtColor, tOrDt, mode, warpCfg, lossCfg).totalLoss;
        perturbed[i] = orig - eps;
        const double lMinus = computeNfiOutputGradCpu(
            warp, perturbed, gtColor, tOrDt, mode, warpCfg, lossCfg).totalLoss;
        perturbed[i] = orig;

        const double numGrad = (lPlus - lMinus) / (2.0 * static_cast<double>(eps));
        const double anaGrad = static_cast<double>(analytic[i]) * invN; // gradient of the mean loss
        const double absErr = std::fabs(numGrad - anaGrad);
        const double denom = std::max({1e-5, std::fabs(numGrad), std::fabs(anaGrad)});
        const double relErr = absErr / denom;

        rep.maxAbsError = std::max(rep.maxAbsError, absErr);
        rep.maxRelError = std::max(rep.maxRelError, relErr);
        ++rep.checkedParams;
    }

    rep.passed = (rep.maxRelError <= relTol) || (rep.maxAbsError <= 1e-5);
    return rep;
}

} // namespace cynfi
