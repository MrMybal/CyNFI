// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/scene_cut.hpp"

#include <algorithm>
#include <cmath>

namespace cynfi {

namespace {

// Same as limitLuma in luma_pyramid.slang.
inline float limitLuma(float v, float maxLuma) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0f, maxLuma) : 0.0f;
}

inline float sampleLumaBilinear(std::span<const float> img,
                                uint32_t w,
                                uint32_t h,
                                float fx,
                                float fy,
                                float maxLuma) noexcept {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(w - 1u));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);

    const float v00 = limitLuma(img[static_cast<size_t>(y0) * w + x0], maxLuma);
    const float v10 = limitLuma(img[static_cast<size_t>(y0) * w + x1], maxLuma);
    const float v01 = limitLuma(img[static_cast<size_t>(y1) * w + x0], maxLuma);
    const float v11 = limitLuma(img[static_cast<size_t>(y1) * w + x1], maxLuma);

    return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v10) +
           wy          * ((1.0f - wx) * v01 + wx * v11);
}

} // namespace

void buildLumaPyramidCpu(std::span<const Float4> rgba,
                         uint32_t width,
                         uint32_t height,
                         LumaPyramid& outPyr) {
    outPyr.fullW = width;
    outPyr.fullH = height;
    outPyr.w4  = std::max(1u, (width + 3u) / 4u);
    outPyr.h4  = std::max(1u, (height + 3u) / 4u);
    outPyr.w8  = std::max(1u, (outPyr.w4 + 1u) / 2u);
    outPyr.h8  = std::max(1u, (outPyr.h4 + 1u) / 2u);
    outPyr.w16 = std::max(1u, (outPyr.w8 + 1u) / 2u);
    outPyr.h16 = std::max(1u, (outPyr.h8 + 1u) / 2u);

    outPyr.luma4.resize(static_cast<size_t>(outPyr.w4) * outPyr.h4);
    outPyr.luma8.resize(static_cast<size_t>(outPyr.w8) * outPyr.h8);
    outPyr.luma16.resize(static_cast<size_t>(outPyr.w16) * outPyr.h16);

    // Full -> 1/4 box average
    cynnl::parallelFor(outPyr.h4, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y4 = yBegin; y4 < yEnd; ++y4) {
            for (uint32_t x4 = 0; x4 < outPyr.w4; ++x4) {
                float sum = 0.0f;
                uint32_t cnt = 0;
                const uint32_t sy0 = y4 * 4u;
                const uint32_t sx0 = x4 * 4u;
                const uint32_t sy1 = std::min(sy0 + 4u, height);
                const uint32_t sx1 = std::min(sx0 + 4u, width);
                for (uint32_t sy = sy0; sy < sy1; ++sy) {
                    const size_t row = static_cast<size_t>(sy) * width;
                    for (uint32_t sx = sx0; sx < sx1; ++sx) {
                        sum += rgbToLuma(rgba[row + sx]);
                        ++cnt;
                    }
                }
                outPyr.luma4[static_cast<size_t>(y4) * outPyr.w4 + x4] =
                    (cnt > 0u) ? (sum / static_cast<float>(cnt)) : 0.0f;
            }
        }
    }, 32u);

    // 1/4 -> 1/8 box average
    for (uint32_t y8 = 0; y8 < outPyr.h8; ++y8) {
        for (uint32_t x8 = 0; x8 < outPyr.w8; ++x8) {
            float sum = 0.0f;
            uint32_t cnt = 0;
            for (uint32_t dy = 0; dy < 2u && y8 * 2u + dy < outPyr.h4; ++dy) {
                for (uint32_t dx = 0; dx < 2u && x8 * 2u + dx < outPyr.w4; ++dx) {
                    sum += outPyr.luma4[static_cast<size_t>(y8 * 2u + dy) * outPyr.w4 + (x8 * 2u + dx)];
                    ++cnt;
                }
            }
            outPyr.luma8[static_cast<size_t>(y8) * outPyr.w8 + x8] =
                (cnt > 0u) ? (sum / static_cast<float>(cnt)) : 0.0f;
        }
    }

    // 1/8 -> 1/16 box average
    for (uint32_t y16 = 0; y16 < outPyr.h16; ++y16) {
        for (uint32_t x16 = 0; x16 < outPyr.w16; ++x16) {
            float sum = 0.0f;
            uint32_t cnt = 0;
            for (uint32_t dy = 0; dy < 2u && y16 * 2u + dy < outPyr.h8; ++dy) {
                for (uint32_t dx = 0; dx < 2u && x16 * 2u + dx < outPyr.w8; ++dx) {
                    sum += outPyr.luma8[static_cast<size_t>(y16 * 2u + dy) * outPyr.w8 + (x16 * 2u + dx)];
                    ++cnt;
                }
            }
            outPyr.luma16[static_cast<size_t>(y16) * outPyr.w16 + x16] =
                (cnt > 0u) ? (sum / static_cast<float>(cnt)) : 0.0f;
        }
    }
}

float computeExposureScale(const LumaPyramid& pyr0, const LumaPyramid& pyr1) {
    double sumW = 0.0;
    double sumWLog = 0.0;
    for (const auto* luma : {&pyr0.luma16, &pyr1.luma16}) {
        for (float v : *luma) {
            const float y = std::isfinite(v) ? std::clamp(v, 0.0f, kMaxFeatureColor) : 0.0f;
            const float w = std::sqrt(std::sqrt(y));
            sumW += static_cast<double>(w);
            sumWLog += static_cast<double>(w * std::log(std::max(y, 1.0e-20f)));
        }
    }
    if (!(sumW > 0.0)) return 1.0f; // black pair
    const float scale = kExposureRefLuma * static_cast<float>(std::exp(-sumWLog / sumW));
    return std::clamp(scale, 1.0f / kMaxExposureScale, kMaxExposureScale);
}

SceneCutStats detectSceneCutCpu(const LumaPyramid& pyr0,
                                const LumaPyramid& pyr1,
                                std::span<const Float2> mv0To1,
                                std::span<const Float2> mv1To0,
                                const SceneCutConfig& cfg) {
    SceneCutStats st{};
    const uint32_t w16 = pyr0.w16;
    const uint32_t h16 = pyr0.h16;
    const uint32_t n16 = w16 * h16;
    if (n16 == 0u) {
        return st;
    }

    const size_t fullN = static_cast<size_t>(pyr0.fullW) * pyr0.fullH;
    const bool hasMv01 = (mv0To1.size() >= fullN);
    const bool hasMv10 = (mv1To0.size() >= fullN);

    // Linear luma has no upper bound: averaged as it is, one cell holding the sun outweighs the rest
    // of the frame. Every cell is limited, before the bilinear lookup too.
    st.exposureScale = computeExposureScale(pyr0, pyr1);
    const float e = st.exposureScale;
    const float maxLuma = kSceneCutMaxLuma / e;

    double sumY0 = 0.0;
    double sumY1 = 0.0;
    double sumRawSad = 0.0;
    double sumWarpSad = 0.0;
    uint32_t divergentCount = 0u;
    float maxMag = 0.0f;

    for (uint32_t y = 0; y < h16; ++y) {
        for (uint32_t x = 0; x < w16; ++x) {
            const size_t idx16 = static_cast<size_t>(y) * w16 + x;
            const float y0 = limitLuma(pyr0.luma16[idx16], maxLuma);
            const float y1 = limitLuma(pyr1.luma16[idx16], maxLuma);
            sumY0 += y0;
            sumY1 += y1;
            sumRawSad += std::fabs(y0 - y1);

            Float2 mv{};
            if (hasMv01) {
                const uint32_t fx = std::min(x * 16u + 8u, pyr0.fullW - 1u);
                const uint32_t fy = std::min(y * 16u + 8u, pyr0.fullH - 1u);
                mv = sanitizeMotionVector(mv0To1[static_cast<size_t>(fy) * pyr0.fullW + fx]);
            } else if (hasMv10) {
                const uint32_t fx = std::min(x * 16u + 8u, pyr0.fullW - 1u);
                const uint32_t fy = std::min(y * 16u + 8u, pyr0.fullH - 1u);
                const Float2 back = sanitizeMotionVector(mv1To0[static_cast<size_t>(fy) * pyr0.fullW + fx]);
                mv = {-back.x, -back.y};
            }

            const float mag = std::sqrt(mv.x * mv.x + mv.y * mv.y);
            maxMag = std::max(maxMag, mag);

            const float wx = static_cast<float>(x) + mv.x * (1.0f / 16.0f);
            const float wy = static_cast<float>(y) + mv.y * (1.0f / 16.0f);
            const float y1Warped = sampleLumaBilinear(pyr1.luma16, w16, h16, wx, wy, maxLuma);
            sumWarpSad += std::fabs(y0 - y1Warped);

            bool div = (mag > cfg.maxSafeMvPx);
            if (!div && hasMv01 && hasMv10) {
                const uint32_t fx0 = std::min(x * 16u + 8u, pyr0.fullW - 1u);
                const uint32_t fy0 = std::min(y * 16u + 8u, pyr0.fullH - 1u);
                const int32_t tx = std::clamp(roundHalfUp(static_cast<float>(fx0) + mv.x),
                                              0, static_cast<int32_t>(pyr0.fullW - 1u));
                const int32_t ty = std::clamp(roundHalfUp(static_cast<float>(fy0) + mv.y),
                                              0, static_cast<int32_t>(pyr0.fullH - 1u));
                const Float2 bmv = sanitizeMotionVector(mv1To0[static_cast<size_t>(ty) * pyr0.fullW + static_cast<size_t>(tx)]);
                const float errX = mv.x + bmv.x;
                const float errY = mv.y + bmv.y;
                const float fbErr = std::sqrt(errX * errX + errY * errY);
                if (fbErr > cfg.mvConsistencyEpsPx) {
                    div = true;
                }
            }
            if (div) {
                ++divergentCount;
            }
        }
    }

    const double invN = 1.0 / static_cast<double>(n16);
    st.meanLuma0 = static_cast<float>(sumY0 * invN);
    st.meanLuma1 = static_cast<float>(sumY1 * invN);
    st.meanLumaDiff = std::fabs(st.meanLuma0 - st.meanLuma1);
    st.rawLumaSad = static_cast<float>(sumRawSad * invN);
    st.warpedLumaSad = static_cast<float>(sumWarpSad * invN);
    st.mvDivergence = static_cast<float>(divergentCount) * static_cast<float>(invN);
    st.maxFlowMagPx = maxMag;

    // The luma statistics keep the units of the inputs; the thresholds apply at the reference exposure.
    st.isSceneCut =
        (st.meanLumaDiff * e > cfg.meanLumaDiffThresh) ||
        (st.warpedLumaSad * e > cfg.warpedLumaSadThresh) ||
        (st.rawLumaSad * e > cfg.rawLumaSadThresh && st.mvDivergence > cfg.mvDivergenceThresh);

    return st;
}

} // namespace cynfi
