// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/optical_flow.hpp"

#include "cynfi/core/scene_cut.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>

namespace cynfi {

namespace {

inline float sampleLuma(std::span<const float> img, uint32_t w, uint32_t h, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1u));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);

    const float v00 = img[static_cast<size_t>(y0) * w + x0];
    const float v10 = img[static_cast<size_t>(y0) * w + x1];
    const float v01 = img[static_cast<size_t>(y1) * w + x0];
    const float v11 = img[static_cast<size_t>(y1) * w + x1];

    return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v10) +
           wy          * ((1.0f - wx) * v01 + wx * v11);
}

inline Float2 sampleFlowBilinear(std::span<const Float2> flow, uint32_t w, uint32_t h, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1u));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);

    const Float2 f00 = flow[static_cast<size_t>(y0) * w + x0];
    const Float2 f10 = flow[static_cast<size_t>(y0) * w + x1];
    const Float2 f01 = flow[static_cast<size_t>(y1) * w + x0];
    const Float2 f11 = flow[static_cast<size_t>(y1) * w + x1];

    return {
        (1.0f - wy) * ((1.0f - wx) * f00.x + wx * f10.x) + wy * ((1.0f - wx) * f01.x + wx * f11.x),
        (1.0f - wy) * ((1.0f - wx) * f00.y + wx * f10.y) + wy * ((1.0f - wx) * f01.y + wx * f11.y)
    };
}

// The 3x3 source patch does not depend on the candidate displacement: gather it once per pixel
// (instead of once per SAD, ~31 SADs per pixel). Same order of operations as before (and as the shader).
inline std::array<float, 9> loadPatch3x3(std::span<const float> src, uint32_t w, uint32_t h,
                                         int32_t x, int32_t y) noexcept {
    std::array<float, 9> p{};
    for (int32_t oy = -1; oy <= 1; ++oy) {
        const int32_t sy = std::clamp(y + oy, 0, static_cast<int32_t>(h - 1u));
        for (int32_t ox = -1; ox <= 1; ++ox) {
            const int32_t sx = std::clamp(x + ox, 0, static_cast<int32_t>(w - 1u));
            p[static_cast<size_t>((oy + 1) * 3 + (ox + 1))] = src[static_cast<size_t>(sy) * w + static_cast<size_t>(sx)];
        }
    }
    return p;
}

// 8x8 texels around a displaced 3x3 patch, resampled at its subpixel offset: the 7x7 bilinear samples
// cover every candidate of a [-2, 2]^2 integer search, which then needs 64 reads instead of 864.
inline std::array<float, 49> loadWindow7x7(std::span<const float> img, uint32_t w, uint32_t h,
                                           float cx, float cy) noexcept {
    const int32_t bx = static_cast<int32_t>(std::floor(cx));
    const int32_t by = static_cast<int32_t>(std::floor(cy));
    const float fx = cx - static_cast<float>(bx);
    const float fy = cy - static_cast<float>(by);
    std::array<float, 49> win{};
    std::array<float, 7> prevRow{};
    std::array<size_t, 8> col{};
    for (int32_t i = 0; i < 8; ++i) {
        col[static_cast<size_t>(i)] = static_cast<size_t>(std::clamp(bx - 3 + i, 0, static_cast<int32_t>(w - 1u)));
    }
    for (int32_t j = 0; j < 8; ++j) {
        const float* row = img.data() + static_cast<size_t>(std::clamp(by - 3 + j, 0, static_cast<int32_t>(h - 1u))) * w;
        for (size_t i = 0; i < 7u; ++i) {
            const float r = (1.0f - fx) * row[col[i]] + fx * row[col[i + 1u]];
            if (j > 0) {
                win[static_cast<size_t>(j - 1) * 7u + i] = (1.0f - fy) * prevRow[i] + fy * r;
            }
            prevRow[i] = r;
        }
    }
    return win;
}

// SAD of the candidate at integer offset (ox, oy) from the window center, |ox|, |oy| <= 2.
inline float windowSad3x3(const std::array<float, 9>& srcPatch, const std::array<float, 49>& win,
                          int32_t ox, int32_t oy, float sadScale) noexcept {
    const float* v = win.data() + (oy + 2) * 7 + (ox + 2);
    float sad = 0.0f;
    for (size_t j = 0; j < 3u; ++j) {
        for (size_t i = 0; i < 3u; ++i) {
            sad += std::fabs(srcPatch[j * 3u + i] - v[j * 7u + i]);
        }
    }
    return sad * (1.0f / 9.0f) * sadScale;
}

// sadScale = exposure scale of the frame pair: the regularization weights and thresholds the SAD is
// compared with are tuned at kExposureRefLuma.
inline float patchSad3x3(const std::array<float, 9>& srcPatch,
                         std::span<const float> dst,
                         uint32_t w,
                         uint32_t h,
                         int32_t x,
                         int32_t y,
                         float dx,
                         float dy,
                         float sadScale) noexcept {
    float sad = 0.0f;
    for (int32_t oy = -1; oy <= 1; ++oy) {
        const float ty = static_cast<float>(y + oy) + dy;
        for (int32_t ox = -1; ox <= 1; ++ox) {
            const float tx = static_cast<float>(x + ox) + dx;
            const float b = sampleLuma(dst, w, h, tx, ty);
            sad += std::fabs(srcPatch[static_cast<size_t>((oy + 1) * 3 + (ox + 1))] - b);
        }
    }
    return sad * (1.0f / 9.0f) * sadScale;
}

inline Float3 fullRgbAt(std::span<const Float4> img, uint32_t w, uint32_t h, int32_t x, int32_t y) noexcept {
    const uint32_t cx = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int32_t>(w - 1u)));
    const uint32_t cy = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int32_t>(h - 1u)));
    const Float4 c = img[static_cast<size_t>(cy) * w + cx];
    return {c.r, c.g, c.b};
}

inline Float3 fullRgbBilinear(std::span<const Float4> img, uint32_t w, uint32_t h, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1u));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);

    const Float4 c00 = img[static_cast<size_t>(y0) * w + x0];
    const Float4 c10 = img[static_cast<size_t>(y0) * w + x1];
    const Float4 c01 = img[static_cast<size_t>(y1) * w + x0];
    const Float4 c11 = img[static_cast<size_t>(y1) * w + x1];

    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;
    return {
        w00 * c00.r + w10 * c10.r + w01 * c01.r + w11 * c11.r,
        w00 * c00.g + w10 * c10.g + w01 * c01.g + w11 * c11.g,
        w00 * c00.b + w10 * c10.b + w01 * c01.b + w11 * c11.b
    };
}

inline float fullPatchSadCross5(std::span<const Float4> src,
                                std::span<const Float4> dst,
                                uint32_t w,
                                uint32_t h,
                                int32_t x,
                                int32_t y,
                                float dx,
                                float dy,
                                float sadScale) noexcept {
    static constexpr int32_t kOx[5] = {0, -1, 1, 0, 0};
    static constexpr int32_t kOy[5] = {0, 0, 0, -1, 1};
    float sad = 0.0f;
    for (int i = 0; i < 5; ++i) {
        const Float3 a = fullRgbAt(src, w, h, x + kOx[i], y + kOy[i]);
        const Float3 b = fullRgbBilinear(dst, w, h,
                                         static_cast<float>(x + kOx[i]) + dx,
                                         static_cast<float>(y + kOy[i]) + dy);
        sad += (std::fabs(a.x - b.x) + std::fabs(a.y - b.y) + std::fabs(a.z - b.z)) * (1.0f / 3.0f);
    }
    return sad * 0.2f * sadScale;
}

inline float fullCenterRgbDiff(std::span<const Float4> src,
                               std::span<const Float4> dst,
                               uint32_t w,
                               uint32_t h,
                               int32_t x,
                               int32_t y,
                               float dx,
                               float dy,
                               float sadScale) noexcept {
    const Float3 a = fullRgbAt(src, w, h, x, y);
    const Float3 b = fullRgbBilinear(dst, w, h, static_cast<float>(x) + dx, static_cast<float>(y) + dy);
    return (std::fabs(a.x - b.x) + std::fabs(a.y - b.y) + std::fabs(a.z - b.z)) * (1.0f / 3.0f) * sadScale;
}

inline float sampleDepthNearest(std::span<const float> depth, uint32_t w, uint32_t h, float x, float y) noexcept {
    const int32_t ix = std::clamp(roundHalfUp(x), 0, static_cast<int32_t>(w - 1u));
    const int32_t iy = std::clamp(roundHalfUp(y), 0, static_cast<int32_t>(h - 1u));
    return depth[static_cast<size_t>(iy) * w + static_cast<size_t>(ix)];
}

// Single coarse-to-fine block-matching + parabolic subpixel refinement level
void refineFlowLevel(std::span<const float> srcLuma,
                     std::span<const float> dstLuma,
                     uint32_t w,
                     uint32_t h,
                     std::span<const Float2> prevFlow,
                     uint32_t prevW,
                     uint32_t prevH,
                     std::span<const Float2> geomMvFull,
                     uint32_t fullW,
                     uint32_t fullH,
                     float levelScale, // 16.0, 8.0, or 4.0
                     bool hasGeomMv,
                     int32_t searchRadius,
                     float smoothnessWeight,
                     float maxFlowLevel,
                     float sadScale,
                     std::vector<Float2>& outFlow) {
    outFlow.resize(static_cast<size_t>(w) * h);
    const bool hasPrev = !prevFlow.empty() && prevW > 0u && prevH > 0u;

    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                Float2 initFlow{0.0f, 0.0f};
                if (hasPrev) {
                    const float px = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                    const float py = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
                    const Float2 pf = sampleFlowBilinear(prevFlow, prevW, prevH, px, py);
                    initFlow = {pf.x * 2.0f, pf.y * 2.0f};
                }

                // Build candidate base centers: upsampled coarse flow, zero, and downsampled engine MV
                Float2 candidates[3];
                uint32_t candCount = 0;
                candidates[candCount++] = initFlow;
                candidates[candCount++] = {0.0f, 0.0f};
                if (hasGeomMv) {
                    const uint32_t fx = std::min(static_cast<uint32_t>((static_cast<float>(x) + 0.5f) * levelScale), fullW - 1u);
                    const uint32_t fy = std::min(static_cast<uint32_t>((static_cast<float>(y) + 0.5f) * levelScale), fullH - 1u);
                    const Float2 gmv = geomMvFull[static_cast<size_t>(fy) * fullW + fx];
                    candidates[candCount++] = {gmv.x / levelScale, gmv.y / levelScale};
                }

                const std::array<float, 9> srcPatch =
                    loadPatch3x3(srcLuma, w, h, static_cast<int32_t>(x), static_cast<int32_t>(y));

                // Pick best center
                Float2 bestCenter = candidates[0];
                float bestCenterCost = 1e30f;
                for (uint32_t c = 0; c < candCount; ++c) {
                    const float dx = std::clamp(candidates[c].x, -maxFlowLevel, maxFlowLevel);
                    const float dy = std::clamp(candidates[c].y, -maxFlowLevel, maxFlowLevel);
                    const float reg = smoothnessWeight * std::sqrt(dx * dx + dy * dy);
                    const float cost = patchSad3x3(srcPatch, dstLuma, w, h,
                                                   static_cast<int32_t>(x), static_cast<int32_t>(y),
                                                   dx, dy, sadScale) + reg;
                    if (cost < bestCenterCost) {
                        bestCenterCost = cost;
                        bestCenter = {dx, dy};
                    }
                }

                // Integer search around the best center. Candidates longer than maxFlowLevel are skipped.
                Float2 best = bestCenter;
                float bestCost = bestCenterCost;
                const bool useWindow = (searchRadius == 2);
                const std::array<float, 49> win = useWindow
                    ? loadWindow7x7(dstLuma, w, h, static_cast<float>(x) + bestCenter.x,
                                    static_cast<float>(y) + bestCenter.y)
                    : std::array<float, 49>{};
                for (int32_t oy = -searchRadius; oy <= searchRadius; ++oy) {
                    for (int32_t ox = -searchRadius; ox <= searchRadius; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        const float dx = bestCenter.x + static_cast<float>(ox);
                        const float dy = bestCenter.y + static_cast<float>(oy);
                        if (std::fabs(dx) > maxFlowLevel || std::fabs(dy) > maxFlowLevel) continue;
                        const float reg = smoothnessWeight * std::sqrt(dx * dx + dy * dy);
                        const float sad = useWindow
                            ? windowSad3x3(srcPatch, win, ox, oy, sadScale)
                            : patchSad3x3(srcPatch, dstLuma, w, h, static_cast<int32_t>(x),
                                          static_cast<int32_t>(y), dx, dy, sadScale);
                        const float cost = sad + reg;
                        if (cost < bestCost) {
                            bestCost = cost;
                            best = {dx, dy};
                        }
                    }
                }

                // Separable parabolic subpixel refinement: both 1D parabolas are fitted around the
                // same center (the integer-search winner), then both offsets are applied. (The old
                // code sampled the Y parabola at the X-refined position but reused the cost of the
                // unrefined center, i.e. three samples of two different curves.)
                const Float2 c = best;
                const int32_t ix = static_cast<int32_t>(x);
                const int32_t iy = static_cast<int32_t>(y);
                const float cMid = patchSad3x3(srcPatch, dstLuma, w, h, ix, iy, c.x, c.y, sadScale);
                const float cLm = patchSad3x3(srcPatch, dstLuma, w, h, ix, iy, c.x - 0.5f, c.y, sadScale);
                const float cLp = patchSad3x3(srcPatch, dstLuma, w, h, ix, iy, c.x + 0.5f, c.y, sadScale);
                const float cUm = patchSad3x3(srcPatch, dstLuma, w, h, ix, iy, c.x, c.y - 0.5f, sadScale);
                const float cUp = patchSad3x3(srcPatch, dstLuma, w, h, ix, iy, c.x, c.y + 0.5f, sadScale);
                const float denX = cLm - 2.0f * cMid + cLp;
                if (denX > 1e-5f) {
                    const float offX = std::clamp(0.25f * (cLm - cLp) / denX, -0.5f, 0.5f);
                    best.x = std::clamp(c.x + offX, -maxFlowLevel, maxFlowLevel);
                }
                const float denY = cUm - 2.0f * cMid + cUp;
                if (denY > 1e-5f) {
                    const float offY = std::clamp(0.25f * (cUm - cUp) / denY, -0.5f, 0.5f);
                    best.y = std::clamp(c.y + offY, -maxFlowLevel, maxFlowLevel);
                }

                outFlow[static_cast<size_t>(y) * w + x] = best;
            }
        }
    }, 32u);
}

inline float smoothstep(float edge0, float edge1, float x) noexcept {
    const float t = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

void computeHybridOpticalFlowCpu(const CpuFrameInputs& inputs,
                                 const LumaPyramid& pyr0,
                                 const LumaPyramid& pyr1,
                                 const OpticalFlowConfig& cfg,
                                 HybridFlowResult& outFlow) {
    const uint32_t W = inputs.width;
    const uint32_t H = inputs.height;
    const size_t N = static_cast<size_t>(W) * H;

    outFlow.width = W;
    outFlow.height = H;
    outFlow.flow0To1.resize(N);
    outFlow.flow1To0.resize(N);
    outFlow.fbErr0.resize(N);
    outFlow.fbErr1.resize(N);
    outFlow.photoWeight0.assign(N, 0.0f);
    outFlow.photoWeight1.assign(N, 0.0f);

    const bool hasMv01 = (inputs.mv0To1.size() >= N);
    const bool hasMv10 = (inputs.mv1To0.size() >= N);

    // Engine MVs are untrusted: NaN/Inf -> 0 and clamped (sanitizeMotionVector, as on the GPU).
    auto& sc = outFlow.scratch;
    auto sanitizeInto = [&](std::span<const Float2> src, std::vector<Float2>& dst) -> std::span<const Float2> {
        if (src.size() < N) return {};
        dst.resize(N);
        cynnl::parallelFor(static_cast<uint32_t>(N), [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t i = b; i < e; ++i) dst[i] = sanitizeMotionVector(src[i]);
        }, 16384u);
        return dst;
    };
    const std::span<const Float2> mv01 = sanitizeInto(inputs.mv0To1, sc.mv01);
    const std::span<const Float2> mv10 = sanitizeInto(inputs.mv1To0, sc.mv10);

    std::vector<Float2>& f01_16 = sc.f01_16;
    std::vector<Float2>& f01_8 = sc.f01_8;
    std::vector<Float2>& f01_4 = sc.f01_4;
    std::vector<Float2>& f10_16 = sc.f10_16;
    std::vector<Float2>& f10_8 = sc.f10_8;
    std::vector<Float2>& f10_4 = sc.f10_4;

    // Exposure of the pair: SADs are scaled to the level the thresholds are tuned at.
    const float sadScale = computeExposureScale(pyr0, pyr1);
    outFlow.exposureScale = sadScale;

    const bool refineMv = refinesEngineMotionVectors(cfg, hasMv01, hasMv10);
    const bool runPhoto = refineMv || !hasMv01 || !hasMv10;
    if (runPhoto) {
        // Coarse-to-fine F_{0->1}
        refineFlowLevel(pyr0.luma16, pyr1.luma16, pyr0.w16, pyr0.h16,
                        {}, 0, 0, mv01, W, H, 16.0f, hasMv01,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 16.0f, sadScale, f01_16);
        refineFlowLevel(pyr0.luma8, pyr1.luma8, pyr0.w8, pyr0.h8,
                        f01_16, pyr0.w16, pyr0.h16, mv01, W, H, 8.0f, hasMv01,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 8.0f, sadScale, f01_8);
        refineFlowLevel(pyr0.luma4, pyr1.luma4, pyr0.w4, pyr0.h4,
                        f01_8, pyr0.w8, pyr0.h8, mv01, W, H, 4.0f, hasMv01,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 4.0f, sadScale, f01_4);

        // Coarse-to-fine F_{1->0}
        refineFlowLevel(pyr1.luma16, pyr0.luma16, pyr1.w16, pyr1.h16,
                        {}, 0, 0, mv10, W, H, 16.0f, hasMv10,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 16.0f, sadScale, f10_16);
        refineFlowLevel(pyr1.luma8, pyr0.luma8, pyr1.w8, pyr1.h8,
                        f10_16, pyr1.w16, pyr1.h16, mv10, W, H, 8.0f, hasMv10,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 8.0f, sadScale, f10_8);
        refineFlowLevel(pyr1.luma4, pyr0.luma4, pyr1.w4, pyr1.h4,
                        f10_8, pyr1.w8, pyr1.h8, mv10, W, H, 4.0f, hasMv10,
                        cfg.searchRadiusCoarse, cfg.smoothnessWeight, cfg.maxFlowPx / 4.0f, sadScale, f10_4);
    }

    const bool hasDepth = (inputs.depth0.size() >= N && inputs.depth1.size() >= N);

    // Helper: multi-step RGB photometric refinement restricted to compatible depth layer
    auto refinePhotometricAtPixel = [&](std::span<const Float4> srcCol,
                                        std::span<const Float4> dstCol,
                                        std::span<const float> srcZ,
                                        std::span<const float> dstZ,
                                        uint32_t x, uint32_t y,
                                        Float2 pyrCand,
                                        Float2 gmvCand,
                                        bool checkDepth,
                                        float zSrc,
                                        float& outBestSad) -> Float2 {
        auto evalCand = [&](float dx, float dy) -> float {
            const float tx = static_cast<float>(x) + dx;
            const float ty = static_cast<float>(y) + dy;
            if (tx < 0.0f || tx > static_cast<float>(W - 1u) ||
                ty < 0.0f || ty > static_cast<float>(H - 1u)) {
                return 1e9f;
            }
            if (checkDepth) {
                const float zDst = sampleDepthNearest(dstZ, W, H, tx, ty);
                if (std::fabs(zSrc - zDst) > 0.045f) {
                    return 1e9f;
                }
            }
            const float dgx = dx - gmvCand.x;
            const float dgy = dy - gmvCand.y;
            const float reg = 0.003f * std::sqrt(dgx * dgx + dgy * dgy);
            return fullPatchSadCross5(srcCol, dstCol, W, H,
                                      static_cast<int32_t>(x), static_cast<int32_t>(y), dx, dy, sadScale) + reg;
        };

        Float2 best = pyrCand;
        float bestS = evalCand(best.x, best.y);
        const float sGmv = evalCand(gmvCand.x, gmvCand.y);
        if (sGmv < bestS) {
            bestS = sGmv;
            best = gmvCand;
        }
        (void)srcZ;

        // Fast 4-step 4-direction refinement: 6px -> 3px -> 1.5px -> 0.5px
        static constexpr float kSteps[4] = {6.0f, 3.0f, 1.5f, 0.5f};
        static constexpr float kOx[4] = {-1.0f, 1.0f, 0.0f, 0.0f};
        static constexpr float kOy[4] = {0.0f, 0.0f, -1.0f, 1.0f};
        for (float step : kSteps) {
            const Float2 center = best;
            for (int d = 0; d < 4; ++d) {
                const float cx = std::clamp(center.x + kOx[d] * step, -cfg.maxFlowPx, cfg.maxFlowPx);
                const float cy = std::clamp(center.y + kOy[d] * step, -cfg.maxFlowPx, cfg.maxFlowPx);
                const float s = evalCand(cx, cy);
                if (s < bestS) {
                    bestS = s;
                    best = {cx, cy};
                }
            }
        }
        outBestSad = bestS;
        return best;
    };

    // Full-res Hybrid Fusion: fast 1-tap early-out for solid geometry pixels;
    // switches smoothly to depth-consistent photometric flow on dynamic shadows & glossy reflections!
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const float y4 = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;
            for (uint32_t x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                const float x4 = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;

                // F0 -> F1
                if (hasMv01 && refineMv) {
                    const Float2 gmv = mv01[idx];
                    float alpha = 0.0f;
                    Float2 photo01 = gmv;
                    // 1-tap RGB early-out skips 90%+ of solid geometry immediately!
                    const float cDiff = fullCenterRgbDiff(inputs.color0, inputs.color1, W, H,
                                                          static_cast<int32_t>(x), static_cast<int32_t>(y),
                                                          gmv.x, gmv.y, sadScale);
                    if (cDiff > cfg.photoMargin * 0.7f) {
                        const float z0 = hasDepth ? inputs.depth0[idx] : 0.5f;
                        bool sameSurfaceVisible = true;
                        if (hasDepth) {
                            const float z1Geom = sampleDepthNearest(inputs.depth1, W, H,
                                                                    static_cast<float>(x) + gmv.x,
                                                                    static_cast<float>(y) + gmv.y);
                            if (std::fabs(z0 - z1Geom) > 0.03f) {
                                sameSurfaceVisible = false;
                            }
                        }
                        if (sameSurfaceVisible) {
                            const float sadGeom = fullPatchSadCross5(inputs.color0, inputs.color1, W, H,
                                                                     static_cast<int32_t>(x), static_cast<int32_t>(y),
                                                                     gmv.x, gmv.y, sadScale);
                            if (sadGeom > cfg.photoMargin) {
                                Float2 pyr01{0.0f, 0.0f};
                                if (runPhoto) {
                                    const Float2 p4 = sampleFlowBilinear(f01_4, pyr0.w4, pyr0.h4, x4, y4);
                                    pyr01 = {p4.x * 4.0f, p4.y * 4.0f};
                                }
                                float sadPhoto = sadGeom;
                                photo01 = refinePhotometricAtPixel(inputs.color0, inputs.color1,
                                                                   inputs.depth0, inputs.depth1,
                                                                   x, y, pyr01, gmv, hasDepth, z0, sadPhoto);
                                alpha = smoothstep(cfg.photoMargin, cfg.photoMargin * 2.5f, sadGeom - sadPhoto);
                            }
                        }
                    }
                    outFlow.flow0To1[idx] = {
                        gmv.x + alpha * (photo01.x - gmv.x),
                        gmv.y + alpha * (photo01.y - gmv.y)
                    };
                    outFlow.photoWeight0[idx] = alpha;
                } else if (hasMv01) {
                    outFlow.flow0To1[idx] = mv01[idx];
                    outFlow.photoWeight0[idx] = 0.0f;
                } else {
                    Float2 pyr01{0.0f, 0.0f};
                    if (runPhoto) {
                        const Float2 p4 = sampleFlowBilinear(f01_4, pyr0.w4, pyr0.h4, x4, y4);
                        pyr01 = {p4.x * 4.0f, p4.y * 4.0f};
                    }
                    float dummySad = 0.0f;
                    outFlow.flow0To1[idx] = refinePhotometricAtPixel(
                        inputs.color0, inputs.color1, inputs.depth0, inputs.depth1,
                        x, y, pyr01, pyr01, false, 0.5f, dummySad);
                    outFlow.photoWeight0[idx] = 1.0f;
                }

                // F1 -> F0
                if (hasMv10 && refineMv) {
                    const Float2 gmv = mv10[idx];
                    float alpha = 0.0f;
                    Float2 photo10 = gmv;
                    const float cDiff = fullCenterRgbDiff(inputs.color1, inputs.color0, W, H,
                                                          static_cast<int32_t>(x), static_cast<int32_t>(y),
                                                          gmv.x, gmv.y, sadScale);
                    if (cDiff > cfg.photoMargin * 0.7f) {
                        const float z1 = hasDepth ? inputs.depth1[idx] : 0.5f;
                        bool sameSurfaceVisible = true;
                        if (hasDepth) {
                            const float z0Geom = sampleDepthNearest(inputs.depth0, W, H,
                                                                    static_cast<float>(x) + gmv.x,
                                                                    static_cast<float>(y) + gmv.y);
                            if (std::fabs(z1 - z0Geom) > 0.03f) {
                                sameSurfaceVisible = false;
                            }
                        }
                        if (sameSurfaceVisible) {
                            const float sadGeom = fullPatchSadCross5(inputs.color1, inputs.color0, W, H,
                                                                     static_cast<int32_t>(x), static_cast<int32_t>(y),
                                                                     gmv.x, gmv.y, sadScale);
                            if (sadGeom > cfg.photoMargin) {
                                Float2 pyr10{0.0f, 0.0f};
                                if (runPhoto) {
                                    const Float2 p4 = sampleFlowBilinear(f10_4, pyr1.w4, pyr1.h4, x4, y4);
                                    pyr10 = {p4.x * 4.0f, p4.y * 4.0f};
                                }
                                float sadPhoto = sadGeom;
                                photo10 = refinePhotometricAtPixel(inputs.color1, inputs.color0,
                                                                   inputs.depth1, inputs.depth0,
                                                                   x, y, pyr10, gmv, hasDepth, z1, sadPhoto);
                                alpha = smoothstep(cfg.photoMargin, cfg.photoMargin * 2.5f, sadGeom - sadPhoto);
                            }
                        }
                    }
                    outFlow.flow1To0[idx] = {
                        gmv.x + alpha * (photo10.x - gmv.x),
                        gmv.y + alpha * (photo10.y - gmv.y)
                    };
                    outFlow.photoWeight1[idx] = alpha;
                } else if (hasMv10) {
                    outFlow.flow1To0[idx] = mv10[idx];
                    outFlow.photoWeight1[idx] = 0.0f;
                } else {
                    Float2 pyr10{0.0f, 0.0f};
                    if (runPhoto) {
                        const Float2 p4 = sampleFlowBilinear(f10_4, pyr1.w4, pyr1.h4, x4, y4);
                        pyr10 = {p4.x * 4.0f, p4.y * 4.0f};
                    }
                    float dummySad = 0.0f;
                    outFlow.flow1To0[idx] = refinePhotometricAtPixel(
                        inputs.color1, inputs.color0, inputs.depth1, inputs.depth0,
                        x, y, pyr10, pyr10, false, 0.5f, dummySad);
                    outFlow.photoWeight1[idx] = 1.0f;
                }
            }
        }
    }, 32u);

    // Bidirectional consistency gate for photometric overrides:
    // If a photometric override is not forward-backward consistent, fall back smoothly to geometric MV!
    if (hasMv01 && hasMv10 && refineMv) {
        std::vector<Float2>& gated01 = sc.gated01;
        std::vector<Float2>& gated10 = sc.gated10;
        gated01 = outFlow.flow0To1;
        gated10 = outFlow.flow1To0;
        cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y) * W + x;
                    if (outFlow.photoWeight0[idx] > 0.0f) {
                        const Float2 f01 = outFlow.flow0To1[idx];
                        const Float2 b10 = sampleFlowBilinear(outFlow.flow1To0, W, H,
                                                              static_cast<float>(x) + f01.x,
                                                              static_cast<float>(y) + f01.y);
                        const float err = std::sqrt((f01.x + b10.x) * (f01.x + b10.x) +
                                                    (f01.y + b10.y) * (f01.y + b10.y));
                        const float keep = 1.0f - smoothstep(1.5f, 3.5f, err);
                        const float newA = outFlow.photoWeight0[idx] * keep;
                        // f01 = gmv + pw * (photo - gmv), so scaling the override by keep is
                        // gmv + keep * (f01 - gmv): no division by pw.
                        const Float2 gmv = mv01[idx];
                        gated01[idx] = {gmv.x + keep * (f01.x - gmv.x), gmv.y + keep * (f01.y - gmv.y)};
                        outFlow.photoWeight0[idx] = newA;
                    }
                    if (outFlow.photoWeight1[idx] > 0.0f) {
                        const Float2 f10 = outFlow.flow1To0[idx];
                        const Float2 b01 = sampleFlowBilinear(outFlow.flow0To1, W, H,
                                                              static_cast<float>(x) + f10.x,
                                                              static_cast<float>(y) + f10.y);
                        const float err = std::sqrt((f10.x + b01.x) * (f10.x + b01.x) +
                                                    (f10.y + b01.y) * (f10.y + b01.y));
                        const float keep = 1.0f - smoothstep(1.5f, 3.5f, err);
                        const float newA = outFlow.photoWeight1[idx] * keep;
                        // f10 = gmv + pw * (photo - gmv), so scaling the override by keep is
                        // gmv + keep * (f10 - gmv): no division by pw.
                        const Float2 gmv = mv10[idx];
                        gated10[idx] = {gmv.x + keep * (f10.x - gmv.x), gmv.y + keep * (f10.y - gmv.y)};
                        outFlow.photoWeight1[idx] = newA;
                    }
                }
            }
        }, 32u);
        outFlow.flow0To1.swap(gated01);
        outFlow.flow1To0.swap(gated10);
    }

    // Forward-Backward consistency errors + largest hybrid flow magnitude (max(|F01|, |F10|) over all
    // pixels as mainFlowFbErr does on the GPU)
    sc.rowMaxMag.assign(H, 0.0f);
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            float rowMax = 0.0f;
            for (uint32_t x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                const Float2 f01 = outFlow.flow0To1[idx];
                const Float2 b10 = sampleFlowBilinear(outFlow.flow1To0, W, H,
                                                      static_cast<float>(x) + f01.x,
                                                      static_cast<float>(y) + f01.y);
                const float ex0 = f01.x + b10.x;
                const float ey0 = f01.y + b10.y;
                outFlow.fbErr0[idx] = std::sqrt(ex0 * ex0 + ey0 * ey0);

                const Float2 f10 = outFlow.flow1To0[idx];
                const Float2 b01 = sampleFlowBilinear(outFlow.flow0To1, W, H,
                                                      static_cast<float>(x) + f10.x,
                                                      static_cast<float>(y) + f10.y);
                const float ex1 = f10.x + b01.x;
                const float ey1 = f10.y + b01.y;
                outFlow.fbErr1[idx] = std::sqrt(ex1 * ex1 + ey1 * ey1);
                rowMax = std::max({rowMax, std::sqrt(f01.x * f01.x + f01.y * f01.y),
                                   std::sqrt(f10.x * f10.x + f10.y * f10.y)});
            }
            sc.rowMaxMag[y] = rowMax;
        }
    }, 32u);
    outFlow.maxFlowMagPx = 0.0f;
    for (float m : sc.rowMaxMag) outFlow.maxFlowMagPx = std::max(outFlow.maxFlowMagPx, m);
}

uint32_t countFlowAbove(const HybridFlowResult& flow, float limitPx) {
    const size_t rows = flow.height;
    const size_t W = flow.width;
    std::atomic<uint32_t> total{0u};
    cynnl::parallelFor(static_cast<uint32_t>(rows), [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        uint32_t n = 0;
        for (size_t i = yBegin * W; i < yEnd * W; ++i) {
            const Float2 a = flow.flow0To1[i];
            const Float2 b = flow.flow1To0[i];
            const float mag = std::max(std::sqrt(a.x * a.x + a.y * a.y), std::sqrt(b.x * b.x + b.y * b.y));
            n += (mag > limitPx) ? 1u : 0u;
        }
        total.fetch_add(n, std::memory_order_relaxed);
    }, 32u);
    return total.load(std::memory_order_relaxed);
}

void visualizeFlowToRgba(std::span<const Float2> flow,
                         uint32_t width,
                         uint32_t height,
                         float maxMagPx,
                         std::vector<Float4>& outRgba) {
    const size_t n = static_cast<size_t>(width) * height;
    outRgba.resize(n);
    const float invMax = 1.0f / std::max(maxMagPx, 1e-4f);
    constexpr float kTwoPi = 6.28318530717958647692f;

    for (size_t i = 0; i < n; ++i) {
        const float vx = flow[i].x;
        const float vy = flow[i].y;
        const float mag = std::clamp(std::sqrt(vx * vx + vy * vy) * invMax, 0.0f, 1.0f);
        float angle = std::atan2(vy, vx);
        if (angle < 0.0f) angle += kTwoPi;
        const float h = (angle / kTwoPi) * 6.0f;
        const int sector = static_cast<int>(std::floor(h)) % 6;
        const float f = h - std::floor(h);
        float r = 0.0f, g = 0.0f, b = 0.0f;
        switch (sector) {
        case 0: r = 1.0f;     g = f;        b = 0.0f;     break;
        case 1: r = 1.0f - f; g = 1.0f;     b = 0.0f;     break;
        case 2: r = 0.0f;     g = 1.0f;     b = f;        break;
        case 3: r = 0.0f;     g = 1.0f - f; b = 1.0f;     break;
        case 4: r = f;        g = 0.0f;     b = 1.0f;     break;
        default:r = 1.0f;     g = 0.0f;     b = 1.0f - f; break;
        }
        // Blend from white (0 flow) to saturated color (max flow)
        outRgba[i] = {
            1.0f - mag + mag * r,
            1.0f - mag + mag * g,
            1.0f - mag + mag * b,
            1.0f
        };
    }
}

} // namespace cynfi
