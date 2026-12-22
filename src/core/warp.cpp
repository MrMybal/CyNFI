// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/warp.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>

namespace cynfi {

namespace {

constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
// A source pixel splats onto the (up to) 2x2 target pixels within this distance on each axis.
constexpr float kSplatRadiusPx = 0.72f;
// Without depth, the source with the most consistent flow (lowest FB error) wins, quantized to
// 1/16 px so the CPU and GPU (whose sqrt/FMA may differ by one ulp) agree.
constexpr float kNoDepthFbErrScale = 16.0f;
constexpr float kNoDepthFbErrMax   = 4095.0f;

// Depth in [0, 1], NaN/Inf -> far. Written so that -0.0 also maps to +0.0 (its bit pattern would
// otherwise sort after every positive depth).
inline float sanitizeDepth(float z) noexcept {
    if (!std::isfinite(z)) return 1.0f;
    return (z > 0.0f) ? std::min(z, 1.0f) : 0.0f;
}

// Closest-first ordering key of a source pixel (pass A). Positive floats sort like their bits.
inline uint32_t depthOrderKey(bool hasDepth, float z, float fbErr) noexcept {
    if (hasDepth) {
        return std::bit_cast<uint32_t>(z);
    }
    const float e = std::isfinite(fbErr) ? std::clamp(fbErr, 0.0f, kNoDepthFbErrMax) : kNoDepthFbErrMax;
    return static_cast<uint32_t>(e * kNoDepthFbErrScale);
}

inline void atomicMinU32(uint32_t& target, uint32_t v) noexcept {
    std::atomic_ref<uint32_t> a(target);
    uint32_t cur = a.load(std::memory_order_relaxed);
    while (v < cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

inline Float4 sanitizeColor(float r, float g, float b) noexcept {
    const auto fix = [](float c) {
        return std::isfinite(c) ? std::clamp(c, -kMaxFeatureColor, kMaxFeatureColor) : 0.0f;
    };
    return {fix(r), fix(g), fix(b), 1.0f};
}

inline Float4 sampleColorBilinear(std::span<const Float4> img,
                                  uint32_t w,
                                  uint32_t h,
                                  float x,
                                  float y) noexcept {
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

    // Same association as warp_z.slang: lerp in x, then in y.
    const auto mix = [&](float a00, float a10, float a01, float a11) {
        return (1.0f - wy) * ((1.0f - wx) * a00 + wx * a10) + wy * ((1.0f - wx) * a01 + wx * a11);
    };
    // HDR guard: the warped colors feed the FP16 network paths (finite, |c| <= kMaxFeatureColor).
    return sanitizeColor(mix(c00.r, c10.r, c01.r, c11.r),
                         mix(c00.g, c10.g, c01.g, c11.g),
                         mix(c00.b, c10.b, c01.b, c11.b));
}

inline Float2 sampleVecBilinear(std::span<const Float2> v, uint32_t w, uint32_t h, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1u));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);
    const Float2 f00 = sanitizeMotionVector(v[static_cast<size_t>(y0) * w + x0]);
    const Float2 f10 = sanitizeMotionVector(v[static_cast<size_t>(y0) * w + x1]);
    const Float2 f01 = sanitizeMotionVector(v[static_cast<size_t>(y1) * w + x0]);
    const Float2 f11 = sanitizeMotionVector(v[static_cast<size_t>(y1) * w + x1]);
    return {
        (1.0f - wy) * ((1.0f - wx) * f00.x + wx * f10.x) + wy * ((1.0f - wx) * f01.x + wx * f11.x),
        (1.0f - wy) * ((1.0f - wx) * f00.y + wx * f10.y) + wy * ((1.0f - wx) * f01.y + wx * f11.y)
    };
}

// Visits the (up to) 2x2 target pixels a source pixel displaced to (tx, ty) splats onto.
template <typename Fn>
inline void forEachSplatTarget(float tx, float ty, uint32_t W, uint32_t H, Fn&& fn) {
    const int32_t bx = static_cast<int32_t>(std::floor(tx));
    const int32_t by = static_cast<int32_t>(std::floor(ty));
    for (int32_t oy = 0; oy <= 1; ++oy) {
        const int32_t qy = by + oy;
        if (qy < 0 || qy >= static_cast<int32_t>(H)) continue;
        if (std::fabs(ty - static_cast<float>(qy)) > kSplatRadiusPx) continue;
        for (int32_t ox = 0; ox <= 1; ++ox) {
            const int32_t qx = bx + ox;
            if (qx < 0 || qx >= static_cast<int32_t>(W)) continue;
            if (std::fabs(tx - static_cast<float>(qx)) > kSplatRadiusPx) continue;
            fn(static_cast<size_t>(qy) * W + static_cast<size_t>(qx));
        }
    }
}

// Deterministic closest-first forward splat (2x2 footprint) + crisp bilinear backward gather.
//   Pass A: per target, min of the source ordering key (exact float depth, or quantized FB error).
//   Pass B: per target, min source index among the sources that hit pass A's key (unique winner).
//   Pass C: gather from the winner. Same three steps (and the same keys) as warp_z.slang.
void forwardSplatAndGather(std::span<const Float4> srcColor,
                           std::span<const float> srcDepth, // empty: no depth (see depthOrderKey)
                           std::span<const Float2> dispField, // displacement from src -> target (pixels)
                           std::span<const float> srcFbErr,
                           std::span<const float> srcPhotoW,
                           uint32_t W,
                           uint32_t H,
                           std::vector<uint32_t>& zKey,
                           std::vector<uint32_t>& winIdx,
                           std::vector<Float4>& outColor,
                           std::vector<float>& outDepth,
                           std::vector<float>& outValid,
                           std::vector<float>& outFbErr,
                           std::vector<float>& outFlowMag,
                           std::vector<float>& outPhotoW) {
    const size_t N = static_cast<size_t>(W) * H;
    const bool hasDepth = !srcDepth.empty();
    const bool hasFb = !srcFbErr.empty();

    zKey.assign(N, kEmptyKey);
    winIdx.assign(N, kEmptyKey);

    auto srcKey = [&](size_t idx) {
        const float z = hasDepth ? sanitizeDepth(srcDepth[idx]) : 0.5f;
        return depthOrderKey(hasDepth, z, hasFb ? srcFbErr[idx] : 0.0f);
    };

    // Pass A: closest key per target (atomic min: order-independent, so parallel and deterministic).
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                const Float2 d = dispField[idx];
                const uint32_t key = srcKey(idx);
                forEachSplatTarget(static_cast<float>(x) + d.x, static_cast<float>(y) + d.y, W, H,
                                   [&](size_t q) { atomicMinU32(zKey[q], key); });
            }
        }
    }, 16u);

    // Pass B: lowest source index among the sources holding the winning key.
    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                const Float2 d = dispField[idx];
                const uint32_t key = srcKey(idx);
                forEachSplatTarget(static_cast<float>(x) + d.x, static_cast<float>(y) + d.y, W, H,
                                   [&](size_t q) {
                                       if (zKey[q] == key) atomicMinU32(winIdx[q], static_cast<uint32_t>(idx));
                                   });
            }
        }
    }, 16u);

    // Pass C: clean bilinear backward gather at target pixel q from its winner.
    outColor.resize(N);
    outDepth.resize(N);
    outValid.resize(N);
    outFbErr.resize(N);
    outFlowMag.resize(N);
    outPhotoW.resize(N);

    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t qIdx = static_cast<size_t>(y) * W + x;
                const uint32_t wi = winIdx[qIdx];
                if (wi != kEmptyKey) {
                    const Float2 d = dispField[wi];
                    outColor[qIdx] = sampleColorBilinear(srcColor, W, H, static_cast<float>(x) - d.x,
                                                         static_cast<float>(y) - d.y);
                    outDepth[qIdx] = hasDepth ? sanitizeDepth(srcDepth[wi]) : 0.5f;
                    outValid[qIdx] = 1.0f;
                    outFbErr[qIdx] = hasFb ? srcFbErr[wi] : 0.0f;
                    outFlowMag[qIdx] = std::sqrt(d.x * d.x + d.y * d.y);
                    outPhotoW[qIdx] = srcPhotoW.empty() ? 0.0f : srcPhotoW[wi];
                } else {
                    outColor[qIdx] = {0.0f, 0.0f, 0.0f, 1.0f};
                    outDepth[qIdx] = 1.0f;
                    outValid[qIdx] = 0.0f;
                    outFbErr[qIdx] = 4.0f;
                    outFlowMag[qIdx] = 0.0f;
                    outPhotoW[qIdx] = 0.0f;
                }
            }
        }
    }, 32u);
}

// Both depths or none: a single depth stream would compare real depths against the 0.5 default.
inline bool bothDepths(const CpuFrameInputs& in, size_t N) noexcept {
    return in.depth0.size() >= N && in.depth1.size() >= N;
}

// fraction: t (interpolation) or dt (extrapolation), clamped by the caller.
void splatBothStreams(const CpuFrameInputs& inputs,
                      const HybridFlowResult& flow,
                      std::span<const Float2> disp0,
                      std::span<const Float2> disp1,
                      bool isExtrap,
                      float fraction,
                      WarpResult& outWarp) {
    const uint32_t W = inputs.width;
    const uint32_t H = inputs.height;
    const size_t N = static_cast<size_t>(W) * H;
    const bool hasDepth = bothDepths(inputs, N);
    auto& sc = outWarp.scratch;

    outWarp.width = W;
    outWarp.height = H;
    outWarp.exposureScale = flow.exposureScale;
    forwardSplatAndGather(inputs.color0, hasDepth ? inputs.depth0 : std::span<const float>{}, disp0,
                          flow.fbErr0, flow.photoWeight0, W, H, sc.zKey, sc.winIdx,
                          outWarp.warp0, sc.d0, sc.v0, sc.fb0, sc.mag0, sc.pw0);
    forwardSplatAndGather(inputs.color1, hasDepth ? inputs.depth1 : std::span<const float>{}, disp1,
                          flow.fbErr1, flow.photoWeight1, W, H, sc.zKey, sc.winIdx,
                          outWarp.warp1, sc.d1, sc.v1, sc.fb1, sc.mag1, sc.pw1);

    outWarp.aux.resize(N);
    cynnl::parallelFor(static_cast<uint32_t>(N), [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            outWarp.aux[i] = {
                sc.d0[i], sc.d1[i], sc.v0[i], sc.v1[i], sc.fb0[i], sc.fb1[i],
                std::max(sc.mag0[i], sc.mag1[i]),
                std::max(sc.pw0[i], sc.pw1[i])
            };
            if (sc.v0[i] < 0.5f && sc.v1[i] < 0.5f) {
                // Neither frame covers this pixel. Leave in both colours what the frames show where the
                // pixel's own motion comes from, clamped to the frame (so past a border: the border,
                // continued). Last resort of the wide fill, whose reach is 32 px; a hole otherwise only
                // reads its neighbours. Same as mainWarpGather in warp_z.slang.
                const float px = static_cast<float>(i % W);
                const float py = static_cast<float>(i / W);
                Float4 c = sampleColorBilinear(inputs.color1, W, H, px - disp1[i].x, py - disp1[i].y);
                if (!isExtrap) {
                    const Float4 a = sampleColorBilinear(inputs.color0, W, H, px - disp0[i].x, py - disp0[i].y);
                    c.r = a.r + fraction * (c.r - a.r);
                    c.g = a.g + fraction * (c.g - a.g);
                    c.b = a.b + fraction * (c.b - a.b);
                }
                outWarp.warp0[i] = c;
                outWarp.warp1[i] = c;
            }
        }
    }, 4096u);
}

} // namespace

void bidirWarpZCpu(const CpuFrameInputs& inputs,
                   const HybridFlowResult& flow,
                   float t,
                   const WarpConfig& /*cfg*/,
                   WarpResult& outWarp) {
    const size_t N = static_cast<size_t>(inputs.width) * inputs.height;
    const float tc = std::isfinite(t) ? std::clamp(t, 0.0f, 1.0f) : 0.5f;

    auto& sc = outWarp.scratch;
    sc.disp0.resize(N);
    sc.disp1.resize(N);
    for (size_t i = 0; i < N; ++i) {
        sc.disp0[i] = {flow.flow0To1[i].x * tc, flow.flow0To1[i].y * tc};
        sc.disp1[i] = {flow.flow1To0[i].x * (1.0f - tc), flow.flow1To0[i].y * (1.0f - tc)};
    }
    splatBothStreams(inputs, flow, sc.disp0, sc.disp1, false, tc, outWarp);
}

void extrapWarpZCpu(const CpuFrameInputs& inputs,
                    const HybridFlowResult& flow,
                    float dt,
                    const WarpConfig& cfg,
                    WarpResult& outWarp) {
    const uint32_t W = inputs.width;
    const uint32_t H = inputs.height;
    const size_t N = static_cast<size_t>(W) * H;
    const float dtc = std::isfinite(dt) ? std::clamp(dt, 0.0f, 1.5f) : 0.5f;
    const bool hasPrev = cfg.enableExtrapAccel && (inputs.mvPrev1To0.size() >= N);
    const float accelTerm = 0.5f * dtc * (dtc + 1.0f);

    auto& sc = outWarp.scratch;
    sc.disp0.resize(N);
    sc.disp1.resize(N);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            // Forward velocity at I1 is -F_{1->0}
            const float vx1 = -flow.flow1To0[i].x;
            const float vy1 = -flow.flow1To0[i].y;
            if (hasPrev) {
                // Second-order acceleration from I_{-1} -> I_0 -> I_1. mvPrev1To0 lives on frame 0's
                // grid: read it where this I1 pixel came from in I0 (p + F_{1->0}), not at p.
                const Float2 prev = sampleVecBilinear(inputs.mvPrev1To0, W, H,
                                                      static_cast<float>(x) + flow.flow1To0[i].x,
                                                      static_cast<float>(y) + flow.flow1To0[i].y);
                const float ax = std::clamp(vx1 + prev.x, -8.0f, 8.0f); // v1 - (-prev)
                const float ay = std::clamp(vy1 + prev.y, -8.0f, 8.0f);
                sc.disp1[i] = {vx1 * dtc + ax * accelTerm, vy1 * dtc + ay * accelTerm};
            } else {
                sc.disp1[i] = {vx1 * dtc, vy1 * dtc};
            }

            // Secondary forward projection of I0 by +(1 + dt) * F_{0->1} to help fill background
            sc.disp0[i] = {flow.flow0To1[i].x * (1.0f + dtc), flow.flow0To1[i].y * (1.0f + dtc)};
        }
    }
    splatBothStreams(inputs, flow, sc.disp0, sc.disp1, true, dtc, outWarp);
}

} // namespace cynfi
