// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

module luma_pyramid;

import cynfi;

struct Down4PC {
    uint fullW;
    uint fullH;
    uint dstW;
    uint dstH;
};

[[vk::push_constant]]
ConstantBuffer<Down4PC> pcDown4;

[[vk::binding(0, 0)]] StructuredBuffer<float4>  gSrcRgba;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gDstLuma;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainLumaDown4(uint3 tid : SV_DispatchThreadID) {
    uint x4 = tid.x;
    uint y4 = tid.y;
    if (x4 >= pcDown4.dstW || y4 >= pcDown4.dstH) return;

    uint sy0 = y4 * 4u;
    uint sx0 = x4 * 4u;
    uint sy1 = min(sy0 + 4u, pcDown4.fullH);
    uint sx1 = min(sx0 + 4u, pcDown4.fullW);

    float sum = 0.0;
    uint cnt = 0u;
    for (uint sy = sy0; sy < sy1; ++sy) {
        uint row = sy * pcDown4.fullW;
        for (uint sx = sx0; sx < sx1; ++sx) {
            sum += cynfiRgbToLuma(gSrcRgba[row + sx].xyz);
            cnt += 1u;
        }
    }
    gDstLuma[y4 * pcDown4.dstW + x4] = (cnt > 0u) ? (sum / float(cnt)) : 0.0;
}

struct Down2PC {
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
};

[[vk::push_constant]]
ConstantBuffer<Down2PC> pcDown2;

[[vk::binding(0, 0)]] StructuredBuffer<float>   gSrcLuma;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gDstLuma2;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainLumaDown2(uint3 tid : SV_DispatchThreadID) {
    uint dx = tid.x;
    uint dy = tid.y;
    if (dx >= pcDown2.dstW || dy >= pcDown2.dstH) return;

    float sum = 0.0;
    uint cnt = 0u;
    for (uint oy = 0u; oy < 2u && (dy * 2u + oy) < pcDown2.srcH; ++oy) {
        for (uint ox = 0u; ox < 2u && (dx * 2u + ox) < pcDown2.srcW; ++ox) {
            sum += gSrcLuma[(dy * 2u + oy) * pcDown2.srcW + (dx * 2u + ox)];
            cnt += 1u;
        }
    }
    gDstLuma2[dy * pcDown2.dstW + dx] = (cnt > 0u) ? (sum / float(cnt)) : 0.0;
}

// ===========================================================================
// SceneCutDetector (single 64-thread workgroup reducing 1/16 pyramid stats)
// ===========================================================================
struct SceneCutPC {
    uint  fullW;
    uint  fullH;
    uint  w16;
    uint  h16;
    uint  hasMv01;
    uint  hasMv10;
    float meanLumaDiffThresh;
    float warpedLumaSadThresh;
    float rawLumaSadThresh;
    float mvDivergenceThresh;
    float mvConsistencyEpsPx;
    float maxSafeMvPx;
};

[[vk::push_constant]]
ConstantBuffer<SceneCutPC> pcCut;

[[vk::binding(0, 0)]] StructuredBuffer<float>                    gLuma16_0;
[[vk::binding(1, 0)]] StructuredBuffer<float>                    gLuma16_1;
[[vk::binding(2, 0)]] StructuredBuffer<float2>                   gMv01Cut;
[[vk::binding(3, 0)]] StructuredBuffer<float2>                   gMv10Cut;
[[vk::binding(4, 0)]] RWStructuredBuffer<CynfiSceneCutGpuResult> gCutOut;

groupshared float sSumY0[64];
groupshared float sSumY1[64];
groupshared float sSumRaw[64];
groupshared float sSumWarp[64];
groupshared uint  sDivCnt[64];
groupshared float sMaxMag[64];
groupshared float2 sExposure[64];

// kSceneCutMaxLuma of types.hpp: exposure-normalised limit of a cell in the scene-cut averages.
static const float kSceneCutMaxLuma = 2.0;

// Same as limitLuma in scene_cut.cpp.
float limitLuma(float v, float maxLuma) {
    return isfinite(v) ? clamp(v, 0.0, maxLuma) : 0.0;
}

float sampleLuma16Bilinear(StructuredBuffer<float> img, uint w, uint h, float fx, float fy, float maxLuma) {
    float cx = clamp(fx, 0.0, float(w - 1u));
    float cy = clamp(fy, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    float v00 = limitLuma(img[y0 * w + x0], maxLuma);
    float v10 = limitLuma(img[y0 * w + x1], maxLuma);
    float v01 = limitLuma(img[y1 * w + x0], maxLuma);
    float v11 = limitLuma(img[y1 * w + x1], maxLuma);
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11);
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainSceneCutStats(uint3 ltid : SV_GroupThreadID) {
    uint lane = ltid.x;
    uint total = pcCut.w16 * pcCut.h16;

    // First the exposure of the pair: the statistics need it to limit the luma of each cell.
    float2 exposure = float2(0.0, 0.0);
    for (uint i = lane; i < total; i += 64u) {
        exposure += cynfiExposureTerm(gLuma16_0[i]) + cynfiExposureTerm(gLuma16_1[i]);
    }
    sExposure[lane] = exposure;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) sExposure[lane] += sExposure[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    // Linear luma has no upper bound: averaged as it is, one cell holding the sun outweighs the rest
    // of the frame. Every cell is limited, before the bilinear lookup too.
    float e = cynfiExposureScale(sExposure[0]);
    float maxLuma = kSceneCutMaxLuma / e;

    float sumY0 = 0.0;
    float sumY1 = 0.0;
    float sumRaw = 0.0;
    float sumWarp = 0.0;
    uint  divCnt = 0u;
    float maxMag = 0.0;

    for (uint idx = lane; idx < total; idx += 64u) {
        uint y = idx / pcCut.w16;
        uint x = idx - y * pcCut.w16;

        float y0 = limitLuma(gLuma16_0[idx], maxLuma);
        float y1 = limitLuma(gLuma16_1[idx], maxLuma);
        sumY0 += y0;
        sumY1 += y1;
        sumRaw += abs(y0 - y1);

        float2 mv = float2(0.0, 0.0);
        uint fx = min(x * 16u + 8u, pcCut.fullW - 1u);
        uint fy = min(y * 16u + 8u, pcCut.fullH - 1u);
        if (pcCut.hasMv01 != 0u) {
            mv = cynfiSanitizeMv(gMv01Cut[fy * pcCut.fullW + fx]);
        } else if (pcCut.hasMv10 != 0u) {
            mv = -cynfiSanitizeMv(gMv10Cut[fy * pcCut.fullW + fx]);
        }

        float mag = length(mv);
        maxMag = max(maxMag, mag);

        float wx = float(x) + mv.x * (1.0 / 16.0);
        float wy = float(y) + mv.y * (1.0 / 16.0);
        float y1w = sampleLuma16Bilinear(gLuma16_1, pcCut.w16, pcCut.h16, wx, wy, maxLuma);
        sumWarp += abs(y0 - y1w);

        bool div = (mag > pcCut.maxSafeMvPx);
        if (!div && pcCut.hasMv01 != 0u && pcCut.hasMv10 != 0u) {
            int tx = clamp(cynfiRoundHalfUp(float(fx) + mv.x), 0, int(pcCut.fullW) - 1);
            int ty = clamp(cynfiRoundHalfUp(float(fy) + mv.y), 0, int(pcCut.fullH) - 1);
            float2 bmv = cynfiSanitizeMv(gMv10Cut[uint(ty) * pcCut.fullW + uint(tx)]);
            float fbErr = length(mv + bmv);
            if (fbErr > pcCut.mvConsistencyEpsPx) {
                div = true;
            }
        }
        if (div) divCnt += 1u;
    }

    sSumY0[lane]   = sumY0;
    sSumY1[lane]   = sumY1;
    sSumRaw[lane]  = sumRaw;
    sSumWarp[lane] = sumWarp;
    sDivCnt[lane]  = divCnt;
    sMaxMag[lane]  = maxMag;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            sSumY0[lane]   += sSumY0[lane + stride];
            sSumY1[lane]   += sSumY1[lane + stride];
            sSumRaw[lane]  += sSumRaw[lane + stride];
            sSumWarp[lane] += sSumWarp[lane + stride];
            sDivCnt[lane]  += sDivCnt[lane + stride];
            sMaxMag[lane]   = max(sMaxMag[lane], sMaxMag[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u) {
        float invN = (total > 0u) ? (1.0 / float(total)) : 0.0;
        CynfiSceneCutGpuResult res;
        res.meanLuma0     = sSumY0[0] * invN;
        res.meanLuma1     = sSumY1[0] * invN;
        res.meanLumaDiff  = abs(res.meanLuma0 - res.meanLuma1);
        res.rawLumaSad    = sSumRaw[0] * invN;
        res.warpedLumaSad = sSumWarp[0] * invN;
        res.mvDivergence  = float(sDivCnt[0]) * invN;
        res.maxFlowMagPx  = sMaxMag[0];
        res.exposureScale = e;
        // The luma statistics keep the units of the inputs; the thresholds apply at the reference exposure.
        bool cut = (res.meanLumaDiff * e > pcCut.meanLumaDiffThresh) ||
                   (res.warpedLumaSad * e > pcCut.warpedLumaSadThresh) ||
                   (res.rawLumaSad * e > pcCut.rawLumaSadThresh && res.mvDivergence > pcCut.mvDivergenceThresh);
        res.isSceneCut = cut ? 1u : 0u;
        res.unsafeFlowPixels = 0u; // counted by mainFlowFbErr
        gCutOut[0] = res;
    }
}
