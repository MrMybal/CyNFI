// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

module hybrid_flow;

import cynfi;

// ===========================================================================
// Helpers
// ===========================================================================
float sampleLumaBilinear(StructuredBuffer<float> img, uint w, uint h, float x, float y) {
    float cx = clamp(x, 0.0, float(w - 1u));
    float cy = clamp(y, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    float v00 = img[y0 * w + x0];
    float v10 = img[y0 * w + x1];
    float v01 = img[y1 * w + x0];
    float v11 = img[y1 * w + x1];
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11);
}

float2 sampleFlowBilinear(StructuredBuffer<float2> flow, uint w, uint h, float x, float y) {
    float cx = clamp(x, 0.0, float(w - 1u));
    float cy = clamp(y, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    float2 f00 = flow[y0 * w + x0];
    float2 f10 = flow[y0 * w + x1];
    float2 f01 = flow[y1 * w + x0];
    float2 f11 = flow[y1 * w + x1];
    return (1.0 - wy) * ((1.0 - wx) * f00 + wx * f10) + wy * ((1.0 - wx) * f01 + wx * f11);
}

// The 3x3 source patch does not depend on the candidate displacement: load it once per pixel
// (instead of once per SAD, ~31 SADs per pixel) and keep it in registers.
struct LumaPatch3x3 {
    float v[9];
};

LumaPatch3x3 loadLumaPatch3x3(StructuredBuffer<float> src, uint w, uint h, int x, int y) {
    LumaPatch3x3 p;
    [ForceUnroll]
    for (int oy = -1; oy <= 1; ++oy) {
        int sy = clamp(y + oy, 0, int(h) - 1);
        [ForceUnroll]
        for (int ox = -1; ox <= 1; ++ox) {
            int sx = clamp(x + ox, 0, int(w) - 1);
            p.v[(oy + 1) * 3 + (ox + 1)] = src[uint(sy) * w + uint(sx)];
        }
    }
    return p;
}

// 8x8 texels around a displaced 3x3 patch, resampled at its subpixel offset: the 7x7 bilinear samples
// cover every candidate of a [-2, 2]^2 integer search, which then needs 64 reads instead of 864.
struct LumaWindow7x7 {
    float v[49];
};

LumaWindow7x7 loadLumaWindow7x7(StructuredBuffer<float> img, uint w, uint h, float cx, float cy) {
    int bx = int(floor(cx));
    int by = int(floor(cy));
    float fx = cx - float(bx);
    float fy = cy - float(by);
    LumaWindow7x7 win;
    float prevRow[7] = {};
    [ForceUnroll]
    for (int j = 0; j < 8; ++j) {
        uint row = uint(clamp(by - 3 + j, 0, int(h) - 1)) * w;
        float t[8];
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            t[i] = img[row + uint(clamp(bx - 3 + i, 0, int(w) - 1))];
        }
        [ForceUnroll]
        for (int i = 0; i < 7; ++i) {
            float r = (1.0 - fx) * t[i] + fx * t[i + 1];
            if (j > 0) {
                win.v[(j - 1) * 7 + i] = (1.0 - fy) * prevRow[i] + fy * r;
            }
            prevRow[i] = r;
        }
    }
    return win;
}

// SAD of the candidate at integer offset (ox, oy) from the window center, |ox|, |oy| <= 2.
float windowSad3x3(LumaPatch3x3 srcPatch, LumaWindow7x7 win, int ox, int oy, float sadScale) {
    float sad = 0.0;
    [ForceUnroll]
    for (int j = 0; j < 3; ++j) {
        [ForceUnroll]
        for (int i = 0; i < 3; ++i) {
            sad += abs(srcPatch.v[j * 3 + i] - win.v[(oy + 2 + j) * 7 + (ox + 2 + i)]);
        }
    }
    return sad * (1.0 / 9.0) * sadScale;
}

// Same arithmetic and summation order as the CPU patchSad3x3 (optical_flow.cpp).
// sadScale = exposure scale of the frame pair: the regularization weights and thresholds the SAD is
// compared with are tuned at CYNFI_EXPOSURE_REF_LUMA.
float patchSad3x3Luma(LumaPatch3x3 srcPatch, StructuredBuffer<float> dst,
                      uint w, uint h, int x, int y, float dx, float dy, float sadScale) {
    float sad = 0.0;
    [ForceUnroll]
    for (int oy = -1; oy <= 1; ++oy) {
        float ty = float(y + oy) + dy;
        [ForceUnroll]
        for (int ox = -1; ox <= 1; ++ox) {
            float tx = float(x + ox) + dx;
            float b = sampleLumaBilinear(dst, w, h, tx, ty);
            sad += abs(srcPatch.v[(oy + 1) * 3 + (ox + 1)] - b);
        }
    }
    return sad * (1.0 / 9.0) * sadScale;
}

float3 sampleRgbBilinear(StructuredBuffer<float4> img, uint w, uint h, float x, float y) {
    float cx = clamp(x, 0.0, float(w - 1u));
    float cy = clamp(y, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    float3 c00 = img[y0 * w + x0].xyz;
    float3 c10 = img[y0 * w + x1].xyz;
    float3 c01 = img[y1 * w + x0].xyz;
    float3 c11 = img[y1 * w + x1].xyz;
    return (1.0 - wy) * ((1.0 - wx) * c00 + wx * c10) + wy * ((1.0 - wx) * c01 + wx * c11);
}

float fullPatchSadCross5Rgb(StructuredBuffer<float4> src, StructuredBuffer<float4> dst,
                            uint w, uint h, int x, int y, float dx, float dy, float sadScale) {
    static const int kOx[5] = { 0, -1, 1, 0, 0 };
    static const int kOy[5] = { 0, 0, 0, -1, 1 };
    float sad = 0.0;
    [ForceUnroll]
    for (uint i = 0u; i < 5u; ++i) {
        int sx = clamp(x + kOx[i], 0, int(w) - 1);
        int sy = clamp(y + kOy[i], 0, int(h) - 1);
        float3 a = src[uint(sy) * w + uint(sx)].xyz;
        float3 b = sampleRgbBilinear(dst, w, h, float(x + kOx[i]) + dx, float(y + kOy[i]) + dy);
        float3 d = abs(a - b);
        sad += (d.x + d.y + d.z) * (1.0 / 3.0);
    }
    return sad * 0.2 * sadScale;
}

float fullCenterRgbDiffGpu(StructuredBuffer<float4> src, StructuredBuffer<float4> dst,
                           uint w, uint h, int x, int y, float dx, float dy, float sadScale) {
    float3 a = src[uint(y) * w + uint(x)].xyz;
    float3 b = sampleRgbBilinear(dst, w, h, float(x) + dx, float(y) + dy);
    float3 d = abs(a - b);
    return (d.x + d.y + d.z) * (1.0 / 3.0) * sadScale;
}

float sampleDepthNearest(StructuredBuffer<float> depth, uint w, uint h, float x, float y) {
    int ix = clamp(cynfiRoundHalfUp(x), 0, int(w) - 1);
    int iy = clamp(cynfiRoundHalfUp(y), 0, int(h) - 1);
    return depth[uint(iy) * w + uint(ix)];
}

float smoothstepSafe(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// ===========================================================================
// Pass 1: Coarse-to-Fine Pyramid Block Matching + Subpixel Parabolic Refine
// ===========================================================================
struct RefineLevelPC {
    uint  w;
    uint  h;
    uint  prevW;
    uint  prevH;
    uint  fullW;
    uint  fullH;
    uint  hasPrev;
    uint  hasGeomMv;
    int   searchRadius;
    float levelScale;
    float smoothnessWeight;
    float maxFlowLevel;
};

[[vk::push_constant]]
ConstantBuffer<RefineLevelPC> pcLvl;

[[vk::binding(0, 0)]] StructuredBuffer<float>    gSrcLuma;
[[vk::binding(1, 0)]] StructuredBuffer<float>    gDstLuma;
[[vk::binding(2, 0)]] StructuredBuffer<float2>   gPrevFlow;
[[vk::binding(3, 0)]] StructuredBuffer<float2>   gGeomMvFull;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> gOutFlow;
[[vk::binding(5, 0)]] StructuredBuffer<CynfiSceneCutGpuResult> gSceneCutLvl; // exposureScale

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainRefineFlowLevel(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcLvl.w || y >= pcLvl.h) return;

    float2 initFlow = float2(0.0, 0.0);
    if (pcLvl.hasPrev != 0u) {
        float px = (float(x) + 0.5) * 0.5 - 0.5;
        float py = (float(y) + 0.5) * 0.5 - 0.5;
        initFlow = sampleFlowBilinear(gPrevFlow, pcLvl.prevW, pcLvl.prevH, px, py) * 2.0;
    }

    float2 cands[3];
    uint candCount = 2u;
    cands[0] = initFlow;
    cands[1] = float2(0.0, 0.0);
    if (pcLvl.hasGeomMv != 0u) {
        uint fx = min(uint((float(x) + 0.5) * pcLvl.levelScale), pcLvl.fullW - 1u);
        uint fy = min(uint((float(y) + 0.5) * pcLvl.levelScale), pcLvl.fullH - 1u);
        cands[2] = cynfiSanitizeMv(gGeomMvFull[fy * pcLvl.fullW + fx]) / pcLvl.levelScale;
        candCount = 3u;
    }

    const float sadScale = gSceneCutLvl[0].exposureScale;
    const LumaPatch3x3 srcPatch = loadLumaPatch3x3(gSrcLuma, pcLvl.w, pcLvl.h, int(x), int(y));

    float2 bestCenter = cands[0];
    float bestCenterCost = 1e30;
    for (uint c = 0u; c < candCount; ++c) {
        float2 d = clamp(cands[c], -pcLvl.maxFlowLevel, pcLvl.maxFlowLevel);
        float cost = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), d.x, d.y, sadScale)
                   + pcLvl.smoothnessWeight * length(d);
        if (cost < bestCenterCost) {
            bestCenterCost = cost;
            bestCenter = d;
        }
    }

    // Integer search around the best center. Candidates longer than maxFlowLevel are skipped.
    float2 best = bestCenter;
    float bestCost = bestCenterCost;
    if (pcLvl.searchRadius == 2) {
        const LumaWindow7x7 win = loadLumaWindow7x7(gDstLuma, pcLvl.w, pcLvl.h,
                                                    float(x) + bestCenter.x, float(y) + bestCenter.y);
        [ForceUnroll]
        for (int oy = -2; oy <= 2; ++oy) {
            [ForceUnroll]
            for (int ox = -2; ox <= 2; ++ox) {
                if (ox == 0 && oy == 0) continue;
                float2 d = bestCenter + float2(float(ox), float(oy));
                float cost = windowSad3x3(srcPatch, win, ox, oy, sadScale) + pcLvl.smoothnessWeight * length(d);
                if (cost < bestCost && all(abs(d) <= pcLvl.maxFlowLevel)) {
                    bestCost = cost;
                    best = d;
                }
            }
        }
    } else {
        for (int oy = -pcLvl.searchRadius; oy <= pcLvl.searchRadius; ++oy) {
            for (int ox = -pcLvl.searchRadius; ox <= pcLvl.searchRadius; ++ox) {
                if (ox == 0 && oy == 0) continue;
                float2 d = bestCenter + float2(float(ox), float(oy));
                if (any(abs(d) > pcLvl.maxFlowLevel)) continue;
                float cost = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), d.x, d.y, sadScale)
                           + pcLvl.smoothnessWeight * length(d);
                if (cost < bestCost) {
                    bestCost = cost;
                    best = d;
                }
            }
        }
    }

    // Separable parabolic subpixel refinement around the integer-search winner (same as the CPU).
    float2 c = best;
    float cMid = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), c.x, c.y, sadScale);
    float cLm  = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), c.x - 0.5, c.y, sadScale);
    float cLp  = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), c.x + 0.5, c.y, sadScale);
    float cUm  = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), c.x, c.y - 0.5, sadScale);
    float cUp  = patchSad3x3Luma(srcPatch, gDstLuma, pcLvl.w, pcLvl.h, int(x), int(y), c.x, c.y + 0.5, sadScale);
    float denX = cLm - 2.0 * cMid + cLp;
    if (denX > 1e-5) {
        float offX = clamp(0.25 * (cLm - cLp) / denX, -0.5, 0.5);
        best.x = clamp(c.x + offX, -pcLvl.maxFlowLevel, pcLvl.maxFlowLevel);
    }
    float denY = cUm - 2.0 * cMid + cUp;
    if (denY > 1e-5) {
        float offY = clamp(0.25 * (cUm - cUp) / denY, -0.5, 0.5);
        best.y = clamp(c.y + offY, -pcLvl.maxFlowLevel, pcLvl.maxFlowLevel);
    }

    gOutFlow[y * pcLvl.w + x] = best;
}

// ===========================================================================
// Pass 2: Full-Res Depth-Gated Hybrid Flow Fusion (one direction per dispatch)
// ===========================================================================
struct HybridFusePC {
    uint  width;
    uint  height;
    uint  w4;
    uint  h4;
    uint  hasGeomMv;
    uint  hasDepth;
    uint  enablePhotoRefine;
    float photoMargin;
    float maxFlowPx;
    uint  pad0;
};

[[vk::push_constant]]
ConstantBuffer<HybridFusePC> pcFuse;

[[vk::binding(0, 0)]] StructuredBuffer<float4>   gColSrc;
[[vk::binding(1, 0)]] StructuredBuffer<float4>   gColDst;
[[vk::binding(2, 0)]] StructuredBuffer<float>    gDepthSrc;
[[vk::binding(3, 0)]] StructuredBuffer<float>    gDepthDst;
[[vk::binding(4, 0)]] StructuredBuffer<float2>   gGeomMv;
[[vk::binding(5, 0)]] StructuredBuffer<float2>   gPyrFlow4;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> gHybridOut;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>  gPhotoWeightOut;
[[vk::binding(8, 0)]] StructuredBuffer<CynfiSceneCutGpuResult> gSceneCutFuse; // exposureScale

float evalPhotoCand(uint x, uint y, float2 cand, float2 gmvCand, bool checkDepth, float zSrc) {
    float tx = float(x) + cand.x;
    float ty = float(y) + cand.y;
    if (tx < 0.0 || tx > float(pcFuse.width - 1u) || ty < 0.0 || ty > float(pcFuse.height - 1u)) {
        return 1e9;
    }
    if (checkDepth) {
        float zDst = sampleDepthNearest(gDepthDst, pcFuse.width, pcFuse.height, tx, ty);
        if (abs(zSrc - zDst) > 0.045) {
            return 1e9;
        }
    }
    float reg = 0.003 * length(cand - gmvCand);
    return fullPatchSadCross5Rgb(gColSrc, gColDst, pcFuse.width, pcFuse.height, int(x), int(y), cand.x, cand.y,
                                 gSceneCutFuse[0].exposureScale) + reg;
}

float2 refinePhotometricGpu(uint x, uint y, float2 pyrCand, float2 gmvCand, bool checkDepth, float zSrc, out float outBestSad) {
    float2 best = pyrCand;
    float bestS = evalPhotoCand(x, y, best, gmvCand, checkDepth, zSrc);
    float sGmv = evalPhotoCand(x, y, gmvCand, gmvCand, checkDepth, zSrc);
    if (sGmv < bestS) {
        bestS = sGmv;
        best = gmvCand;
    }

    static const float kSteps[4] = { 6.0, 3.0, 1.5, 0.5 };
    static const float kOx[4]    = { -1.0, 1.0, 0.0, 0.0 };
    static const float kOy[4]    = { 0.0, 0.0, -1.0, 1.0 };

    for (uint si = 0u; si < 4u; ++si) {
        float step = kSteps[si];
        float2 center = best;
        for (uint d = 0u; d < 4u; ++d) {
            float2 cand = clamp(center + float2(kOx[d], kOy[d]) * step, -pcFuse.maxFlowPx, pcFuse.maxFlowPx);
            float s = evalPhotoCand(x, y, cand, gmvCand, checkDepth, zSrc);
            if (s < bestS) {
                bestS = s;
                best = cand;
            }
        }
    }
    outBestSad = bestS;
    return best;
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainHybridFlowFuse(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcFuse.width || y >= pcFuse.height) return;

    uint idx = y * pcFuse.width + x;
    bool runPhoto = (pcFuse.enablePhotoRefine != 0u) || (pcFuse.hasGeomMv == 0u);

    if (pcFuse.hasGeomMv != 0u && pcFuse.enablePhotoRefine != 0u) {
        float2 gmv = cynfiSanitizeMv(gGeomMv[idx]);
        float sadScale = gSceneCutFuse[0].exposureScale;
        float alpha = 0.0;
        float2 photoFlow = gmv;
        float cDiff = fullCenterRgbDiffGpu(gColSrc, gColDst, pcFuse.width, pcFuse.height,
                                           int(x), int(y), gmv.x, gmv.y, sadScale);
        if (cDiff > pcFuse.photoMargin * 0.7) {
            float zSrc = (pcFuse.hasDepth != 0u) ? gDepthSrc[idx] : 0.5;
            bool sameSurface = true;
            if (pcFuse.hasDepth != 0u) {
                float zDstGeom = sampleDepthNearest(gDepthDst, pcFuse.width, pcFuse.height,
                                                    float(x) + gmv.x, float(y) + gmv.y);
                if (abs(zSrc - zDstGeom) > 0.03) {
                    sameSurface = false;
                }
            }
            if (sameSurface) {
                float sadGeom = fullPatchSadCross5Rgb(gColSrc, gColDst, pcFuse.width, pcFuse.height,
                                                      int(x), int(y), gmv.x, gmv.y, sadScale);
                if (sadGeom > pcFuse.photoMargin) {
                    float2 pyrCand = float2(0.0, 0.0);
                    if (runPhoto) {
                        float x4 = (float(x) + 0.5) * 0.25 - 0.5;
                        float y4 = (float(y) + 0.5) * 0.25 - 0.5;
                        pyrCand = sampleFlowBilinear(gPyrFlow4, pcFuse.w4, pcFuse.h4, x4, y4) * 4.0;
                    }
                    float sadPhoto = sadGeom;
                    photoFlow = refinePhotometricGpu(x, y, pyrCand, gmv, pcFuse.hasDepth != 0u, zSrc, sadPhoto);
                    alpha = smoothstepSafe(pcFuse.photoMargin, pcFuse.photoMargin * 2.5, sadGeom - sadPhoto);
                }
            }
        }
        gHybridOut[idx] = lerp(gmv, photoFlow, alpha);
        gPhotoWeightOut[idx] = alpha;
    } else if (pcFuse.hasGeomMv != 0u) {
        gHybridOut[idx] = cynfiSanitizeMv(gGeomMv[idx]);
        gPhotoWeightOut[idx] = 0.0;
    } else {
        float2 pyrCand = float2(0.0, 0.0);
        if (runPhoto) {
            float x4 = (float(x) + 0.5) * 0.25 - 0.5;
            float y4 = (float(y) + 0.5) * 0.25 - 0.5;
            pyrCand = sampleFlowBilinear(gPyrFlow4, pcFuse.w4, pcFuse.h4, x4, y4) * 4.0;
        }
        float dummySad = 0.0;
        gHybridOut[idx] = refinePhotometricGpu(x, y, pyrCand, pyrCand, false, 0.5, dummySad);
        gPhotoWeightOut[idx] = 1.0;
    }
}

// ===========================================================================
// Pass 3: Bidirectional Consistency Gate & FB Error Map
// ===========================================================================
struct FbGatePC {
    uint width;
    uint height;
    uint enableGate;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<FbGatePC> pcFb;

[[vk::binding(0, 0)]] StructuredBuffer<float2>   gRawF01;
[[vk::binding(1, 0)]] StructuredBuffer<float2>   gRawF10;
[[vk::binding(2, 0)]] StructuredBuffer<float2>   gOrigMv01;
[[vk::binding(3, 0)]] StructuredBuffer<float2>   gOrigMv10;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>  gPhotoW0;
[[vk::binding(5, 0)]] RWStructuredBuffer<float>  gPhotoW1;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> gFinalF01;
[[vk::binding(7, 0)]] RWStructuredBuffer<float2> gFinalF10;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainFlowFbGate(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcFb.width || y >= pcFb.height) return;

    uint idx = y * pcFb.width + x;
    float2 f01 = gRawF01[idx];
    float2 f10 = gRawF10[idx];

    if (pcFb.enableGate != 0u) {
        float pw0 = gPhotoW0[idx];
        if (pw0 > 0.0) {
            float2 b10 = sampleFlowBilinear(gRawF10, pcFb.width, pcFb.height, float(x) + f01.x, float(y) + f01.y);
            float err = length(f01 + b10);
            float keep = 1.0 - smoothstepSafe(1.5, 3.5, err);
            float newA = pw0 * keep;
            float2 gmv = cynfiSanitizeMv(gOrigMv01[idx]);
            f01 = lerp(gmv, f01, keep); // == gmv + newA * (photo - gmv), without dividing by pw0
            gPhotoW0[idx] = newA;
        }

        float pw1 = gPhotoW1[idx];
        if (pw1 > 0.0) {
            float2 b01 = sampleFlowBilinear(gRawF01, pcFb.width, pcFb.height, float(x) + f10.x, float(y) + f10.y);
            float err = length(f10 + b01);
            float keep = 1.0 - smoothstepSafe(1.5, 3.5, err);
            float newA = pw1 * keep;
            float2 gmv = cynfiSanitizeMv(gOrigMv10[idx]);
            f10 = lerp(gmv, f10, keep); // == gmv + newA * (photo - gmv), without dividing by pw1
            gPhotoW1[idx] = newA;
        }
    }

    gFinalF01[idx] = f01;
    gFinalF10[idx] = f10;
}

struct FbErrPC {
    uint  width;
    uint  height;
    float safeFlowPx; // extrapSafeFlowPx
    uint  pad0;
};

[[vk::push_constant]]
ConstantBuffer<FbErrPC> pcErr;

[[vk::binding(0, 0)]] StructuredBuffer<float2>  gF01In;
[[vk::binding(1, 0)]] StructuredBuffer<float2>  gF10In;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gFbErr0Out;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gFbErr1Out;
// CynfiSceneCutGpuResult viewed as words: [6] = maxFlowMagPx (float bits, >= 0 so uint order == float
// order), [9] = unsafeFlowPixels.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>  gSceneCutWords;

groupshared uint sFlowMaxBits;
groupshared uint sUnsafeCount;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainFlowFbErr(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (gi == 0u) {
        sFlowMaxBits = 0u;
        sUnsafeCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint x = tid.x;
    uint y = tid.y;
    bool inside = (x < pcErr.width && y < pcErr.height);
    float mag = 0.0;

    if (inside) {
        uint idx = y * pcErr.width + x;
        float2 f01 = gF01In[idx];
        float2 b10 = sampleFlowBilinear(gF10In, pcErr.width, pcErr.height, float(x) + f01.x, float(y) + f01.y);
        gFbErr0Out[idx] = length(f01 + b10);

        float2 f10 = gF10In[idx];
        float2 b01 = sampleFlowBilinear(gF01In, pcErr.width, pcErr.height, float(x) + f10.x, float(y) + f10.y);
        gFbErr1Out[idx] = length(f10 + b01);
        mag = max(length(f01), length(f10));
    }

    // Extrapolation guardrail: count the pixels that move too fast, and fold the largest motion into the
    // scene-cut result (written by mainSceneCutStats earlier in the frame). Reduced per workgroup, then
    // one atomic each: no subgroup operation, so any Vulkan 1.3 device runs it.
    if (mag > 0.0) InterlockedMax(sFlowMaxBits, asuint(mag));
    if (mag > pcErr.safeFlowPx) InterlockedAdd(sUnsafeCount, 1u);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u) {
        InterlockedMax(gSceneCutWords[6], sFlowMaxBits);
        if (sUnsafeCount > 0u) InterlockedAdd(gSceneCutWords[9], sUnsafeCount);
    }
}
