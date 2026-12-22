// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Deterministic closest-first forward splat + crisp bilinear backward gather, same algorithm and
// keys as forwardSplatAndGather in src/core/warp.cpp:
//   A. mainWarpSplatKey   : per target, InterlockedMin of the source ordering key
//                           (exact float depth bits, or the quantized FB error without depth)
//   B. mainWarpSplatIndex : per target, InterlockedMin of the source index among the sources that
//                           hold A's key (unique winner: no tie is ever left unresolved)
//   C. mainWarpGather     : per target and stream, displacement / depth / FB error of the winner,
//                           bilinear color gather, WarpAuxPixel packing and analytical visibility
// Only 32-bit atomics: works on every Vulkan 1.3 device (no shaderBufferInt64Atomics needed).

module warp_z;

import cynfi;

static const uint  kEmptyKey          = 0xFFFFFFFFu;
static const float kSplatRadiusPx     = 0.72;
static const float kNoDepthFbErrScale = 16.0;
static const float kNoDepthFbErrMax   = 4095.0;

float sanitizeDepth(float z) {
    if (!isfinite(z)) return 1.0;
    return (z > 0.0) ? min(z, 1.0) : 0.0;
}

uint depthOrderKey(bool hasDepth, float z, float fbErr) {
    if (hasDepth) {
        return asuint(z);
    }
    float e = isfinite(fbErr) ? clamp(fbErr, 0.0, kNoDepthFbErrMax) : kNoDepthFbErrMax;
    return uint(e * kNoDepthFbErrScale);
}

float4 sampleColorBilinear(StructuredBuffer<float4> img, uint w, uint h, float x, float y) {
    float cx = clamp(x, 0.0, float(w - 1u));
    float cy = clamp(y, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);

    float4 c00 = img[y0 * w + x0];
    float4 c10 = img[y0 * w + x1];
    float4 c01 = img[y1 * w + x0];
    float4 c11 = img[y1 * w + x1];

    float3 rgb = (1.0 - wy) * ((1.0 - wx) * c00.xyz + wx * c10.xyz) +
                 wy         * ((1.0 - wx) * c01.xyz + wx * c11.xyz);
    return float4(cynfiSanitizeColor(rgb), 1.0);
}

float2 sampleMvBilinear(StructuredBuffer<float2> v, uint w, uint h, float x, float y) {
    float cx = clamp(x, 0.0, float(w - 1u));
    float cy = clamp(y, 0.0, float(h - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    float2 f00 = cynfiSanitizeMv(v[y0 * w + x0]);
    float2 f10 = cynfiSanitizeMv(v[y0 * w + x1]);
    float2 f01 = cynfiSanitizeMv(v[y1 * w + x0]);
    float2 f11 = cynfiSanitizeMv(v[y1 * w + x1]);
    return (1.0 - wy) * ((1.0 - wx) * f00 + wx * f10) + wy * ((1.0 - wx) * f01 + wx * f11);
}

// ===========================================================================
// Clear: ordering keys and winner indices of both streams
// ===========================================================================
struct ClearPC {
    uint pixelCount;
};

[[vk::push_constant]]
ConstantBuffer<ClearPC> pcClr;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gZKey0;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gZKey1;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gWinIdx0;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gWinIdx1;

[shader("compute")]
[numthreads(256, 1, 1)]
public void mainWarpClear(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    // 1D dispatch folded into (x, y) by ComputeKernel::dispatchLinear (> 65535 groups at 8K).
    uint3 groups = WorkgroupCount();
    uint idx = (gid.y * groups.x + gid.x) * 256u + gtid.x;
    if (idx >= pcClr.pixelCount) return;
    gZKey0[idx] = kEmptyKey;
    gZKey1[idx] = kEmptyKey;
    gWinIdx0[idx] = kEmptyKey;
    gWinIdx1[idx] = kEmptyKey;
}

// ===========================================================================
// Passes A, B (one stream per dispatch)
// ===========================================================================
struct WarpSplatPC {
    uint  width;
    uint  height;
    uint  hasDepth;       // 1 only when depth0 AND depth1 are bound
    uint  isExtrap;
    uint  isStream1;      // 0 => warp0 (I0), 1 => warp1 (I1)
    uint  hasPrevMv;      // Extrap optional acceleration from mvPrev1To0
    float fraction;       // t (Interp) or dt (Extrap), already clamped by the host
    uint  pad0;
};

[[vk::push_constant]]
ConstantBuffer<WarpSplatPC> pcSplat;

[[vk::binding(0, 0)]] StructuredBuffer<float2>   gFlow01;
[[vk::binding(1, 0)]] StructuredBuffer<float2>   gFlow10;
[[vk::binding(2, 0)]] StructuredBuffer<float2>   gPrevMv10;
[[vk::binding(3, 0)]] StructuredBuffer<float>    gDepth;
[[vk::binding(4, 0)]] StructuredBuffer<float>    gFbErr;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint>   gZKey;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>   gWinIdx;

// Displacement of source pixel (x, y) of one stream to the target time. The splat passes and the
// gather must agree exactly: all of them call this function.
float2 warpDisplacement(StructuredBuffer<float2> flow01, StructuredBuffer<float2> flow10,
                        StructuredBuffer<float2> prevMv10, uint w, uint h, uint x, uint y,
                        bool stream1, bool isExtrap, bool hasPrevMv, float fraction) {
    uint idx = y * w + x;
    if (!stream1) {
        return flow01[idx] * (isExtrap ? (1.0 + fraction) : fraction);
    }
    float2 f10 = flow10[idx];
    if (!isExtrap) {
        return f10 * (1.0 - fraction);
    }
    float2 v1 = -f10;
    if (hasPrevMv) {
        // mvPrev1To0 lives on frame 0's grid: read it where this I1 pixel came from in I0.
        float2 prevMv = sampleMvBilinear(prevMv10, w, h, float(x) + f10.x, float(y) + f10.y);
        float2 accel = clamp(v1 + prevMv, -8.0, 8.0);
        float aTerm = 0.5 * fraction * (fraction + 1.0);
        return v1 * fraction + accel * aTerm;
    }
    return v1 * fraction;
}

float2 computePixelDisp(uint x, uint y) {
    return warpDisplacement(gFlow01, gFlow10, gPrevMv10, pcSplat.width, pcSplat.height, x, y,
                            pcSplat.isStream1 != 0u, pcSplat.isExtrap != 0u, pcSplat.hasPrevMv != 0u,
                            pcSplat.fraction);
}

uint sourceKey(uint idx) {
    bool hasDepth = (pcSplat.hasDepth != 0u);
    float z = hasDepth ? sanitizeDepth(gDepth[idx]) : 0.5;
    return depthOrderKey(hasDepth, z, gFbErr[idx]);
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainWarpSplatKey(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcSplat.width || y >= pcSplat.height) return;

    uint idx = y * pcSplat.width + x;
    float2 d = computePixelDisp(x, y);
    float tx = float(x) + d.x;
    float ty = float(y) + d.y;
    int bx = int(floor(tx));
    int by = int(floor(ty));
    uint key = sourceKey(idx);

    for (int oy = 0; oy <= 1; ++oy) {
        int qy = by + oy;
        if (qy < 0 || qy >= int(pcSplat.height)) continue;
        if (abs(ty - float(qy)) > kSplatRadiusPx) continue;
        for (int ox = 0; ox <= 1; ++ox) {
            int qx = bx + ox;
            if (qx < 0 || qx >= int(pcSplat.width)) continue;
            if (abs(tx - float(qx)) > kSplatRadiusPx) continue;
            InterlockedMin(gZKey[uint(qy) * pcSplat.width + uint(qx)], key);
        }
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainWarpSplatIndex(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcSplat.width || y >= pcSplat.height) return;

    uint idx = y * pcSplat.width + x;
    float2 d = computePixelDisp(x, y);
    float tx = float(x) + d.x;
    float ty = float(y) + d.y;
    int bx = int(floor(tx));
    int by = int(floor(ty));
    uint key = sourceKey(idx);

    for (int oy = 0; oy <= 1; ++oy) {
        int qy = by + oy;
        if (qy < 0 || qy >= int(pcSplat.height)) continue;
        if (abs(ty - float(qy)) > kSplatRadiusPx) continue;
        for (int ox = 0; ox <= 1; ++ox) {
            int qx = bx + ox;
            if (qx < 0 || qx >= int(pcSplat.width)) continue;
            if (abs(tx - float(qx)) > kSplatRadiusPx) continue;
            uint qIdx = uint(qy) * pcSplat.width + uint(qx);
            if (gZKey[qIdx] == key) {
                InterlockedMin(gWinIdx[qIdx], idx);
            }
        }
    }
}

// ===========================================================================
// Pass C: winner fetch + clean bilinear gather + WarpAuxPixel packing (both streams at once)
// ===========================================================================
struct GatherPC {
    uint  width;
    uint  height;
    uint  hasDepth;
    uint  isExtrap;
    uint  hasPrevMv;
    float fraction;          // same value as WarpSplatPC::fraction
    float depthOcclusionEps; // same value as the blend's
    uint  pad0;
};

[[vk::push_constant]]
ConstantBuffer<GatherPC> pcGather;

[[vk::binding(0, 0)]] StructuredBuffer<float4>               gSrcCol0;
[[vk::binding(1, 0)]] StructuredBuffer<float4>               gSrcCol1;
[[vk::binding(2, 0)]] StructuredBuffer<uint>                 gWinIdx0In;
[[vk::binding(3, 0)]] StructuredBuffer<uint>                 gWinIdx1In;
[[vk::binding(4, 0)]] StructuredBuffer<float2>               gFlow01In;
[[vk::binding(5, 0)]] StructuredBuffer<float2>               gFlow10In;
[[vk::binding(6, 0)]] StructuredBuffer<float2>               gPrevMv10In;
[[vk::binding(7, 0)]] StructuredBuffer<float>                gDepth0In;
[[vk::binding(8, 0)]] StructuredBuffer<float>                gDepth1In;
[[vk::binding(9, 0)]] StructuredBuffer<float>                gFbErr0In;
[[vk::binding(10, 0)]] StructuredBuffer<float>               gFbErr1In;
[[vk::binding(11, 0)]] StructuredBuffer<float>               gPhotoW0In;
[[vk::binding(12, 0)]] StructuredBuffer<float>               gPhotoW1In;
[[vk::binding(13, 0)]] RWStructuredBuffer<float4>            gOutWarp0; // w = analytical visibility
[[vk::binding(14, 0)]] RWStructuredBuffer<float4>            gOutWarp1; // w = depth, -1 = hole
[[vk::binding(15, 0)]] RWStructuredBuffer<CynfiWarpAuxPixel> gOutAux;

struct WarpedStream {
    float3 color;
    float  depth;
    float  valid;
    float  fbErr;
    float  flowMag;
    float  photoW;
};

WarpedStream gatherStream(StructuredBuffer<float4> srcCol, StructuredBuffer<float> depth,
                          StructuredBuffer<float> fbErr, StructuredBuffer<float> photoW,
                          uint winner, uint x, uint y, bool stream1) {
    WarpedStream s;
    if (winner == kEmptyKey) { // no source landed here
        s.color = float3(0.0, 0.0, 0.0);
        s.depth = 1.0;
        s.valid = 0.0;
        s.fbErr = 4.0;
        s.flowMag = 0.0;
        s.photoW = 0.0;
        return s;
    }
    uint wy = winner / pcGather.width;
    uint wx = winner - wy * pcGather.width;
    float2 d = warpDisplacement(gFlow01In, gFlow10In, gPrevMv10In, pcGather.width, pcGather.height, wx, wy,
                                stream1, pcGather.isExtrap != 0u, pcGather.hasPrevMv != 0u, pcGather.fraction);
    s.color = sampleColorBilinear(srcCol, pcGather.width, pcGather.height, float(x) - d.x, float(y) - d.y).xyz;
    s.depth = (pcGather.hasDepth != 0u) ? sanitizeDepth(depth[winner]) : 0.5;
    s.valid = 1.0;
    s.fbErr = fbErr[winner];
    s.flowMag = length(d);
    s.photoW = photoW[winner];
    return s;
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainWarpGather(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcGather.width || y >= pcGather.height) return;

    uint qIdx = y * pcGather.width + x;
    WarpedStream s0 = gatherStream(gSrcCol0, gDepth0In, gFbErr0In, gPhotoW0In, gWinIdx0In[qIdx], x, y, false);
    WarpedStream s1 = gatherStream(gSrcCol1, gDepth1In, gFbErr1In, gPhotoW1In, gWinIdx1In[qIdx], x, y, true);

    CynfiWarpAuxPixel aux;
    aux.depth0  = s0.depth;
    aux.depth1  = s1.depth;
    aux.valid0  = s0.valid;
    aux.valid1  = s1.valid;
    aux.fbErr0  = s0.fbErr;
    aux.fbErr1  = s1.fbErr;
    aux.flowMag = max(s0.flowMag, s1.flowMag);
    aux.photoW  = max(s0.photoW, s1.photoW);

    if (s0.valid < 0.5 && s1.valid < 0.5) {
        // Neither frame covers this pixel: leave in both colours what the frames show where the pixel's
        // own motion comes from, clamped to the frame (past a border: the border, continued). Last
        // resort of cynfiGatherWideBackgroundFill, whose reach is 32 px. Same as warp.cpp.
        bool isExtrap = (pcGather.isExtrap != 0u);
        bool hasPrev = (pcGather.hasPrevMv != 0u);
        uint w = pcGather.width, h = pcGather.height;
        float2 d1 = warpDisplacement(gFlow01In, gFlow10In, gPrevMv10In, w, h, x, y, true, isExtrap, hasPrev,
                                     pcGather.fraction);
        float3 c = sampleColorBilinear(gSrcCol1, w, h, float(x) - d1.x, float(y) - d1.y).xyz;
        if (!isExtrap) {
            float2 d0 = warpDisplacement(gFlow01In, gFlow10In, gPrevMv10In, w, h, x, y, false, isExtrap, hasPrev,
                                         pcGather.fraction);
            c = lerp(sampleColorBilinear(gSrcCol0, w, h, float(x) - d0.x, float(y) - d0.y).xyz, c, pcGather.fraction);
        }
        s0.color = c;
        s1.color = c;
    }

    CynfiBaseVisibility vis = cynfiBaseVisibility(aux, pcGather.fraction, pcGather.isExtrap,
                                                  pcGather.depthOcclusionEps);
    gOutWarp0[qIdx] = float4(s0.color, vis.visM);
    gOutWarp1[qIdx] = float4(s1.color, cynfiPackBaseDepth(vis));
    gOutAux[qIdx] = aux;
}
