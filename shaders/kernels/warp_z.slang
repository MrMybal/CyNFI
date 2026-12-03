// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Deterministic closest-first forward splat + crisp bilinear backward gather, same algorithm and
// keys as forwardSplatAndGather in src/core/warp.cpp:
//   A. mainWarpSplatKey   : per target, InterlockedMin of the source ordering key
//                           (exact float depth bits, or the quantized FB error without depth)
//   B. mainWarpSplatIndex : per target, InterlockedMin of the source index among the sources that
//                           hold A's key (unique winner: no tie is ever left unresolved)
//   C. mainWarpResolveWin : per target, gather the winner's displacement / depth / FB error
//   D. mainWarpGather     : bilinear color gather + WarpAuxPixel packing for both streams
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
// Passes A, B, C (one stream per dispatch)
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
[[vk::binding(5, 0)]] StructuredBuffer<float>    gPhotoW;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>   gZKey;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint>   gWinIdx;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> gWinDispDepthFb; // xy=disp, z=depth, w=fbErr
[[vk::binding(9, 0)]] RWStructuredBuffer<float>  gWinPhotoW;

float2 computePixelDisp(uint x, uint y) {
    uint idx = y * pcSplat.width + x;
    if (pcSplat.isExtrap == 0u) {
        if (pcSplat.isStream1 == 0u) {
            return gFlow01[idx] * pcSplat.fraction;
        }
        return gFlow10[idx] * (1.0 - pcSplat.fraction);
    } else {
        if (pcSplat.isStream1 == 0u) {
            return gFlow01[idx] * (1.0 + pcSplat.fraction);
        }
        float2 f10 = gFlow10[idx];
        float2 v1 = -f10;
        if (pcSplat.hasPrevMv != 0u) {
            // mvPrev1To0 lives on frame 0's grid: read it where this I1 pixel came from in I0.
            float2 prevMv = sampleMvBilinear(gPrevMv10, pcSplat.width, pcSplat.height,
                                             float(x) + f10.x, float(y) + f10.y);
            float2 accel = clamp(v1 + prevMv, -8.0, 8.0);
            float aTerm = 0.5 * pcSplat.fraction * (pcSplat.fraction + 1.0);
            return v1 * pcSplat.fraction + accel * aTerm;
        }
        return v1 * pcSplat.fraction;
    }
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

// Per target pixel (no scatter): fetch the winner chosen by passes A + B.
[shader("compute")]
[numthreads(16, 16, 1)]
public void mainWarpResolveWin(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcSplat.width || y >= pcSplat.height) return;

    uint qIdx = y * pcSplat.width + x;
    uint wi = gWinIdx[qIdx];
    if (wi == kEmptyKey) return; // gather treats the pixel as a hole

    uint wy = wi / pcSplat.width;
    uint wx = wi - wy * pcSplat.width;
    float2 d = computePixelDisp(wx, wy);
    float z = (pcSplat.hasDepth != 0u) ? sanitizeDepth(gDepth[wi]) : 0.5;
    gWinDispDepthFb[qIdx] = float4(d.x, d.y, z, gFbErr[wi]);
    gWinPhotoW[qIdx] = gPhotoW[wi];
}

// ===========================================================================
// Pass D: Clean Bilinear Gather + Pack WarpAuxPixel (both streams at once!)
// ===========================================================================
struct GatherPC {
    uint width;
    uint height;
};

[[vk::push_constant]]
ConstantBuffer<GatherPC> pcGather;

[[vk::binding(0, 0)]] StructuredBuffer<float4>               gSrcCol0;
[[vk::binding(1, 0)]] StructuredBuffer<float4>               gSrcCol1;
[[vk::binding(2, 0)]] StructuredBuffer<uint>                 gWinIdx0In;
[[vk::binding(3, 0)]] StructuredBuffer<uint>                 gWinIdx1In;
[[vk::binding(4, 0)]] StructuredBuffer<float4>               gWin0;
[[vk::binding(5, 0)]] StructuredBuffer<float4>               gWin1;
[[vk::binding(6, 0)]] StructuredBuffer<float>                gWinPw0;
[[vk::binding(7, 0)]] StructuredBuffer<float>                gWinPw1;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4>             gOutWarp0;
[[vk::binding(9, 0)]] RWStructuredBuffer<float4>             gOutWarp1;
[[vk::binding(10, 0)]] RWStructuredBuffer<CynfiWarpAuxPixel> gOutAux;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainWarpGather(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pcGather.width || y >= pcGather.height) return;

    uint qIdx = y * pcGather.width + x;
    CynfiWarpAuxPixel aux;

    float mag0 = 0.0;
    float pw0 = 0.0;
    if (gWinIdx0In[qIdx] != kEmptyKey) {
        float4 w0 = gWin0[qIdx];
        gOutWarp0[qIdx] = sampleColorBilinear(gSrcCol0, pcGather.width, pcGather.height,
                                              float(x) - w0.x, float(y) - w0.y);
        aux.depth0 = w0.z;
        aux.valid0 = 1.0;
        aux.fbErr0 = w0.w;
        mag0 = length(w0.xy);
        pw0 = gWinPw0[qIdx];
    } else {
        gOutWarp0[qIdx] = float4(0.0, 0.0, 0.0, 1.0);
        aux.depth0 = 1.0;
        aux.valid0 = 0.0;
        aux.fbErr0 = 4.0;
    }

    float mag1 = 0.0;
    float pw1 = 0.0;
    if (gWinIdx1In[qIdx] != kEmptyKey) {
        float4 w1 = gWin1[qIdx];
        gOutWarp1[qIdx] = sampleColorBilinear(gSrcCol1, pcGather.width, pcGather.height,
                                              float(x) - w1.x, float(y) - w1.y);
        aux.depth1 = w1.z;
        aux.valid1 = 1.0;
        aux.fbErr1 = w1.w;
        mag1 = length(w1.xy);
        pw1 = gWinPw1[qIdx];
    } else {
        gOutWarp1[qIdx] = float4(0.0, 0.0, 0.0, 1.0);
        aux.depth1 = 1.0;
        aux.valid1 = 0.0;
        aux.fbErr1 = 4.0;
    }

    aux.flowMag = max(mag0, mag1);
    aux.photoW  = max(pw0, pw1);
    gOutAux[qIdx] = aux;
}
