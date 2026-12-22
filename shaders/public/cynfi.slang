// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Public reusable Slang module for CyNFI (Cy Neural Frame Interpolation):
//   import cynfi;
//
// Exposes exact CPU-parity feature extraction (32-dim multi-scale 1x/2x/4x),
// energy-conserving Sigmoid visibility + 3x3 Softmax kernel reconstruction (sum(w) == 1),
// depth-aware background-only inpainting, and HUD UI compositing.

module cynfi;

public static const uint CYNFI_FEATURE_DIM = 32u;
public static const uint CYNFI_OUTPUT_DIM  = 10u;

public struct CynfiWarpAuxPixel {
    public float depth0;
    public float depth1;
    public float valid0;
    public float valid1;
    public float fbErr0;
    public float fbErr1;
    public float flowMag;
    public float photoW;
};

public struct CynfiSceneCutGpuResult {
    public float meanLuma0;
    public float meanLuma1;
    public float meanLumaDiff;
    public float rawLumaSad;
    public float warpedLumaSad;
    public float mvDivergence;
    public float maxFlowMagPx;
    public uint  isSceneCut;
    public float exposureScale; // colour * exposureScale = exposure-normalised colour (cynfiExposureScale)
    public uint  unsafeFlowPixels; // pixels moving faster than the extrapolation guardrail's limit
};

public struct CynfiPixelBaseInfo {
    public float3 color;
    public float  depth;
    public float  visM;
    public bool   valid;
};

public struct CynfiScaleGather {
    public float3 color;
    public float  validFrac;
    public float  minDepth;
    public float  maxDepth;
    public float  lumaVar;
    public CynfiPixelBaseInfo samples[9];
};

public struct CynfiBlendContext {
    public float3 c0Safe;
    public float3 c1Safe;
    public float3 tapColors[9];
    public float  tapMaskBias[9];
    public float  analyticalVis;
    public float  importanceWeight;
    public bool   isHole;
};

// Shared numeric conventions, mirrored in include/cynfi/core/types.hpp.
public static const float CYNFI_MAX_MOTION_VECTOR_PX = 8192.0;
public static const float CYNFI_MAX_FEATURE_COLOR    = 65000.0; // < 65504 (largest finite fp16)
public static const float CYNFI_EXPOSURE_REF_LUMA    = 0.40;    // luma level every threshold is tuned at
public static const float CYNFI_MAX_EXPOSURE_SCALE   = 1.0e4;   // scale is kept in [1 / this, this]

// Engine motion vector: NaN/Inf -> 0, then clamped to +-CYNFI_MAX_MOTION_VECTOR_PX.
public float2 cynfiSanitizeMv(float2 v) {
    float2 c = clamp(v, -CYNFI_MAX_MOTION_VECTOR_PX, CYNFI_MAX_MOTION_VECTOR_PX);
    return float2(isfinite(v.x) ? c.x : 0.0, isfinite(v.y) ? c.y : 0.0);
}

// Warped color fed to the network paths: NaN/Inf -> 0, clamped to +-CYNFI_MAX_FEATURE_COLOR.
public float3 cynfiSanitizeColor(float3 v) {
    float3 c = clamp(v, -CYNFI_MAX_FEATURE_COLOR, CYNFI_MAX_FEATURE_COLOR);
    return float3(isfinite(v.x) ? c.x : 0.0, isfinite(v.y) ? c.y : 0.0, isfinite(v.z) ? c.z : 0.0);
}

// Exposure of a frame pair, accumulated over the 1/16 luma of both frames: x = sum(w), y = sum(w * ln Y)
// with w = Y^(1/4). The weight keeps black areas (letterbox, space) from ruining the log-average, and
// is weak enough for small very bright highlights not to dominate as they do in a plain average.
public float2 cynfiExposureTerm(float luma) {
    float y = isfinite(luma) ? clamp(luma, 0.0, CYNFI_MAX_FEATURE_COLOR) : 0.0;
    float w = sqrt(sqrt(y));
    return float2(w, w * log(max(y, 1.0e-20)));
}

// Scale that brings the pair to CYNFI_EXPOSURE_REF_LUMA. Multiplying both frames by k divides the
// result by k: thresholds and network inputs become independent of the host's exposure.
public float cynfiExposureScale(float2 sumTerms) {
    if (!(sumTerms.x > 0.0)) return 1.0; // black pair
    float scale = CYNFI_EXPOSURE_REF_LUMA * exp(-sumTerms.y / sumTerms.x);
    return clamp(scale, 1.0 / CYNFI_MAX_EXPOSURE_SCALE, CYNFI_MAX_EXPOSURE_SCALE);
}

// Exposure-normalised network input colour (finite in FP16).
public float3 cynfiFeatureColor(float3 c, float exposureScale) {
    return clamp(c * exposureScale, -CYNFI_MAX_FEATURE_COLOR, CYNFI_MAX_FEATURE_COLOR);
}

// Round half up (floor(x + 0.5)), identical to cynfi::roundHalfUp on the CPU.
public int cynfiRoundHalfUp(float x) {
    return int(floor(x + 0.5));
}

public bool cynfiLogitsFinite(float logits[10]) {
    bool ok = true;
    [ForceUnroll]
    for (uint i = 0u; i < 10u; ++i) {
        ok = ok && isfinite(logits[i]);
    }
    return ok;
}

public float cynfiRgbToLuma(float3 c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

public float cynfiSigmoid(float x) {
    if (x >= 0.0) {
        float z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    float z = exp(x);
    return z / (1.0 + z);
}

public struct CynfiBaseVisibility {
    public float visM;  // blend weight of warp1 (analytical visibility)
    public float depth; // depth of the surface the pixel shows
    public bool  valid; // at least one warped stream covers the pixel
};

// Analytical visibility prior of one warped pixel. color = lerp(warp0, warp1, visM) in every case: a
// pixel covered by one stream only gets exactly 0 or 1.
public CynfiBaseVisibility cynfiBaseVisibility(CynfiWarpAuxPixel a, float tOrDt, uint isExtrap, float depthOcclusionEps) {
    bool v0 = (a.valid0 > 0.5);
    bool v1 = (a.valid1 > 0.5);
    CynfiBaseVisibility r;
    r.valid = (v0 || v1);
    if (isExtrap == 0u) {
        if (v0 && v1) {
            float zDiff = a.depth0 - a.depth1;
            if (zDiff < -depthOcclusionEps) {
                r.visM = 0.05;
                r.depth = a.depth0;
            } else if (zDiff > depthOcclusionEps) {
                r.visM = 0.95;
                r.depth = a.depth1;
            } else {
                float w0 = (1.0 - tOrDt) / (1.0 + a.fbErr0);
                float w1 = tOrDt / (1.0 + a.fbErr1);
                r.visM = w1 / max(w0 + w1, 1e-6);
                r.depth = min(a.depth0, a.depth1);
            }
        } else if (v0) {
            r.visM = 0.0;
            r.depth = a.depth0;
        } else if (v1) {
            r.visM = 1.0;
            r.depth = a.depth1;
        } else {
            r.visM = tOrDt;
            r.depth = 1.0;
        }
    } else {
        if (v1 && v0) {
            if (a.depth1 <= a.depth0 + depthOcclusionEps) {
                float secW = (abs(a.depth1 - a.depth0) <= depthOcclusionEps)
                    ? clamp(a.fbErr1 * 0.08, 0.0, 0.25)
                    : 0.0;
                r.visM = 1.0 - secW;
                r.depth = a.depth1;
            } else {
                r.visM = 0.15;
                r.depth = a.depth0;
            }
        } else if (v1) {
            r.visM = 1.0;
            r.depth = a.depth1;
        } else if (v0) {
            r.visM = 0.0;
            r.depth = a.depth0;
        } else {
            r.visM = 0.5;
            r.depth = 1.0;
        }
    }
    return r;
}

// The blend reads up to 20 neighbours per pixel. mainWarpGather therefore stores the visibility in
// the free w channels of the warped colours: warp0.w = visM, warp1.w = depth, or -1 when no stream
// covers the pixel. A neighbour then costs two float4 reads and no recomputation.
public float cynfiPackBaseDepth(CynfiBaseVisibility v) {
    return v.valid ? v.depth : -1.0;
}

// kPackedBase: warp0.w / warp1.w were written by mainWarpGather for the same mode, time and depth
// epsilon. false (default): recompute from the aux buffer, whatever w holds (training, host shaders).
public CynfiPixelBaseInfo cynfiEvalPixelBase<let kPackedBase : bool = false>(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint idx,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps)
{
    float4 w0 = gWarp0[idx];
    float4 w1 = gWarp1[idx];
    CynfiPixelBaseInfo info;
    if (kPackedBase) {
        info.valid = (w1.w >= 0.0);
        info.visM  = w0.w;
        info.depth = info.valid ? w1.w : 1.0;
        // No test on valid: callers ignore the colour of a hole, and a branch here keeps the driver
        // from removing the neighbour reads whose result is not used (measured: 4x slower).
        info.color = lerp(w0.xyz, w1.xyz, info.visM);
    } else {
        CynfiBaseVisibility v = cynfiBaseVisibility(gAux[idx], tOrDt, isExtrap, depthOcclusionEps);
        info.valid = v.valid;
        info.visM  = v.visM;
        info.depth = v.depth;
        info.color = info.valid ? lerp(w0.xyz, w1.xyz, info.visM) : float3(0.0, 0.0, 0.0);
    }
    return info;
}

public CynfiScaleGather cynfiGatherNeighborhood<let kPackedBase : bool = false>(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint width,
    uint height,
    uint x,
    uint y,
    int stride,
    bool preferBackground,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps)
{
    CynfiScaleGather res;
    res.color = float3(0.0, 0.0, 0.0);
    res.validFrac = 0.0;
    res.minDepth = 1.0;
    res.maxDepth = 1.0;
    res.lumaVar = 0.0;

    uint validCnt = 0u;
    float maxZ = 0.0;
    float minZ = 1.0;

    uint k = 0u;
    [ForceUnroll]
    for (int oy = -1; oy <= 1; ++oy) {
        int ny = clamp(int(y) + oy * stride, 0, int(height) - 1);
        [ForceUnroll]
        for (int ox = -1; ox <= 1; ++ox) {
            int nx = clamp(int(x) + ox * stride, 0, int(width) - 1);
            uint nIdx = uint(ny) * width + uint(nx);
            CynfiPixelBaseInfo p = cynfiEvalPixelBase<kPackedBase>(gWarp0, gWarp1, gAux, nIdx, tOrDt, isExtrap, depthOcclusionEps);
            res.samples[k] = p;
            if (p.valid) {
                validCnt += 1u;
                maxZ = max(maxZ, p.depth);
                minZ = min(minZ, p.depth);
            }
            k += 1u;
        }
    }

    res.validFrac = float(validCnt) * (1.0 / 9.0);
    if (validCnt == 0u) {
        return res;
    }
    res.minDepth = minZ;
    res.maxDepth = maxZ;

    float sumW = 0.0;
    float3 sumC = float3(0.0, 0.0, 0.0);
    float sumL = 0.0;
    float sumL2 = 0.0;
    float bgThresh = maxZ - depthOcclusionEps;

    [ForceUnroll]
    for (uint i = 0u; i < 9u; ++i) {
        if (!res.samples[i].valid) continue;
        float w = (preferBackground && res.samples[i].depth < bgThresh) ? 0.02 : 1.0;
        sumC += w * res.samples[i].color;
        float l = cynfiRgbToLuma(res.samples[i].color);
        sumL += w * l;
        sumL2 += w * l * l;
        sumW += w;
    }

    if (sumW > 1e-6) {
        float invW = 1.0 / sumW;
        res.color = sumC * invW;
        float meanL = sumL * invW;
        res.lumaVar = sqrt(max(0.0, sumL2 * invW - meanL * meanL));
    }
    return res;
}

public CynfiScaleGather cynfiGatherCross5Stride2<let kPackedBase : bool = false>(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint width,
    uint height,
    uint x,
    uint y,
    CynfiPixelBaseInfo centerSample,
    bool preferBackground,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps)
{
    CynfiScaleGather res;
    res.color = float3(0.0, 0.0, 0.0);
    res.validFrac = 0.0;
    res.minDepth = 1.0;
    res.maxDepth = 1.0;
    res.lumaVar = 0.0;

    static const int kOx[4] = { -2, 2, 0, 0 };
    static const int kOy[4] = { 0, 0, -2, 2 };

    CynfiPixelBaseInfo pts[5];
    pts[0] = centerSample;
    uint validCnt = centerSample.valid ? 1u : 0u;
    float maxZ = centerSample.valid ? centerSample.depth : 0.0;
    float minZ = centerSample.valid ? centerSample.depth : 1.0;

    [ForceUnroll]
    for (uint i = 0u; i < 4u; ++i) {
        int nx = clamp(int(x) + kOx[i], 0, int(width) - 1);
        int ny = clamp(int(y) + kOy[i], 0, int(height) - 1);
        uint nIdx = uint(ny) * width + uint(nx);
        CynfiPixelBaseInfo p = cynfiEvalPixelBase<kPackedBase>(gWarp0, gWarp1, gAux, nIdx, tOrDt, isExtrap, depthOcclusionEps);
        pts[1u + i] = p;
        if (p.valid) {
            validCnt += 1u;
            maxZ = max(maxZ, p.depth);
            minZ = min(minZ, p.depth);
        }
    }

    res.validFrac = float(validCnt) * 0.2;
    if (validCnt == 0u) return res;
    res.minDepth = minZ;
    res.maxDepth = maxZ;

    float sumW = 0.0;
    float3 sumC = float3(0.0, 0.0, 0.0);
    float bgThresh = maxZ - depthOcclusionEps;
    [ForceUnroll]
    for (uint i = 0u; i < 5u; ++i) {
        if (!pts[i].valid) continue;
        float w = (preferBackground && pts[i].depth < bgThresh) ? 0.02 : 1.0;
        sumC += w * pts[i].color;
        sumW += w;
    }
    if (sumW > 1e-6) {
        res.color = sumC / sumW;
    }
    return res;
}

public float3 cynfiGatherWideBackgroundFill<let kPackedBase : bool = false>(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint width,
    uint height,
    uint x,
    uint y,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps)
{
    static const int kRadii[4] = { 4, 8, 16, 32 };
    static const int kDx[8]    = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int kDy[8]    = { -1, -1, -1, 0, 0, 1, 1, 1 };

    for (uint ri = 0u; ri < 4u; ++ri) {
        int r = kRadii[ri];
        CynfiPixelBaseInfo found[8];
        uint cnt = 0u;
        float maxZ = 0.0;
        for (uint d = 0u; d < 8u; ++d) {
            int nx = clamp(int(x) + kDx[d] * r, 0, int(width) - 1);
            int ny = clamp(int(y) + kDy[d] * r, 0, int(height) - 1);
            uint nIdx = uint(ny) * width + uint(nx);
            CynfiPixelBaseInfo p = cynfiEvalPixelBase<kPackedBase>(gWarp0, gWarp1, gAux, nIdx, tOrDt, isExtrap, depthOcclusionEps);
            if (p.valid) {
                found[cnt] = p;
                cnt += 1u;
                maxZ = max(maxZ, p.depth);
            }
        }
        if (cnt > 0u) {
            float sumW = 0.0;
            float3 sumC = float3(0.0, 0.0, 0.0);
            float bgThresh = maxZ - depthOcclusionEps;
            for (uint i = 0u; i < cnt; ++i) {
                float w = (found[i].depth >= bgThresh) ? 1.0 : 0.02;
                sumC += w * found[i].color;
                sumW += w;
            }
            return sumC / max(sumW, 1e-6);
        }
    }
    // Nothing within 32 px: mainWarpGather left the continued frame edge in the hole (never black).
    return gWarp1[y * width + x].xyz;
}

public void cynfiExtractFeaturesAndContext<let kPackedBase : bool = false>(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint width,
    uint height,
    uint x,
    uint y,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps,
    float disoccBoost,
    float shadowReflBoost,
    float exposureScale, // CynfiSceneCutGpuResult::exposureScale: only the network inputs are scaled
    out float features[32],
    out CynfiBlendContext ctx)
{
    uint idx = y * width + x;
    CynfiWarpAuxPixel aux = gAux[idx];
    float3 c0Raw = gWarp0[idx].xyz;
    float3 c1Raw = gWarp1[idx].xyz;
    bool v0 = (aux.valid0 > 0.5);
    bool v1 = (aux.valid1 > 0.5);
    bool isHole = (!v0 && !v1);

    CynfiScaleGather g2 = cynfiGatherNeighborhood<kPackedBase>(gWarp0, gWarp1, gAux, width, height, x, y, 1, isHole, tOrDt, isExtrap, depthOcclusionEps);
    CynfiPixelBaseInfo centerBase = g2.samples[4];
    CynfiScaleGather g4 = cynfiGatherCross5Stride2<kPackedBase>(gWarp0, gWarp1, gAux, width, height, x, y, centerBase, isHole, tOrDt, isExtrap, depthOcclusionEps);

    // Explicit branches: HLSL/Slang '?:' may evaluate both operands, which would run the 32-read wide
    // fill for every pixel instead of only where both gathers came back empty.
    float3 bgFill2;
    if (g2.validFrac > 0.0) {
        bgFill2 = g2.color;
    } else if (g4.validFrac > 0.0) {
        bgFill2 = g4.color;
    } else {
        bgFill2 = cynfiGatherWideBackgroundFill<kPackedBase>(gWarp0, gWarp1, gAux, width, height, x, y, tOrDt, isExtrap, depthOcclusionEps);
    }
    float3 bgFill4 = (g4.validFrac > 0.0) ? g4.color : bgFill2;

    if (v0 && v1) {
        ctx.c0Safe = c0Raw;
        ctx.c1Safe = c1Raw;
    } else if (v0 && !v1) {
        ctx.c0Safe = c0Raw;
        ctx.c1Safe = bgFill2;
    } else if (!v0 && v1) {
        ctx.c0Safe = bgFill2;
        ctx.c1Safe = c1Raw;
    } else {
        ctx.c0Safe = bgFill2;
        ctx.c1Safe = bgFill4;
    }

    ctx.analyticalVis = centerBase.visM;
    ctx.isHole = isHole;

    if (!isHole) {
        [ForceUnroll]
        for (uint k = 0u; k < 9u; ++k) {
            if (k == 4u) {
                ctx.tapColors[4] = lerp(ctx.c0Safe, ctx.c1Safe, ctx.analyticalVis);
                ctx.tapMaskBias[4] = 0.0;
            } else if (g2.samples[k].valid) {
                ctx.tapColors[k] = g2.samples[k].color;
                ctx.tapMaskBias[k] = 0.0;
            } else {
                ctx.tapColors[k] = bgFill4;
                ctx.tapMaskBias[k] = -8.0;
            }
        }
    } else {
        int tapStride = (g2.validFrac < 0.25) ? 4 : 2;
        float localMaxZ = max(g2.maxDepth, g4.maxDepth);
        float bgThresh = localMaxZ - depthOcclusionEps;

        uint k = 0u;
        [ForceUnroll]
        for (int oy = -1; oy <= 1; ++oy) {
            int ny = clamp(int(y) + oy * tapStride, 0, int(height) - 1);
            [ForceUnroll]
            for (int ox = -1; ox <= 1; ++ox) {
                int nx = clamp(int(x) + ox * tapStride, 0, int(width) - 1);
                if (k == 4u) {
                    ctx.tapColors[4] = lerp(ctx.c0Safe, ctx.c1Safe, ctx.analyticalVis);
                    ctx.tapMaskBias[4] = 0.0;
                } else {
                    uint nIdx = uint(ny) * width + uint(nx);
                    CynfiPixelBaseInfo nb = cynfiEvalPixelBase<kPackedBase>(gWarp0, gWarp1, gAux, nIdx, tOrDt, isExtrap, depthOcclusionEps);
                    if (nb.valid) {
                        bool isFgAtHole = (nb.depth < bgThresh);
                        ctx.tapColors[k] = isFgAtHole ? bgFill2 : nb.color;
                        ctx.tapMaskBias[k] = isFgAtHole ? -8.0 : 0.0;
                    } else {
                        ctx.tapColors[k] = bgFill4;
                        ctx.tapMaskBias[k] = -8.0;
                    }
                }
                k += 1u;
            }
        }
    }

    float bgDepthGap = clamp((g2.maxDepth - g2.minDepth) * 10.0, 0.0, 1.0);
    float3 cd = abs(ctx.c1Safe - ctx.c0Safe);
    float colorDiff = (cd.x + cd.y + cd.z) * (1.0 / 3.0) * exposureScale;
    float impW = 1.0;
    if (isHole || (v0 != v1) || bgDepthGap > 0.12) {
        impW += disoccBoost;
    }
    if (aux.photoW > 0.2 || colorDiff > 0.08) {
        impW += shadowReflBoost;
    }
    ctx.importanceWeight = impW;

    uint bx = min(x, width - 1u - x);
    uint by = min(y, height - 1u - y);
    float borderDist = clamp(float(min(bx, by)) * (1.0 / 32.0), 0.0, 1.0);

    float3 f0  = cynfiFeatureColor(ctx.c0Safe, exposureScale);
    float3 f1  = cynfiFeatureColor(ctx.c1Safe, exposureScale);
    float3 fb2 = cynfiFeatureColor(bgFill2, exposureScale);
    float3 fb4 = cynfiFeatureColor(bgFill4, exposureScale);

    features[0]  = f0.x;
    features[1]  = f0.y;
    features[2]  = f0.z;
    features[3]  = f1.x;
    features[4]  = f1.y;
    features[5]  = f1.z;
    features[6]  = f1.x - f0.x;
    features[7]  = f1.y - f0.y;
    features[8]  = f1.z - f0.z;
    features[9]  = aux.depth0;
    features[10] = aux.depth1;
    features[11] = clamp((aux.depth0 - aux.depth1) * 10.0, -1.0, 1.0);
    features[12] = aux.valid0;
    features[13] = aux.valid1;
    features[14] = isHole ? 1.0 : 0.0;
    features[15] = clamp(aux.fbErr0 * 0.25, 0.0, 1.0);
    features[16] = clamp(aux.fbErr1 * 0.25, 0.0, 1.0);
    features[17] = tOrDt;
    features[18] = (isExtrap != 0u) ? 1.0 : 0.0;
    features[19] = clamp(aux.flowMag * 0.05, 0.0, 1.0);
    features[20] = fb2.x;
    features[21] = fb2.y;
    features[22] = fb2.z;
    features[23] = g2.validFrac;
    features[24] = fb4.x;
    features[25] = fb4.y;
    features[26] = fb4.z;
    features[27] = g4.validFrac;
    features[28] = min(g2.lumaVar * exposureScale, CYNFI_MAX_FEATURE_COLOR);
    features[29] = bgDepthGap;
    features[30] = borderDist;
    features[31] = ctx.analyticalVis;
}

// Same without exposure normalisation (exposureScale = 1), from the aux buffer.
public void cynfiExtractFeaturesAndContext(
    StructuredBuffer<float4> gWarp0,
    StructuredBuffer<float4> gWarp1,
    StructuredBuffer<CynfiWarpAuxPixel> gAux,
    uint width,
    uint height,
    uint x,
    uint y,
    float tOrDt,
    uint isExtrap,
    float depthOcclusionEps,
    float disoccBoost,
    float shadowReflBoost,
    out float features[32],
    out CynfiBlendContext ctx)
{
    cynfiExtractFeaturesAndContext<false>(gWarp0, gWarp1, gAux, width, height, x, y, tOrDt, isExtrap,
                                          depthOcclusionEps, disoccBoost, shadowReflBoost, 1.0, features, ctx);
}

public float3 cynfiReconstructFromLogits(
    CynfiBlendContext ctx,
    float logits[10],
    out float outVis,
    out float outWeights[9])
{
    float m = cynfiSigmoid(logits[0]);
    outVis = m;
    float3 t4 = lerp(ctx.c0Safe, ctx.c1Safe, m);

    float shifted[9];
    float maxV = -1e30;
    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        shifted[j] = logits[1u + j] + ctx.tapMaskBias[j];
        maxV = max(maxV, shifted[j]);
    }

    float sumExp = 0.0;
    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        float e = exp(shifted[j] - maxV);
        outWeights[j] = e;
        sumExp += e;
    }
    float invSum = 1.0 / max(sumExp, 1e-12);
    float3 acc = float3(0.0, 0.0, 0.0);
    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        outWeights[j] *= invSum;
        float3 tap = (j == 4u) ? t4 : ctx.tapColors[j];
        acc += outWeights[j] * tap;
    }
    return acc;
}

public float4 cynfiCompositeUiPixel(float4 frameCol, float4 uiCol, uint premultiplied) {
    float a = clamp(uiCol.w, 0.0, 1.0);
    if (a <= 0.0) return frameCol;
    if (a >= 1.0) return float4(uiCol.xyz, 1.0);
    float invA = 1.0 - a;
    if (premultiplied != 0u) {
        return float4(uiCol.xyz + invA * frameCol.xyz, 1.0);
    }
    return float4(uiCol.xyz * a + invA * frameCol.xyz, 1.0);
}
