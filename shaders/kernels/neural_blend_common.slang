// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Shared push constants, frame bindings 0..6, scene-cut guardrail and epilogue of the
// NeuralBlendAndInpaint kernels (Analytical / FP16 / DP4a / CoopVec). Mirrors BlendPC in session_vk.cpp.

module neural_blend_common;

import cynnl;
import cynfi;

public struct BlendPC {
    public uint  width;
    public uint  height;
    public uint  isExtrap;
    public uint  networkId;
    public float tOrDt;
    public float depthOcclusionEps;
    public uint  maxUnsafePixels; // extrapMaxUnsafePixels
    public uint  pad0;
};

[[vk::push_constant]]
public ConstantBuffer<BlendPC> pc;

[[vk::binding(0, 0)]] public StructuredBuffer<float4>                 gColor0;
[[vk::binding(1, 0)]] public StructuredBuffer<float4>                 gColor1;
[[vk::binding(2, 0)]] public StructuredBuffer<float4>                 gWarp0;
[[vk::binding(3, 0)]] public StructuredBuffer<float4>                 gWarp1;
[[vk::binding(4, 0)]] public StructuredBuffer<CynfiWarpAuxPixel>      gAux;
[[vk::binding(5, 0)]] public StructuredBuffer<CynfiSceneCutGpuResult> gSceneCut;
[[vk::binding(6, 0)]] public RWStructuredBuffer<float4>               gOutColor;

// Scene cut or unsafe extrapolation: copy the nearest real frame and skip the blend.
public bool cynfiBlendSceneCutOrGuardrail(uint idx) {
    CynfiSceneCutGpuResult sc = gSceneCut[0];
    bool extrapGuard = (pc.isExtrap != 0u) && (sc.unsafeFlowPixels > pc.maxUnsafePixels);
    if (sc.isSceneCut != 0u || extrapGuard) {
        gOutColor[idx] = (pc.isExtrap == 0u && pc.tOrDt < 0.5) ? gColor0[idx] : gColor1[idx];
        return true;
    }
    return false;
}

// 32-dim features of pixel (x, y) into inVec[0, 32) (network input) + the 3x3 blend context.
public void cynfiBlendExtract(uint x, uint y, out float inVec[CYNNL_MAX_HIDDEN], out CynfiBlendContext ctx) {
    float feat[32];
    cynfiExtractFeaturesAndContext<true>(gWarp0, gWarp1, gAux, pc.width, pc.height, x, y,
                                         pc.tOrDt, pc.isExtrap, pc.depthOcclusionEps, 0.0, 0.0,
                                         gSceneCut[0].exposureScale, feat, ctx);
    [ForceUnroll]
    for (uint i = 0u; i < 32u; ++i) {
        inVec[i] = feat[i];
    }
    for (uint i = 32u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }
}

// 10 logits (visibility + 3x3 kernel) -> reconstructed color.
public float4 cynfiBlendEpilogue(CynfiBlendContext ctx, float outVec[CYNNL_MAX_HIDDEN]) {
    float logits[10];
    [ForceUnroll]
    for (uint o = 0u; o < 10u; ++o) {
        logits[o] = outVec[o];
    }
    if (!cynfiLogitsFinite(logits)) {
        // Diverged / overflowed network: never output NaN pixels, use the analytical blend.
        return float4(lerp(ctx.c0Safe, ctx.c1Safe, ctx.analyticalVis), 1.0);
    }
    float vis;
    float w[9];
    float3 c = cynfiReconstructFromLogits(ctx, logits, vis, w);
    return float4(c, 1.0);
}
