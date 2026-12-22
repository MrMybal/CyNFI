// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Fused single-pass NeuralBlendAndInpaint: Analytical fallback + CyNNL 0.3 inline FP16 evaluator.
// The network is evaluated with CyNNL's public inline inference contract (cynnlEvalInlineFp16,
// same arithmetic as VkNetwork::recordInfer on GpuFp16); the blend epilogue runs in registers.

module neural_blend_inline;

import cynnl;
import cynfi;
import neural_blend_common;

// Bindings 0..6: see neural_blend_common. Network (CyNNL inline contract, InlinePath::Fp16 order):
[[vk::binding(7, 0)]]  StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(8, 0)]]  StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(9, 0)]]  StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(10, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                        gMlpFp16;

// Hidden width fixed at pipeline creation (specialization constant 0, as VkNetwork does for its own
// kernels): the driver folds CyNNL's width dispatcher to one variant. 0 = read it from the descriptor.
[vk::constant_id(0)] const uint kCynfiSpecHiddenWidth = 0u;

// ===========================================================================
// Backend::Analytical (0 ms AI fallback)
// ===========================================================================
[shader("compute")]
[numthreads(16, 16, 1)]
public void mainBlendAnalytical(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    if (cynfiBlendSceneCutOrGuardrail(idx)) return;

    // Covered pixels need no neighbour: with one stream missing, the visibility is exactly 0 or 1.
    float4 w0 = gWarp0[idx];
    float4 w1 = gWarp1[idx];
    if (w1.w >= 0.0) {
        gOutColor[idx] = float4(lerp(w0.xyz, w1.xyz, w0.w), 1.0);
        return;
    }

    float feat[32];
    CynfiBlendContext ctx;
    cynfiExtractFeaturesAndContext<true>(gWarp0, gWarp1, gAux, pc.width, pc.height, x, y,
                                         pc.tOrDt, pc.isExtrap, pc.depthOcclusionEps, 0.0, 0.0,
                                         1.0 /* features unused */, feat, ctx);
    float3 c = lerp(ctx.c0Safe, ctx.c1Safe, ctx.analyticalVis);
    gOutColor[idx] = float4(c, 1.0);
}

// ===========================================================================
// Backend::GpuFp16 (CyNNL 0.3 inline FP16 evaluator)
// ===========================================================================
[shader("compute")]
[numthreads(16, 16, 1)]
public void mainBlendInlineFp16(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    if (cynfiBlendSceneCutOrGuardrail(idx)) return;

    float inVec[CYNNL_MAX_HIDDEN];
    CynfiBlendContext ctx;
    cynfiBlendExtract(x, y, inVec, ctx);

    CynnlInlineEvalDesc desc = gDesc[0];
    if (kCynfiSpecHiddenWidth != 0u) {
        desc.hiddenWidth = kCynfiSpecHiddenWidth;
    }
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16,
                        inVec, outVec);

    gOutColor[idx] = cynfiBlendEpilogue(ctx, outVec);
}
