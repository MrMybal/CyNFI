// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Fused single-pass NeuralBlendAndInpaint with CyNNL 0.3's inline INT8 DP4a evaluator
// (cynnlEvalInlineDp4a; compiled with the sm_6_4 capability, SPIR-V 1.6).

module neural_blend_dp4a;

import cynnl;
import cynfi;
import neural_blend_common;

// Bindings 0..6: see neural_blend_common. Network (CyNNL inline contract, InlinePath::Dp4a order):
[[vk::binding(7, 0)]]  StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(8, 0)]]  StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(9, 0)]]  StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(10, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                        gInt8Weights;
[[vk::binding(13, 0)]] StructuredBuffer<float>                  gInt8Scales;
[[vk::binding(14, 0)]] StructuredBuffer<float>                  gMlpFloatParams;

// Hidden width fixed at pipeline creation (specialization constant 0). 0 = read it from the descriptor.
[vk::constant_id(0)] const uint kCynfiSpecHiddenWidth = 0u;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainBlendInlineDp4a(uint3 tid : SV_DispatchThreadID) {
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
    cynnlEvalInlineDp4a(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers,
                        gInt8Weights, gInt8Scales, gMlpFloatParams, inVec, outVec);

    gOutColor[idx] = cynfiBlendEpilogue(ctx, outVec);
}
