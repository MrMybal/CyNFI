// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Fused single-pass NeuralBlendAndInpaint with CyNNL 0.3's inline VK_NV_cooperative_vector evaluator
// (cynnlEvalInlineCoopVec: hidden widths 16/32/64/128, up to 64 outputs, row-major or optimal layout).

module neural_blend_coopvec;

import cynnl;
import cynnl_coopvec;             // CynnlCoopLayerMeta (not re-exported by cynnl_inline_eval_coopvec)
import cynnl_inline_eval_coopvec;
import cynfi;
import neural_blend_common;

// Bindings 0..6: see neural_blend_common. Network (CyNNL inline contract, InlinePath::CoopVec order):
[[vk::binding(7, 0)]]  StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(8, 0)]]  StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(9, 0)]]  StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(10, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(13, 0)]] ByteAddressBuffer                        gCoopBiases;

// Hidden width and output dimension fixed at pipeline creation (specialization constants 0 and 1;
// 0 = read them from the descriptor). cynnlEvalInlineCoopVec selects one of 16 template variants
// (hidden 16/32/64/128 x padded output 16/32/48/64) at run time: without specialization the NVIDIA
// driver compiles all 16 CoopVec MLPs and pipeline creation takes minutes.
[vk::constant_id(0)] const uint kCynfiSpecHiddenWidth = 0u;
[vk::constant_id(1)] const uint kCynfiSpecOutputDim = 0u;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainBlendInlineCoopVec(uint3 tid : SV_DispatchThreadID) {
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
    if (kCynfiSpecOutputDim != 0u) {
        desc.outputDim = kCynfiSpecOutputDim;
    }
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineCoopVec(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16,
                           gCoopLayers, gCoopWeights, gCoopBiases, inVec, outVec);

    gOutColor[idx] = cynfiBlendEpilogue(ctx, outVec);
}
