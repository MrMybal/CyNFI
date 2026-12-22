// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Fused single-pass NeuralBlendAndInpaint with CyNNL's VK_NV_cooperative_vector MLP evaluator
// (cynnlMlpEvalCoopVecOut: hidden widths 16/32/64/128, row-major or optimal layout).
//
// The MLP is called with literal dimensions: 32 inputs, 10 outputs padded to 16. The generic inline
// evaluator (cynnlEvalInlineCoopVec) reads them from the descriptor, so every combination of padded
// input, hidden and output width ends up in the program: 7 MB of SPIR-V, minutes of slangc and
// driver compilation, and a kernel about 4 times slower (RTX 3090). It also runs CyNNL's encoder, which
// CyNFI does not need: the session only selects this kernel for networks with an identity encoding.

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

// Hidden width fixed at pipeline creation: 16, 32, 64 or 128.
[vk::constant_id(0)] const uint kCynfiSpecHiddenWidth = 32u;

static const uint kPaddedInputs  = 32u; // CYNFI_FEATURE_DIM, already a multiple of 16
static const int  kPaddedOutputs = 16;  // CYNFI_OUTPUT_DIM rounded up to a multiple of 16

CoopVec<half, kPaddedOutputs> evalMlp<let kHidden : int>(CynnlInlineEvalDesc desc, float inVec[CYNNL_MAX_HIDDEN]) {
    // CyNFI networks have networkCount == 1: every per-network offset is 0.
    return cynnlMlpEvalCoopVecOut<kHidden, kPaddedOutputs>(
        inVec, kPaddedInputs, desc.numLayers, 0u, 0u, 0u, (desc.coopVecOptimalLayout != 0u),
        gCoopLayers, gCoopWeights, gCoopBiases, cynnlInlineActivationParams(desc));
}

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
    CoopVec<half, kPaddedOutputs> logits;
    if (kCynfiSpecHiddenWidth == 16u) {
        logits = evalMlp<16>(desc, inVec);
    } else if (kCynfiSpecHiddenWidth == 32u) {
        logits = evalMlp<32>(desc, inVec);
    } else if (kCynfiSpecHiddenWidth == 64u) {
        logits = evalMlp<64>(desc, inVec);
    } else {
        logits = evalMlp<128>(desc, inVec);
    }
    float outVec[CYNNL_MAX_HIDDEN];
    [ForceUnroll]
    for (int o = 0; o < int(CYNFI_OUTPUT_DIM); ++o) {
        outVec[o] = float(logits[o]);
    }

    gOutColor[idx] = cynfiBlendEpilogue(ctx, outVec);
}
