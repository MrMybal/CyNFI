// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Fused Single-Pass NeuralBlendAndInpaint with VK_KHR_cooperative_matrix (16x16x16 WMMA/Tensor Core).
// Cross-vendor zero-copy (NVIDIA RTX 3090 + AMD RDNA3/4 + Intel + ARM):
// Reads CyNNL 0.3 mlpLayerDescsBuffer() and mlpFp16WeightsBuffer(useEma) (FP16 accumulator: the host
// selects this kernel only when coopMatSupportsFp16Accum and hiddenWidth <= 64).

module neural_blend_coopmat;

import cynnl;
import cynfi;

using namespace linalg;

typealias MatA    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatCH16 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

struct BlendCoopMatPC {
    uint  width;
    uint  height;
    uint  isExtrap;
    uint  numLayers;
    uint  hiddenWidth;
    float tOrDt;
    float depthOcclusionEps;
    uint  maxUnsafePixels; // extrapMaxUnsafePixels
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint  pad0;
};

[[vk::push_constant]]
ConstantBuffer<BlendCoopMatPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>                 gColor0;
[[vk::binding(1, 0)]] StructuredBuffer<float4>                 gColor1;
[[vk::binding(2, 0)]] StructuredBuffer<float4>                 gWarp0;
[[vk::binding(3, 0)]] StructuredBuffer<float4>                 gWarp1;
[[vk::binding(4, 0)]] StructuredBuffer<CynfiWarpAuxPixel>      gAux;
[[vk::binding(5, 0)]] StructuredBuffer<CynfiSceneCutGpuResult> gSceneCut;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4>               gOutColor;
[[vk::binding(7, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(8, 0)]] RWStructuredBuffer<half>                 gFp16Half; // Read-only view of CyNNL mlpFp16WeightsBuffer

// One row per lane, padded by kRowPad halves: an unpadded row of 16/32/64 halves is 8/16/32 words,
// so the per-lane row accesses below hit the same bank 8 to 32 times; with +8 halves (16 bytes, which
// keeps every row 16-byte aligned for coopMatLoad/Store) the stride is 12/20/36 words -> 4-way at most.
static const uint kRowPad = 8u;
static const uint kMaxRowStride = 64u + kRowPad;
groupshared half sPing[32 * kMaxRowStride];
groupshared half sPong[32 * kMaxRowStride];

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainBlendInlineCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint lane = ltid.x;
    uint totalPixels = pc.width * pc.height;
    // 1D dispatch folded into (x, y) by ComputeKernel::dispatchLinear (> 65535 groups at 4K).
    uint idx = cynnlLinearGroupIndex(gid) * 32u + lane;
    bool active = (idx < totalPixels);

    // Uniform subgroup scene-cut / guardrail check
    CynfiSceneCutGpuResult sc = gSceneCut[0];
    bool extrapGuard = (pc.isExtrap != 0u) && (sc.unsafeFlowPixels > pc.maxUnsafePixels);
    if (sc.isSceneCut != 0u || extrapGuard) {
        if (active) {
            gOutColor[idx] = (pc.isExtrap == 0u && pc.tOrDt < 0.5) ? gColor0[idx] : gColor1[idx];
        }
        return;
    }

    uint y = active ? (idx / pc.width) : 0u;
    uint x = active ? (idx - y * pc.width) : 0u;

    CynfiBlendContext ctx;
    if (active) {
        float feat[32];
        cynfiExtractFeaturesAndContext<true>(gWarp0, gWarp1, gAux, pc.width, pc.height, x, y,
                                             pc.tOrDt, pc.isExtrap, pc.depthOcclusionEps, 0.0, 0.0,
                                             sc.exposureScale, feat, ctx);
        uint rowBase = lane * (32u + kRowPad);
        [ForceUnroll]
        for (uint i = 0u; i < 32u; ++i) {
            sPing[rowBase + i] = half(feat[i]);
        }
    } else {
        uint rowBase = lane * (32u + kRowPad);
        [ForceUnroll]
        for (uint i = 0u; i < 32u; ++i) {
            sPing[rowBase + i] = half(0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    // Hidden layers 0 .. numLayers-2 (both inDim and outDim are multiples of 16: 32->HidN, HidN->HidN)
    uint numHidden = pc.numLayers - 1u;
    for (uint l = 0u; l < numHidden; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint inDim = lay.inDim;
        uint outDim = lay.outDim;
        uint inTiles = inDim >> 4u;
        uint outTiles = outDim >> 4u;
        uint inStride = inDim + kRowPad;   // groupshared row strides (padded), see kRowPad
        uint outStride = outDim + kRowPad;
        uint wBase = lay.weightOffset;
        uint bBase = lay.biasOffset;

        for (uint rt = 0u; rt < 2u; ++rt) {
            for (uint ct = 0u; ct < outTiles; ++ct) {
                MatCH16 acc = MatCH16(half(0.0));
                for (uint kt = 0u; kt < inTiles; ++kt) {
                    MatA mA = coopMatLoad<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA,
                                          CoopMatMatrixLayout.RowMajor>(
                        sPing, (rt * 16u) * inStride + kt * 16u, inStride);
                    // W is [outDim x inDim] row-major -> ColumnMajor load with stride inDim gives W^T!
                    MatB mB = coopMatLoad<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB,
                                          CoopMatMatrixLayout.ColumnMajor>(
                        gFp16Half, wBase + (ct * 16u) * inDim + kt * 16u, inDim);
                    acc = coopMatMulAdd<half, false>(mA, mB, acc);
                }
                acc.Store<CoopMatMatrixLayout.RowMajor>(sPong, (rt * 16u) * outStride + ct * 16u, outStride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Add bias + activation per lane and swap sPong -> sPing
        uint rowBase = lane * outStride;
        for (uint o = 0u; o < outDim; ++o) {
            float v = float(sPong[rowBase + o]);
            if (lay.useBias != 0u) {
                v += float(gFp16Half[bBase + o]);
            }
            sPing[rowBase + o] = half(cynnlActivateForward(lay.activation, v, ap));
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!active) return;

    // Final output layer (HidN -> 10): tiny register dot directly from sPing[lane * HidN]
    CynnlLayerDesc lo = gLayers[numHidden];
    uint inDim = lo.inDim;
    uint wBaseOut = lo.weightOffset;
    uint bBaseOut = lo.biasOffset;
    uint rowBase = lane * (inDim + kRowPad);

    float logits[10];
    [ForceUnroll]
    for (uint o = 0u; o < 10u; ++o) {
        float acc = (lo.useBias != 0u) ? float(gFp16Half[bBaseOut + o]) : 0.0;
        uint wRow = wBaseOut + o * inDim;
        for (uint i = 0u; i < inDim; ++i) {
            acc += float(gFp16Half[wRow + i]) * float(sPing[rowBase + i]);
        }
        logits[o] = cynnlActivateForward(lo.activation, acc, ap);
    }

    if (!cynfiLogitsFinite(logits)) {
        // Diverged / overflowed network: analytical blend instead of NaN pixels.
        gOutColor[idx] = float4(lerp(ctx.c0Safe, ctx.c1Safe, ctx.analyticalVis), 1.0);
        return;
    }
    float vis;
    float w[9];
    float3 c = cynfiReconstructFromLogits(ctx, logits, vis, w);
    gOutColor[idx] = float4(c, 1.0);
}
