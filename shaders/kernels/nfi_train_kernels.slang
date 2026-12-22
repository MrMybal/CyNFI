// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// End-to-End GPU Training Kernels for CyNFI + CyNNL 0.3 (split training API):
//   1) mainExtractTrainFeatures  : Extracts 32-dim local features for CyNNL VkNetwork and stores the
//                                  per-pixel blend context reused by the two kernels below
//   2) mainReconstructFromLogits : Reconstructs full image I_hat(z) from the logits written by
//                                  VkNetwork::recordTrainForward
//   3) mainComputeNfiOutputGrad  : Exact analytical gradient of the weighted Charbonnier + 4-neighbor
//      spatial gradient loss through the sigmoid visibility and the softmax 3x3 kernel. Writes the
//      per-pixel dL_pixel/dz; VkNetwork::recordTrainBackward applies gradScale = 1/N (mean loss).

module nfi_train_kernels;

import cynnl;
import cynfi;

struct TrainNfiPC {
    uint  width;
    uint  height;
    uint  isExtrap;
    float tOrDt;
    float depthOcclusionEps;
    float charbonnierEps;
    float spatialGradWeight;
    float disoccBoost;
    float shadowReflBoost;
    float exposureScale; // <= 0: the one measured by the last recordPrepareFlow (gSceneCut)
};

[[vk::push_constant]]
ConstantBuffer<TrainNfiPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>            gWarp0;
[[vk::binding(1, 0)]] StructuredBuffer<float4>            gWarp1;
[[vk::binding(2, 0)]] StructuredBuffer<CynfiWarpAuxPixel> gAux;
[[vk::binding(3, 0)]] StructuredBuffer<float4>            gGtColor;
[[vk::binding(4, 0)]] StructuredBuffer<float>             gLogits;
[[vk::binding(5, 0)]] RWStructuredBuffer<float>           gFeaturesOut;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4>          gReconBuf;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>           gOutputGradOut;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>            gLossAccumU32;
// Blend context of every pixel, written once by mainExtractTrainFeatures and read by the two later
// kernels (the extraction is the expensive part: 13-21 neighbor evaluations per pixel).
[[vk::binding(9, 0)]] RWStructuredBuffer<float>           gCtxPacked;
[[vk::binding(10, 0)]] StructuredBuffer<CynfiSceneCutGpuResult> gSceneCut;

static const uint kCtxFloats = 44u; // c0Safe 3 | c1Safe 3 | tapColors 27 | tapMaskBias 9 | vis | impW

void storeContext(uint idx, CynfiBlendContext ctx) {
    uint b = idx * kCtxFloats;
    gCtxPacked[b + 0u] = ctx.c0Safe.x; gCtxPacked[b + 1u] = ctx.c0Safe.y; gCtxPacked[b + 2u] = ctx.c0Safe.z;
    gCtxPacked[b + 3u] = ctx.c1Safe.x; gCtxPacked[b + 4u] = ctx.c1Safe.y; gCtxPacked[b + 5u] = ctx.c1Safe.z;
    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        gCtxPacked[b + 6u + j * 3u + 0u] = ctx.tapColors[j].x;
        gCtxPacked[b + 6u + j * 3u + 1u] = ctx.tapColors[j].y;
        gCtxPacked[b + 6u + j * 3u + 2u] = ctx.tapColors[j].z;
        gCtxPacked[b + 33u + j] = ctx.tapMaskBias[j];
    }
    gCtxPacked[b + 42u] = ctx.analyticalVis;
    gCtxPacked[b + 43u] = ctx.importanceWeight;
}

CynfiBlendContext loadContext(uint idx) {
    uint b = idx * kCtxFloats;
    CynfiBlendContext ctx;
    ctx.c0Safe = float3(gCtxPacked[b + 0u], gCtxPacked[b + 1u], gCtxPacked[b + 2u]);
    ctx.c1Safe = float3(gCtxPacked[b + 3u], gCtxPacked[b + 4u], gCtxPacked[b + 5u]);
    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        ctx.tapColors[j] = float3(gCtxPacked[b + 6u + j * 3u + 0u],
                                  gCtxPacked[b + 6u + j * 3u + 1u],
                                  gCtxPacked[b + 6u + j * 3u + 2u]);
        ctx.tapMaskBias[j] = gCtxPacked[b + 33u + j];
    }
    ctx.analyticalVis = gCtxPacked[b + 42u];
    ctx.importanceWeight = gCtxPacked[b + 43u];
    ctx.isHole = false; // not used after extraction
    return ctx;
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainExtractTrainFeatures(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    float feat[32];
    CynfiBlendContext ctx;
    float exposureScale = (pc.exposureScale > 0.0) ? pc.exposureScale : gSceneCut[0].exposureScale;
    cynfiExtractFeaturesAndContext<false>(gWarp0, gWarp1, gAux, pc.width, pc.height, x, y,
                                          pc.tOrDt, pc.isExtrap, pc.depthOcclusionEps,
                                          pc.disoccBoost, pc.shadowReflBoost, exposureScale, feat, ctx);

    uint idx = y * pc.width + x;
    uint base = idx * 32u;
    [ForceUnroll]
    for (uint i = 0u; i < 32u; ++i) {
        gFeaturesOut[base + i] = feat[i];
    }
    storeContext(idx, ctx);
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainReconstructFromLogits(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    CynfiBlendContext ctx = loadContext(idx);
    uint base = idx * 10u;
    float logits[10];
    [ForceUnroll]
    for (uint k = 0u; k < 10u; ++k) {
        logits[k] = gLogits[base + k];
    }

    float vis;
    float w[9];
    float3 recon = cynfiReconstructFromLogits(ctx, logits, vis, w);
    gReconBuf[idx] = float4(recon, 1.0);
}

float2 charbLossAndGrad(float diff, float eps2) {
    float s = sqrt(diff * diff + eps2);
    return float2(s, diff / s);
}

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainComputeNfiOutputGrad(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    CynfiBlendContext ctx = loadContext(idx);
    uint base = idx * 10u;
    float logits[10];
    [ForceUnroll]
    for (uint k = 0u; k < 10u; ++k) {
        logits[k] = gLogits[base + k];
    }

    float m;
    float w[9];
    float3 I = cynfiReconstructFromLogits(ctx, logits, m, w);
    float3 G = gGtColor[idx].xyz;

    float eps2 = max(pc.charbonnierEps * pc.charbonnierEps, 1e-12); // kNfiMinCharbonnierEps2
    float inv3 = 1.0 / 3.0;
    float impW = ctx.importanceWeight;

    float2 cr = charbLossAndGrad(I.x - G.x, eps2);
    float2 cg = charbLossAndGrad(I.y - G.y, eps2);
    float2 cb = charbLossAndGrad(I.z - G.z, eps2);

    float pixelLoss = impW * inv3 * (cr.x + cg.x + cb.x);
    float3 gI = float3(impW * inv3 * cr.y, impW * inv3 * cg.y, impW * inv3 * cb.y);

    float lam = pc.spatialGradWeight;
    if (lam > 0.0) {
        float cScale = lam * inv3;
        if (x + 1u < pc.width) {
            uint rIdx = idx + 1u;
            float3 Ir = gReconBuf[rIdx].xyz;
            float3 Gr = gGtColor[rIdx].xyz;
            float2 er = charbLossAndGrad((Ir.x - I.x) - (Gr.x - G.x), eps2);
            float2 eg = charbLossAndGrad((Ir.y - I.y) - (Gr.y - G.y), eps2);
            float2 eb = charbLossAndGrad((Ir.z - I.z) - (Gr.z - G.z), eps2);
            pixelLoss += cScale * (er.x + eg.x + eb.x);
            gI -= cScale * float3(er.y, eg.y, eb.y);
        }
        if (x > 0u) {
            uint lIdx = idx - 1u;
            float3 Il = gReconBuf[lIdx].xyz;
            float3 Gl = gGtColor[lIdx].xyz;
            float2 er = charbLossAndGrad((I.x - Il.x) - (G.x - Gl.x), eps2);
            float2 eg = charbLossAndGrad((I.y - Il.y) - (G.y - Gl.y), eps2);
            float2 eb = charbLossAndGrad((I.z - Il.z) - (G.z - Gl.z), eps2);
            gI += cScale * float3(er.y, eg.y, eb.y);
        }
        if (y + 1u < pc.height) {
            uint bIdx = idx + pc.width;
            float3 Ib = gReconBuf[bIdx].xyz;
            float3 Gb = gGtColor[bIdx].xyz;
            float2 er = charbLossAndGrad((Ib.x - I.x) - (Gb.x - G.x), eps2);
            float2 eg = charbLossAndGrad((Ib.y - I.y) - (Gb.y - G.y), eps2);
            float2 eb = charbLossAndGrad((Ib.z - I.z) - (Gb.z - G.z), eps2);
            pixelLoss += cScale * (er.x + eg.x + eb.x);
            gI -= cScale * float3(er.y, eg.y, eb.y);
        }
        if (y > 0u) {
            uint tIdx = idx - pc.width;
            float3 It = gReconBuf[tIdx].xyz;
            float3 Gt = gGtColor[tIdx].xyz;
            float2 er = charbLossAndGrad((I.x - It.x) - (G.x - Gt.x), eps2);
            float2 eg = charbLossAndGrad((I.y - It.y) - (G.y - Gt.y), eps2);
            float2 eb = charbLossAndGrad((I.z - It.z) - (G.z - Gt.z), eps2);
            gI += cScale * float3(er.y, eg.y, eb.y);
        }
    }

    float3 t4 = lerp(ctx.c0Safe, ctx.c1Safe, m);
    float dLm = dot(gI, w[4] * (ctx.c1Safe - ctx.c0Safe));
    float gZ0 = dLm * (m * (1.0 - m));

    gOutputGradOut[base + 0u] = gZ0;

    [ForceUnroll]
    for (uint j = 0u; j < 9u; ++j) {
        float3 tap = (j == 4u) ? t4 : ctx.tapColors[j];
        gOutputGradOut[base + 1u + j] = w[j] * dot(gI, tap - I);
    }

    // Mean loss: one float atomic per subgroup instead of one CAS loop per pixel.
    float invN = 1.0 / float(pc.width * pc.height);
    float waveLoss = WaveActiveSum(pixelLoss * invN);
    if (WaveIsFirstLane()) {
        cynnlAtomicAddFloat(gLossAccumU32, 0u, waveLoss);
    }
}
