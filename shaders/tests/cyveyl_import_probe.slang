// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Build-time check (tests only, never loaded): a shader of ANOTHER project imports CyNFI's public
// module the way Cyveyl compiles its programs:
//   slangc -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
// together with CyNNL's module, with bindings the host chooses (set 3 here). cynfi.slang declares
// no binding of its own: every buffer is a function parameter, so there is nothing to collide with.
// Every public name starts with cynfi / Cynfi / CYNFI.

import cynnl;
import cynfi;

[[vk::binding(0, 3)]] StructuredBuffer<float4>            hostWarp0;
[[vk::binding(1, 3)]] StructuredBuffer<float4>            hostWarp1;
[[vk::binding(2, 3)]] StructuredBuffer<CynfiWarpAuxPixel> hostAux;
[[vk::binding(3, 3)]] StructuredBuffer<float4>            hostUi;
[[vk::binding(4, 3)]] RWStructuredBuffer<float4>          hostOut;

struct ProbePC {
    uint  width;
    uint  height;
    float t;
    float depthOcclusionEps;
};
[[vk::push_constant]] ConstantBuffer<ProbePC> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void hostCynfiProbe(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    const uint idx = tid.y * pc.width + tid.x;

    float features[32];
    CynfiBlendContext ctx;
    cynfiExtractFeaturesAndContext(hostWarp0, hostWarp1, hostAux, pc.width, pc.height, tid.x, tid.y,
                                   pc.t, 0u, pc.depthOcclusionEps, 1.0, 1.0, features, ctx);
    float logits[10];
    [ForceUnroll]
    for (uint i = 0u; i < 10u; ++i) logits[i] = features[i];
    if (!cynfiLogitsFinite(logits)) {
        [ForceUnroll]
        for (uint i = 0u; i < 10u; ++i) logits[i] = 0.0;
    }
    float vis;
    float weights[9];
    const float3 c = cynfiReconstructFromLogits(ctx, logits, vis, weights);
    hostOut[idx] = cynfiCompositeUiPixel(float4(cynfiSanitizeColor(c), 1.0), hostUi[idx], 0u);
}
