// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

module ui_composite;

import cynfi;

struct UiCompositePC {
    uint width;
    uint height;
    uint premultiplied;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<UiCompositePC> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> gFrameColor;
[[vk::binding(1, 0)]] StructuredBuffer<float4>   gUiOverlay;

[shader("compute")]
[numthreads(16, 16, 1)]
public void mainCompositeUi(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    gFrameColor[idx] = cynfiCompositeUiPixel(gFrameColor[idx], gUiOverlay[idx], pc.premultiplied);
}
