// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/ui_composite.hpp"

#include <algorithm>

namespace cynfi {

void compositeUiCpu(std::span<Float4> frameColor,
                    std::span<const Float4> uiOverlay,
                    uint32_t width,
                    uint32_t height,
                    bool premultiplied) noexcept {
    const size_t n = static_cast<size_t>(width) * height;
    if (uiOverlay.size() < n || frameColor.size() < n) {
        return;
    }

    for (size_t i = 0; i < n; ++i) {
        const Float4 ui = uiOverlay[i];
        const float a = std::clamp(ui.a, 0.0f, 1.0f);
        if (a <= 0.0f) {
            continue;
        }
        if (a >= 1.0f) {
            frameColor[i] = {ui.r, ui.g, ui.b, 1.0f};
            continue;
        }
        const Float4 bg = frameColor[i];
        const float invA = 1.0f - a;
        if (premultiplied) {
            frameColor[i] = {
                ui.r + invA * bg.r,
                ui.g + invA * bg.g,
                ui.b + invA * bg.b,
                1.0f
            };
        } else {
            frameColor[i] = {
                ui.r * a + invA * bg.r,
                ui.g * a + invA * bg.g,
                ui.b * a + invA * bg.b,
                1.0f
            };
        }
    }
}

} // namespace cynfi
