// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"

#include <cstdint>
#include <span>

namespace cynfi {

// Composite UI/HUD RGBA overlay onto the generated frame so text & reticles remain 100% sharp.
// Opaque HUD pixels (ui.a == 1.0) have exact zero error relative to uiOverlay.
void compositeUiCpu(std::span<Float4> frameColor,
                    std::span<const Float4> uiOverlay,
                    uint32_t width,
                    uint32_t height,
                    bool premultiplied = false) noexcept;

} // namespace cynfi
