// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// GPU path of cynfi::trainNfiModel (built when CyNFI has Vulkan: CYNFI_HAS_VULKAN). A tool: it
// creates its own Vulkan instance and device (StandaloneVkDevice), submits and waits.

#pragma once

#include "cynfi/train/trainer.hpp"

#include <vector>

namespace cynfi::vk {

[[nodiscard]] Result<NfiTrainReport> trainNfiModelGpu(const NfiTrainConfig& cfg,
                                                      const std::vector<NfiTrainSample>& dataset,
                                                      cynnl::CpuNetwork& ioNet);

} // namespace cynfi::vk
