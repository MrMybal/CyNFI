// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"

namespace cynfi::vk {

// Re-export CyNNL 0.4 non-owning Vulkan context & buffer primitives (zero duplication).
// VkContext is a copyable shared handle: VkNfiSession keeps its own copy of the host's context
// (the single VkContext of the process). Submission helpers (submitOneShot) are not re-exported
// here: cynfi_vk never submits; tools use cynfi/vk/tools/sync_helpers.hpp.
using ExternalVkContext   = cynnl::vk::ExternalVkContext;
using HardwareCapabilities = cynnl::vk::HardwareCapabilities;
using VkContext           = cynnl::vk::VkContext;
using BufferSlice         = cynnl::vk::BufferSlice;
using GpuBuffer           = cynnl::vk::GpuBuffer;
using VkTimestampProfiler = cynnl::vk::VkTimestampProfiler;
using DeviceRequirements  = cynnl::vk::DeviceRequirements;
using cynnl::vk::queryDeviceRequirements;

} // namespace cynfi::vk
