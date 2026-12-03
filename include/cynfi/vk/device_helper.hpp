// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Optional standalone Vulkan 1.3 device creation helper for CLI tools, tests, and benchmarks.
// NOTE: cynfi::vk::VkNfiSession NEVER owns VkDevice — host engines inject their own VkContext.
//
// The device is created with exactly what cynnl::vk::queryDeviceRequirements() asks for (CyNNL 0.3),
// and the enabled feature chain / extension list is forwarded to VkContext::create(), so the
// capabilities CyNNL reports match what is really enabled.

#pragma once

#include "cynfi/vk/context.hpp"

#include <memory>

namespace cynfi::vk {

struct StandaloneVkDevice {
    VkInstance       instance       = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice         device         = VK_NULL_HANDLE;
    uint32_t         computeQueueFamily = 0;
    VkQueue          computeQueue   = VK_NULL_HANDLE;
    VkCommandPool    commandPool    = VK_NULL_HANDLE;
    VkContext        ctx{};

    // Instance-level entry points resolved for `instance` only. volk's process-wide pointers are left
    // untouched: reloading them for this instance would break any other instance alive in the
    // process (e.g. a host's VkDebugUtilsMessengerEXT could no longer be destroyed).
    PFN_vkDestroyInstance     destroyInstanceFn   = nullptr;
    PFN_vkGetDeviceProcAddr   getDeviceProcAddrFn = nullptr;

    StandaloneVkDevice() = default;
    ~StandaloneVkDevice() { destroy(); }
    StandaloneVkDevice(const StandaloneVkDevice&) = delete;
    StandaloneVkDevice& operator=(const StandaloneVkDevice&) = delete;

    void destroy() noexcept;

    // preferredDeviceIndex < 0: first discrete Vulkan 1.3 GPU, otherwise the first Vulkan 1.3 GPU.
    // Every Vulkan object created before a failure is destroyed before returning the error.
    static Result<std::unique_ptr<StandaloneVkDevice>> create(int32_t preferredDeviceIndex = -1);
};

} // namespace cynfi::vk
