// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan 1.3 device for CLI tools, tests and benchmarks (target cynfi::vk_tools, not
// for a host engine). cynfi::vk::VkNfiSession never owns a VkDevice: a host gives its own VkContext.
//
// The device is created with exactly what cynnl::vk::queryDeviceRequirements() asks for (CyNNL 0.4),
// and the enabled feature chain / extension list is forwarded to VkContext::create(), so the
// capabilities CyNNL reports match what is really enabled.

#pragma once

#include "cynfi/vk/context.hpp"
#include "cynfi/vk/shader_source.hpp"

#include "cynnl/vk/shader_source.hpp"

#include <memory>

namespace cynfi::vk {

// SPIR-V for tools when a library was built without embedded programs (CYNFI_EMBED_SPIRV=OFF,
// CYNNL_EMBED_SPIRV=OFF): loaded from $CYNFI_SPIRV_DIR / $CYNNL_SPIRV_DIR, or else from the
// directories the build wrote them to. Each pointer is null when that library embeds its programs.
struct ToolSpirv {
    std::unique_ptr<cynnl::vk::SpirvLibrary> cynnl; // for ExternalVkContext::shaderSource
    std::unique_ptr<NfiSpirvLibrary>         nfi;   // for VkNfiSessionCreateInfo::shaderSource
};
[[nodiscard]] Result<ToolSpirv> loadToolSpirv();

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

    // What the device was created with (its feature chain points into this object).
    std::unique_ptr<DeviceRequirements> requirements;
    // Programs of libraries built without embedded SPIR-V (see loadToolSpirv).
    ToolSpirv spirv;

    // Source to put in VkNfiSessionCreateInfo::shaderSource (nullptr = embedded programs).
    [[nodiscard]] const IShaderBinarySource* nfiShaderSource() const noexcept { return spirv.nfi.get(); }

    // The ExternalVkContext `ctx` was created from: create another VkContext on the same device,
    // e.g. with disableCooperativeVector / disableCooperativeMatrix to force the common path.
    [[nodiscard]] ExternalVkContext externalContext() const noexcept;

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
