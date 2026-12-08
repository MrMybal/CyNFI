// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/vk/tools/device_helper.hpp"

#include <cstdlib>
#include <string>
#include <vector>

#ifndef CYNFI_TOOLS_NFI_SPIRV_DIR
#define CYNFI_TOOLS_NFI_SPIRV_DIR ""
#endif
#ifndef CYNFI_TOOLS_CYNNL_SPIRV_DIR
#define CYNFI_TOOLS_CYNNL_SPIRV_DIR ""
#endif

namespace cynfi::vk {

namespace {
std::filesystem::path spirvDir(const char* envName, const char* builtDir) {
    if (const char* env = std::getenv(envName); env != nullptr && env[0] != '\0') return env;
    return builtDir;
}
} // namespace

Result<ToolSpirv> loadToolSpirv() {
    ToolSpirv out;
    if (!cynnl::vk::hasEmbeddedSpirv()) {
        out.cynnl = std::make_unique<cynnl::vk::SpirvLibrary>();
        auto n = out.cynnl->loadDirectory(spirvDir("CYNNL_SPIRV_DIR", CYNFI_TOOLS_CYNNL_SPIRV_DIR), true);
        if (!n.ok()) return n.status();
    }
    if (!hasEmbeddedNfiSpirv()) {
        out.nfi = std::make_unique<NfiSpirvLibrary>();
        auto n = out.nfi->loadDirectory(spirvDir("CYNFI_SPIRV_DIR", CYNFI_TOOLS_NFI_SPIRV_DIR), true);
        if (!n.ok()) return n.status();
    }
    return out;
}

ExternalVkContext StandaloneVkDevice::externalContext() const noexcept {
    ExternalVkContext ext{};
    ext.instance = instance;
    ext.physicalDevice = physicalDevice;
    ext.device = device;
    ext.computeQueueFamilyIndex = computeQueueFamily;
    ext.getInstanceProcAddr = vkGetInstanceProcAddr;
    ext.shaderSource = spirv.cynnl.get();
    if (requirements) {
        ext.enabledFeatureChain = &requirements->features2; // linked by featureChain() at creation
        ext.enabledExtensionNames = requirements->extensions.data();
        ext.enabledExtensionCount = static_cast<uint32_t>(requirements->extensions.size());
    }
    return ext;
}

void StandaloneVkDevice::destroy() noexcept {
    if (device != VK_NULL_HANDLE) {
        // Device entry points come from VkContext's table when it exists; otherwise (failure between
        // vkCreateDevice and VkContext::create) from this instance's vkGetDeviceProcAddr.
        PFN_vkDestroyDevice destroyDevice = nullptr;
        if (ctx.valid()) {
            ctx.table().vkDeviceWaitIdle(device);
            if (commandPool != VK_NULL_HANDLE) {
                ctx.table().vkDestroyCommandPool(device, commandPool, nullptr);
            }
            destroyDevice = ctx.table().vkDestroyDevice;
            ctx = VkContext{}; // release CyNNL's shared state before the device goes away
        } else if (getDeviceProcAddrFn != nullptr) {
            destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(getDeviceProcAddrFn(device, "vkDestroyDevice"));
        }
        commandPool = VK_NULL_HANDLE;
        if (destroyDevice != nullptr) destroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE && destroyInstanceFn != nullptr) {
        destroyInstanceFn(instance, nullptr);
    }
    instance = VK_NULL_HANDLE;
    destroyInstanceFn = nullptr;
    getDeviceProcAddrFn = nullptr;
    computeQueue = VK_NULL_HANDLE;
    physicalDevice = VK_NULL_HANDLE;
}

Result<std::unique_ptr<StandaloneVkDevice>> StandaloneVkDevice::create(int32_t preferredDeviceIndex) {
    if (volkInitialize() != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "volkInitialize() failed (no Vulkan loader found)");
    }

    // `out` owns every handle from the moment it is created: an early return destroys them.
    auto out = std::make_unique<StandaloneVkDevice>();
    auto spirvRes = loadToolSpirv();
    if (!spirvRes.ok()) return spirvRes.status();
    out->spirv = std::move(spirvRes.value());

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "CyNFI";
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 2, 0);
    appInfo.pEngineName = "CyNFI";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 2, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &appInfo;
    if (vkCreateInstance(&ici, nullptr, &out->instance) != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "vkCreateInstance failed");
    }
    // Resolve the few instance-level functions used here for this instance only (see the header).
    auto load = [&](const char* name) { return vkGetInstanceProcAddr(out->instance, name); };
    out->destroyInstanceFn = reinterpret_cast<PFN_vkDestroyInstance>(load("vkDestroyInstance"));
    out->getDeviceProcAddrFn = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load("vkGetDeviceProcAddr"));
    const auto enumeratePhysicalDevices =
        reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load("vkEnumeratePhysicalDevices"));
    const auto getPhysicalDeviceProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(load("vkGetPhysicalDeviceProperties"));
    const auto getQueueFamilyProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(load("vkGetPhysicalDeviceQueueFamilyProperties"));
    const auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(load("vkCreateDevice"));
    if (out->destroyInstanceFn == nullptr || out->getDeviceProcAddrFn == nullptr || enumeratePhysicalDevices == nullptr ||
        getPhysicalDeviceProperties == nullptr || getQueueFamilyProperties == nullptr || createDevice == nullptr) {
        if (out->destroyInstanceFn != nullptr) out->destroyInstanceFn(out->instance, nullptr);
        out->instance = VK_NULL_HANDLE;
        return Status::error(StatusCode::Unsupported, "Vulkan loader returned no core instance entry points");
    }

    uint32_t devCount = 0;
    enumeratePhysicalDevices(out->instance, &devCount, nullptr);
    if (devCount == 0) {
        return Status::error(StatusCode::Unsupported, "No Vulkan physical devices available");
    }
    std::vector<VkPhysicalDevice> devs(devCount);
    enumeratePhysicalDevices(out->instance, &devCount, devs.data());

    auto apiOf = [&](uint32_t i) {
        VkPhysicalDeviceProperties props{};
        getPhysicalDeviceProperties(devs[i], &props);
        return props;
    };

    uint32_t chosen = UINT32_MAX;
    if (preferredDeviceIndex >= 0) {
        if (static_cast<uint32_t>(preferredDeviceIndex) >= devCount) {
            return Status::error(StatusCode::OutOfRange,
                                 "Vulkan device index " + std::to_string(preferredDeviceIndex) + " out of range (" +
                                 std::to_string(devCount) + " devices)");
        }
        chosen = static_cast<uint32_t>(preferredDeviceIndex);
    } else {
        for (uint32_t i = 0; i < devCount && chosen == UINT32_MAX; ++i) {
            const auto p = apiOf(i);
            if (p.apiVersion >= VK_API_VERSION_1_3 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) chosen = i;
        }
        for (uint32_t i = 0; i < devCount && chosen == UINT32_MAX; ++i) {
            if (apiOf(i).apiVersion >= VK_API_VERSION_1_3) chosen = i;
        }
        if (chosen == UINT32_MAX) {
            return Status::error(StatusCode::Unsupported, "No Vulkan 1.3 physical device available");
        }
    }
    out->physicalDevice = devs[chosen];
    if (apiOf(chosen).apiVersion < VK_API_VERSION_1_3) {
        return Status::error(StatusCode::Unsupported, std::string("Vulkan device '") + apiOf(chosen).deviceName +
                                                      "' does not support Vulkan 1.3");
    }

    // Compute queue family (prefer a compute+graphics family, like most engines' main queue)
    uint32_t qfCount = 0;
    getQueueFamilyProperties(out->physicalDevice, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    getQueueFamilyProperties(out->physicalDevice, &qfCount, qfs.data());
    bool foundQ = false;
    for (uint32_t i = 0; i < qfCount && !foundQ; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            out->computeQueueFamily = i;
            foundQ = true;
        }
    }
    if (!foundQ) {
        return Status::error(StatusCode::Unsupported, "Selected GPU has no compute queue");
    }

    // CyNNL 0.3: the extensions and features every supported backend needs (DP4a, CoopMat, CoopVec
    // + replicated composites, float atomics, push descriptors, subgroup size control, BDA).
    auto reqRes = queryDeviceRequirements(out->instance, out->physicalDevice, {}, vkGetInstanceProcAddr);
    if (!reqRes.ok()) return reqRes.status();
    out->requirements = std::make_unique<DeviceRequirements>(std::move(reqRes.value()));
    DeviceRequirements& req = *out->requirements;
    if (!req.usable()) {
        std::string missing;
        for (const auto& m : req.missingRequired) missing += (missing.empty() ? "" : ", ") + m;
        return Status::error(StatusCode::Unsupported, "Vulkan device lacks features CyNNL requires: " + missing);
    }
    void* featureChain = req.featureChain();

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = out->computeQueueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = featureChain;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.data();
    if (createDevice(out->physicalDevice, &dci, nullptr, &out->device) != VK_SUCCESS) {
        return Status::error(StatusCode::DeviceError, "vkCreateDevice failed");
    }

    auto ctxRes = VkContext::create(out->externalContext());
    if (!ctxRes.ok()) {
        return ctxRes.status();
    }
    out->ctx = std::move(ctxRes.value());
    out->ctx.table().vkGetDeviceQueue(out->device, out->computeQueueFamily, 0, &out->computeQueue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = out->computeQueueFamily;
    if (out->ctx.table().vkCreateCommandPool(out->device, &cpci, nullptr, &out->commandPool) != VK_SUCCESS) {
        return Status::error(StatusCode::DeviceError, "vkCreateCommandPool failed");
    }
    return out;
}

} // namespace cynfi::vk
