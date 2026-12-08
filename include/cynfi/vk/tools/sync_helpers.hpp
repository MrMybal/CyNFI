// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Synchronous helpers for tools, tests and benchmarks (target cynfi::vk_tools, not for a host
// engine). Each one creates a host-visible staging buffer, records the matching record* form of
// VkNfiSession into a one-shot command buffer, submits it to `queue` and waits.

#pragma once

#include "cynfi/core/format.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/vk/session.hpp"

#include "cynnl/vk/buffer.hpp"

namespace cynfi::vk {

using cynnl::vk::submitOneShot;

[[nodiscard]] Status uploadNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                       VkNfiSession& session, NfiNetworkSlot slot, const cynnl::CpuNetwork& cpuNet);
[[nodiscard]] Status uploadModelPackageSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                            VkNfiSession& session, const NfiModelPackage& pkg);
[[nodiscard]] Status downloadNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                         const VkNfiSession& session, NfiNetworkSlot slot, cynnl::CpuNetwork& cpuNet);
[[nodiscard]] Status reinitializeNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                             VkNfiSession& session, NfiNetworkSlot slot, uint64_t seed);
[[nodiscard]] Result<SceneCutStats> readSceneCutStatsSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                          const VkNfiSession& session);
[[nodiscard]] Result<float> readTrainLossSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                              const VkNfiSession& session);

} // namespace cynfi::vk
