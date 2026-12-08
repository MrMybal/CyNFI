// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/vk/tools/sync_helpers.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>

namespace cynfi::vk {

namespace {

constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

// A host-visible, host-coherent buffer mapped for its whole life (tools only).
struct MappedStaging {
    const VkContext* ctx = nullptr;
    GpuBuffer buf;
    void* mapped = nullptr;

    ~MappedStaging() {
        if (mapped != nullptr) ctx->table().vkUnmapMemory(ctx->device(), buf.memory());
    }

    static Result<std::unique_ptr<MappedStaging>> create(const VkContext& ctx, uint64_t bytes, VkBufferUsageFlags usage) {
        auto st = std::make_unique<MappedStaging>();
        st->ctx = &ctx;
        auto b = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), usage, kHostMem);
        if (!b.ok()) return b.status();
        st->buf = std::move(b.value());
        if (ctx.table().vkMapMemory(ctx.device(), st->buf.memory(), st->buf.memoryOffset(), VK_WHOLE_SIZE, 0,
                                    &st->mapped) != VK_SUCCESS) {
            st->mapped = nullptr;
            return Status::error(StatusCode::DeviceError, "vkMapMemory failed for a staging buffer");
        }
        return st;
    }

    [[nodiscard]] StagingRange range() const noexcept { return StagingRange{buf.slice(), mapped}; }
};

Status submitRecorded(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                      const std::function<Status(VkCommandBuffer)>& rec) {
    Status recSt = Status::success();
    auto st = submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) { recSt = rec(cmd); });
    if (!recSt.ok()) return recSt;
    return st;
}

} // namespace

Status uploadNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                         VkNfiSession& session, NfiNetworkSlot slot, const cynnl::CpuNetwork& cpuNet) {
    auto bytes = session.prepareNetwork(slot, cpuNet.config());
    if (!bytes.ok()) return bytes.status();
    auto staging = MappedStaging::create(ctx, bytes.value(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!staging.ok()) return staging.status();
    const StagingRange range = staging.value()->range();
    return submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        return session.recordUploadNetwork(cmd, slot, cpuNet, range);
    });
}

Status uploadModelPackageSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                              VkNfiSession& session, const NfiModelPackage& pkg) {
    auto bytes = session.prepareModelPackage(pkg);
    if (!bytes.ok()) return bytes.status();
    auto staging = MappedStaging::create(ctx, bytes.value(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!staging.ok()) return staging.status();
    const StagingRange range = staging.value()->range();
    return submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        return session.recordUploadModelPackage(cmd, pkg, range);
    });
}

Status downloadNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                           const VkNfiSession& session, NfiNetworkSlot slot, cynnl::CpuNetwork& cpuNet) {
    const uint64_t bytes = session.downloadStagingBytes(slot);
    if (bytes == 0u) return Status::error(StatusCode::InvalidArgument, "downloadNetworkSync: no GPU network in this slot");
    auto staging = MappedStaging::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!staging.ok()) return staging.status();
    const auto& stg = *staging.value();
    if (auto st = submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            return session.recordDownloadNetwork(cmd, slot, stg.buf.slice());
        }); !st.ok()) return st;
    return session.applyDownloadNetwork(slot, stg.mapped, bytes, cpuNet);
}

Status reinitializeNetworkSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                               VkNfiSession& session, NfiNetworkSlot slot, uint64_t seed) {
    const uint64_t bytes = session.uploadStagingBytes(slot);
    if (bytes == 0u) return Status::error(StatusCode::InvalidArgument, "reinitializeNetworkSync: no GPU network in this slot");
    auto staging = MappedStaging::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!staging.ok()) return staging.status();
    const StagingRange range = staging.value()->range();
    return submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        return session.recordReinitializeNetwork(cmd, slot, range, seed);
    });
}

Result<SceneCutStats> readSceneCutStatsSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                            const VkNfiSession& session) {
    auto staging = MappedStaging::create(ctx, VkNfiSession::kSceneCutStatsBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!staging.ok()) return staging.status();
    const auto& stg = *staging.value();
    if (auto st = submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            return session.recordSceneCutStatsReadback(cmd, stg.buf.slice());
        }); !st.ok()) return st;
    return VkNfiSession::decodeSceneCutStats(stg.mapped, VkNfiSession::kSceneCutStatsBytes);
}

Result<float> readTrainLossSync(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                const VkNfiSession& session) {
    auto staging = MappedStaging::create(ctx, sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!staging.ok()) return staging.status();
    const auto& stg = *staging.value();
    if (auto st = submitRecorded(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            return session.recordTrainLossReadback(cmd, stg.buf.slice(0, sizeof(float)));
        }); !st.ok()) return st;
    float loss = 0.0f;
    std::memcpy(&loss, stg.mapped, sizeof(loss));
    return loss;
}

} // namespace cynfi::vk
