// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// End-to-end GPU trainer of cynfi_train (a tool): owns a StandaloneVkDevice, submits and waits.

#include "cynfi/train/trainer_gpu.hpp"

#include "cynfi/vk/session.hpp"
#include "cynfi/vk/tools/device_helper.hpp"
#include "cynfi/vk/tools/sync_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

namespace cynfi::vk {

Result<NfiTrainReport> trainNfiModelGpu(const NfiTrainConfig& cfg,
                                        const std::vector<NfiTrainSample>& dataset,
                                        cynnl::CpuNetwork& ioNet) {
    if (dataset.empty()) {
        return Status::error(StatusCode::InvalidArgument, "trainNfiModelGpu: empty dataset");
    }
    // Samples can have different sizes (NfiTrainConfig::resolutionScales): the session is created with
    // the largest one. Every sample is uploaded as whole frames: shorter arrays would be read out of bounds.
    uint32_t sessW = 0, sessH = 0;
    for (const auto& smp : dataset) {
        const uint64_t n = static_cast<uint64_t>(smp.warp.width) * smp.warp.height;
        if (n == 0u || n > UINT32_MAX / kNfiFeatureDim ||
            smp.warp.warp0.size() < n || smp.warp.warp1.size() < n || smp.warp.aux.size() < n ||
            smp.gtColor.size() < n || !std::isfinite(smp.fraction)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "trainNfiModelGpu: every sample must hold whole warp.width x warp.height frames and a finite fraction");
        }
        if (n > static_cast<uint64_t>(sessW) * sessH) {
            sessW = smp.warp.width;
            sessH = smp.warp.height;
        }
    }
    auto devRes = StandaloneVkDevice::create(cfg.gpuDeviceIndex);
    if (!devRes.ok()) {
        return devRes.status();
    }
    auto dev = std::move(devRes.value());

    VkNfiSessionCreateInfo si{};
    si.width = sessW;
    si.height = sessH;
    si.config = cfg.pipeline;
    si.backend = Backend::Analytical; // training never synthesizes frames: no blend pipeline to create
    si.enableTraining = true;
    si.shaderSource = dev->nfiShaderSource();

    auto sessRes = VkNfiSession::create(dev->ctx, si);
    if (!sessRes.ok()) return sessRes.status();
    auto sess = std::move(sessRes.value());

    const bool isExtrap = (cfg.mode == GenerationMode::Extrapolation);
    const NfiNetworkSlot slot = isExtrap ? NfiNetworkSlot::Extrap : NfiNetworkSlot::Interp;
    if (auto st = uploadNetworkSync(dev->ctx, dev->computeQueue, dev->commandPool, sess, slot, ioNet); !st.ok()) {
        return st;
    }

    // Upload dataset samples (warp0, warp1, aux, gt) to GPU buffers once
    struct GpuSample {
        GpuBuffer w0, w1, aux, gt;
        float frac = 0.5f;
        GenerationMode mode = GenerationMode::Interpolation;
        NfiTrainStepOptions options{};
    };
    constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkMemoryPropertyFlags kDev = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto uploadArr = [&](const void* src, VkDeviceSize bytes, GpuBuffer& dst) -> Status {
        auto dRes = GpuBuffer::create(dev->ctx, bytes, kStorage, kDev);
        if (!dRes.ok()) return dRes.status();
        auto sRes = GpuBuffer::create(dev->ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHost);
        if (!sRes.ok()) return sRes.status();
        if (auto st = sRes.value().uploadHost(src, bytes); !st.ok()) return st;
        if (auto st = submitOneShot(dev->ctx, dev->computeQueue, dev->commandPool, [&](VkCommandBuffer cmd) {
                dev->ctx.barrierHostToCompute(cmd);
                VkBufferCopy cp{0, 0, bytes};
                dev->ctx.table().vkCmdCopyBuffer(cmd, sRes.value().handle(), dRes.value().handle(), 1, &cp);
                dev->ctx.barrierTransferToCompute(cmd); // visible to the training kernels of later submits
            }); !st.ok()) return st;
        dst = std::move(dRes.value());
        return Status::success();
    };

    std::vector<GpuSample> gpuSamples(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) {
        const VkDeviceSize N = static_cast<VkDeviceSize>(dataset[i].warp.width) * dataset[i].warp.height;
        if (auto st = uploadArr(dataset[i].warp.warp0.data(), N * sizeof(Float4), gpuSamples[i].w0); !st.ok()) return st;
        if (auto st = uploadArr(dataset[i].warp.warp1.data(), N * sizeof(Float4), gpuSamples[i].w1); !st.ok()) return st;
        if (auto st = uploadArr(dataset[i].warp.aux.data(), N * sizeof(WarpAuxPixel), gpuSamples[i].aux); !st.ok()) return st;
        if (auto st = uploadArr(dataset[i].gtColor.data(), N * sizeof(Float4), gpuSamples[i].gt); !st.ok()) return st;
        gpuSamples[i].frac = dataset[i].fraction;
        gpuSamples[i].mode = dataset[i].mode;
        gpuSamples[i].options = {dataset[i].warp.width, dataset[i].warp.height, dataset[i].warp.exposureScale};
    }

    // One loss slot per sample: the losses of a whole epoch are read back once (non-blocking steps).
    auto lossRbRes = GpuBuffer::create(dev->ctx, std::max<VkDeviceSize>(16, gpuSamples.size() * sizeof(float)),
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHost);
    if (!lossRbRes.ok()) return lossRbRes.status();
    auto& lossRb = lossRbRes.value();
    std::vector<float> stepLosses(gpuSamples.size());

    NfiTrainReport rep{};
    rep.usedBackend = TrainBackend::Gpu;
    rep.deviceName  = dev->ctx.capabilities().deviceName;

    std::vector<size_t> order(gpuSamples.size());
    std::iota(order.begin(), order.end(), 0u);
    cynnl::Rng rng(cfg.seed);

    for (uint32_t ep = 0; ep < cfg.epochs; ++ep) {
        for (size_t i = order.size(); i > 1; --i) {
            const size_t j = rng.nextU32() % static_cast<uint32_t>(i);
            std::swap(order[i - 1], order[j]);
        }

        // Record many steps per command buffer (CyNNL's step state lives on the GPU), but keep each
        // submission short: high-resolution samples would otherwise run into the OS's GPU timeout.
        constexpr uint64_t kMaxPixelsPerSubmit = 8ull * 1024ull * 1024ull;
        for (size_t begin = 0; begin < order.size();) {
            size_t end = begin;
            uint64_t pixels = 0;
            while (end < order.size()) {
                const auto& o = gpuSamples[order[end]].options;
                const uint64_t n = static_cast<uint64_t>(o.width) * o.height;
                if (end > begin && pixels + n > kMaxPixelsPerSubmit) break;
                pixels += n;
                ++end;
            }
            Status recSt = Status::success();
            auto st = submitOneShot(dev->ctx, dev->computeQueue, dev->commandPool, [&](VkCommandBuffer cmd) {
                for (size_t k = begin; k < end && recSt.ok(); ++k) {
                    const auto& gs = gpuSamples[order[k]];
                    recSt = sess.recordTrainStepFromWarp(cmd, gs.w0.slice(), gs.w1.slice(), gs.aux.slice(),
                                                         gs.gt.slice(), gs.frac, gs.mode, cfg.loss, gs.options);
                    if (recSt.ok()) {
                        recSt = sess.recordTrainLossReadback(cmd, lossRb.slice(k * sizeof(float), sizeof(float)));
                    }
                }
            });
            if (!st.ok()) return st;
            if (!recSt.ok()) return recSt;
            begin = end;
        }
        if (auto dl = lossRb.downloadHost(stepLosses.data(), stepLosses.size() * sizeof(float)); !dl.ok()) return dl;

        double epLoss = 0.0;
        for (float l : stepLosses) epLoss += static_cast<double>(l);
        epLoss /= static_cast<double>(stepLosses.size());
        if (ep == 0u) rep.initialLoss = epLoss;
        rep.finalLoss = epLoss;

        if (cfg.verbose && (ep == 0u || ep + 1u == cfg.epochs || (ep + 1u) % 5u == 0u)) {
            std::cout << "[cynfi-train][GPU: " << rep.deviceName << "] epoch " << (ep + 1u)
                      << "/" << cfg.epochs << "  loss=" << epLoss << "\n";
        }
    }

    if (auto st = downloadNetworkSync(dev->ctx, dev->computeQueue, dev->commandPool, sess, slot, ioNet); !st.ok()) {
        return st;
    }
    return rep;
}

} // namespace cynfi::vk
