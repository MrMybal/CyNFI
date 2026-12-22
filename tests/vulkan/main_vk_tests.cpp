// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/session.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynfi/train/trainer.hpp"
#include "cynfi/vk/session.hpp"
#include "cynfi/vk/tools/device_helper.hpp"
#include "cynfi/vk/tools/sync_helpers.hpp"
#include "cynnl/core/host_allocator.hpp"
#include "cynnl/vk/inline_eval.hpp"

#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
#include "cynnl/vk/headless_host.hpp"
#endif

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

int32_t gDeviceIndex = -1;   // --device N: StandaloneVkDevice on that index (no validation layers)
bool    gValidation  = false; // --validation (or CYNNL_VK_VALIDATION=1): Khronos validation + sync validation

// Device of the tests: CyNNL's HeadlessHost when available (validation layers, CYNNL_VK_DEVICE
// name filter), otherwise CyNFI's StandaloneVkDevice (queryDeviceRequirements-based).
struct TestDevice {
    // Programs of a library built without embedded SPIR-V; declared first: destroyed last.
    cynfi::vk::ToolSpirv spirv;
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
#endif
    std::unique_ptr<cynfi::vk::StandaloneVkDevice> standalone;
    // Declared after the owners: this copy of the shared context is released first.
    cynfi::vk::VkContext ctx{};
    VkQueue computeQueue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;

    [[nodiscard]] const cynfi::vk::IShaderBinarySource* nfiSource() const noexcept {
        return standalone ? standalone->nfiShaderSource() : spirv.nfi.get();
    }

    // The ExternalVkContext of the device (to create another VkContext on it).
    [[nodiscard]] cynfi::vk::ExternalVkContext externalContext() const {
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
        if (host) {
            auto ext = host->externalContext();
            ext.shaderSource = spirv.cynnl.get();
            return ext;
        }
#endif
        return standalone->externalContext();
    }

    [[nodiscard]] uint32_t validationErrors() const noexcept {
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
        if (host) return host->validationErrorCount();
#endif
        return 0u;
    }
    [[nodiscard]] std::string lastValidationError() const {
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
        if (host) return host->lastValidationError();
#endif
        return {};
    }
};

cynfi::Result<std::unique_ptr<TestDevice>> makeTestDevice() {
    auto out = std::make_unique<TestDevice>();
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
    if (gDeviceIndex < 0) {
        cynnl::vk::HeadlessHostOptions opt{};
        opt.enableValidation = gValidation;
        opt.readEnvironment = true;
        auto h = cynnl::vk::HeadlessHost::create(opt);
        if (!h.ok()) return h.status();
        out->host = std::move(h.value());
        out->ctx = out->host->ctx();
        auto sp = cynfi::vk::loadToolSpirv();
        if (!sp.ok()) return sp.status();
        out->spirv = std::move(sp.value());
        if (out->spirv.cynnl) {
            // cynnl_vk without embedded SPIR-V: the host's context needs CyNNL's programs.
            auto c = cynfi::vk::VkContext::create(out->externalContext());
            if (!c.ok()) return c.status();
            out->ctx = std::move(c.value());
        }
        out->computeQueue = out->host->queue();
        out->commandPool = out->host->commandPool();
        return out;
    }
#endif
    auto d = cynfi::vk::StandaloneVkDevice::create(gDeviceIndex);
    if (!d.ok()) return d.status();
    out->standalone = std::move(d.value());
    out->ctx = out->standalone->ctx;
    out->computeQueue = out->standalone->computeQueue;
    out->commandPool = out->standalone->commandPool;
    return out;
}

// cynfi::trainNfiModel(GPU) creates its own StandaloneVkDevice, and CyNNL's queryDeviceRequirements /
// VkContext::create reload volk's process-wide instance pointers for that instance. The test's
// HeadlessHost still relies on them (vkDestroyDebugUtilsMessengerEXT at teardown, which the other
// instance does not enable): reload them for the host's instance, which is alive. See RAPPORT_CYNNL_0.3.md.
void reloadHostInstancePointers(const TestDevice& dev) {
#ifdef CYNFI_TESTS_HAVE_HEADLESS_HOST
    if (dev.host) volkLoadInstanceOnly(dev.host->instance());
#else
    (void)dev;
#endif
}

void checkNoValidationErrors(const TestDevice& dev) {
    INFO("last validation error: " << dev.lastValidationError());
    CHECK(dev.validationErrors() == 0u);
}

template <typename T>
cynfi::Result<cynfi::vk::GpuBuffer> uploadVecToGpu(const TestDevice& dev,
                                                   std::span<const T> data) {
    const VkDeviceSize bytes = std::max<VkDeviceSize>(64, data.size() * sizeof(T));
    auto devBuf = cynfi::vk::GpuBuffer::create(
        dev.ctx, bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!devBuf.ok()) return devBuf.status();

    auto stg = cynfi::vk::GpuBuffer::create(
        dev.ctx, bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg.ok()) return stg.status();

    if (!data.empty()) {
        if (auto s = stg.value().uploadHost(data.data(), data.size() * sizeof(T)); !s.ok()) return s;
    }
    auto s = cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0, 0, bytes};
        dev.ctx.table().vkCmdCopyBuffer(cmd, stg.value().handle(), devBuf.value().handle(), 1, &cp);
        dev.ctx.barrierTransferToCompute(cmd); // later submissions read it from compute shaders
    });
    if (!s.ok()) return s;
    return std::move(devBuf.value());
}

template <typename T>
cynfi::Result<std::vector<T>> downloadVecFromGpu(const TestDevice& dev,
                                                 cynfi::vk::BufferSlice slice,
                                                 size_t count) {
    const VkDeviceSize bytes = count * sizeof(T);
    auto stg = cynfi::vk::GpuBuffer::create(
        dev.ctx, bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg.ok()) return stg.status();

    auto s = cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        dev.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy cp{slice.offset, 0, bytes};
        dev.ctx.table().vkCmdCopyBuffer(cmd, slice.buffer, stg.value().handle(), 1, &cp);
        dev.ctx.barrierToHost(cmd);
    });
    if (!s.ok()) return s;

    std::vector<T> out(count);
    if (auto dl = stg.value().downloadHost(out.data(), bytes); !dl.ok()) return dl;
    return out;
}

bool sameColors(std::span<const cynfi::Float4> a, std::span<const cynfi::Float4> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(cynfi::Float4)) == 0);
}

double maxAbsColorDiff(std::span<const cynfi::Float4> a, std::span<const cynfi::Float4> b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, static_cast<double>(std::fabs(a[i].r - b[i].r)));
        m = std::max(m, static_cast<double>(std::fabs(a[i].g - b[i].g)));
        m = std::max(m, static_cast<double>(std::fabs(a[i].b - b[i].b)));
    }
    return m;
}

double meanAbsColorDiff(std::span<const cynfi::Float4> a, std::span<const cynfi::Float4> b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += std::fabs(a[i].r - b[i].r) + std::fabs(a[i].g - b[i].g) + std::fabs(a[i].b - b[i].b);
    }
    return s / static_cast<double>(a.size() * 3u);
}

} // namespace

TEST_CASE("Vulkan CPU vs GPU strict parity: HybridFlow, WarpZ, Inline FP16/DP4a/CoopMat/CoopVec, OutputGrad") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();
    std::cout << "[cynfi-tests-vulkan] Device: " << caps.deviceName
              << " | FP16=" << caps.supportsFp16
              << " DP4a=" << caps.supportsDp4a
              << " CoopMat=" << caps.canUseCoopMat16x16x16
              << " (FP16 acc=" << caps.coopMatSupportsFp16Accum << ")"
              << " CoopVec=" << caps.supportsCoopVec
              << " (Opt=" << caps.coopVecSupportsOptimalLayout
              << ", replicated composites=" << caps.supportsReplicatedComposites << ")"
              << " PushDesc=" << caps.supportsPushDescriptor
              << " SubgroupArith=" << caps.supportsSubgroupArithmetic << "\n";

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 128;
    sc.height = 72;
    sc.includeHud = true;

    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    const auto gt05 = cynfi::renderSyntheticScene3D(1.0f, sc);
    const uint32_t W = sc.width, H = sc.height, N = W * H;

    // Create deterministic Balanced MLP network (2x32)
    auto netRes = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 999));
    REQUIRE(netRes.ok());
    auto cpuNet = std::move(netRes.value());

    // CPU reference run
    cynfi::CpuFrameInputs cpuIn{};
    cpuIn.width = W; cpuIn.height = H;
    cpuIn.color0 = f0.color; cpuIn.color1 = f1.color;
    cpuIn.depth0 = f0.depth; cpuIn.depth1 = f1.depth;
    cpuIn.mv0To1 = f0.mvToNext; cpuIn.mv1To0 = f1.mvToPrev;

    cynfi::CpuNfiSessionCreateInfo cpuInfo{};
    cpuInfo.backend = cynfi::Backend::Analytical;
    auto cpuSessRes = cynfi::CpuNfiSession::create(cpuInfo);
    REQUIRE(cpuSessRes.ok());
    auto& cpuSess = cpuSessRes.value();

    std::vector<cynfi::Float4> cpuAnaOut(N);
    REQUIRE(cpuSess.generateFrame(cpuIn, {cynfi::GenerationMode::Interpolation, 0.5f}, cpuAnaOut).ok());

    std::vector<cynfi::Float4> cpuFp32Out(N), cpuDp4aOut(N);
    cynfi::runNeuralBlendCpu(cpuSess.lastWarp(), 0.5f, cynfi::GenerationMode::Interpolation,
                             cpuSess.config().warp, cpuNet, true, cynnl::CpuPrecisionMode::Fp32, cpuFp32Out);
    cynfi::runNeuralBlendCpu(cpuSess.lastWarp(), 0.5f, cynfi::GenerationMode::Interpolation,
                             cpuSess.config().warp, cpuNet, true, cynnl::CpuPrecisionMode::Int8Dp4aEmulated, cpuDp4aOut);

    // Upload inputs to GPU
    auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(bCol0.ok());
    auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(bCol1.ok());
    auto bDep0 = uploadVecToGpu<float>(dev, f0.depth);         REQUIRE(bDep0.ok());
    auto bDep1 = uploadVecToGpu<float>(dev, f1.depth);         REQUIRE(bDep1.ok());
    auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, f0.mvToNext); REQUIRE(bMv01.ok());
    auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, f1.mvToPrev); REQUIRE(bMv10.ok());
    auto bUi   = uploadVecToGpu<cynfi::Float4>(dev, gt05.uiOverlay); REQUIRE(bUi.ok());
    auto bGt   = uploadVecToGpu<cynfi::Float4>(dev, gt05.color); REQUIRE(bGt.ok());

    auto bOutRes = cynfi::vk::GpuBuffer::create(
        dev.ctx, N * sizeof(cynfi::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOutRes.ok());
    auto& bOut = bOutRes.value();

    cynfi::vk::VkNfiSessionCreateInfo vkInfo{};

    vkInfo.shaderSource = dev.nfiSource();
    vkInfo.width = W; vkInfo.height = H;
    vkInfo.backend = cynfi::Backend::Analytical;
    vkInfo.enableTraining = true;
    auto vkSessRes = cynfi::vk::VkNfiSession::create(dev.ctx, vkInfo);
    REQUIRE(vkSessRes.ok());
    auto& vkSess = vkSessRes.value();
    REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess, cynfi::vk::NfiNetworkSlot::Interp, cpuNet).ok());

    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.value().slice();
    vkIn.color1 = bCol1.value().slice();
    vkIn.depth0 = bDep0.value().slice();
    vkIn.depth1 = bDep1.value().slice();
    vkIn.mv0To1 = bMv01.value().slice();
    vkIn.mv1To0 = bMv10.value().slice();

    // Run Analytical on GPU
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        CHECK(vkSess.recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.slice()).ok());
    }).ok());

    // 1. HybridOpticalFlow parity
    auto gpuF01 = downloadVecFromGpu<cynfi::Float2>(dev, vkSess.lastFlow0To1Buffer(), N);
    REQUIRE(gpuF01.ok());
    double flowMeanDiff = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        flowMeanDiff += std::fabs(gpuF01.value()[i].x - cpuSess.lastFlow().flow0To1[i].x) +
                        std::fabs(gpuF01.value()[i].y - cpuSess.lastFlow().flow0To1[i].y);
    }
    flowMeanDiff /= (2.0 * N);
    INFO("HybridOpticalFlow CPU vs GPU mean abs diff = " << flowMeanDiff << " px");
    CHECK(flowMeanDiff < 5e-3);

    // 2. WarpZ parity
    auto gpuW0 = downloadVecFromGpu<cynfi::Float4>(dev, vkSess.lastWarp0Buffer(), N);
    REQUIRE(gpuW0.ok());
    const double warpMeanDiff = meanAbsColorDiff(gpuW0.value(), cpuSess.lastWarp().warp0);
    INFO("WarpZ CPU vs GPU mean abs color diff = " << warpMeanDiff);
    CHECK(warpMeanDiff < 5e-4);

    // 3. Analytical blend parity
    auto gpuAnaOut = downloadVecFromGpu<cynfi::Float4>(dev, bOut.slice(), N);
    REQUIRE(gpuAnaOut.ok());
    const double anaDiff = meanAbsColorDiff(gpuAnaOut.value(), cpuAnaOut);
    INFO("Analytical CPU vs GPU mean abs diff = " << anaDiff);
    CHECK(anaDiff < 5e-4);

    // 4. Inline zero-copy NeuralBlend parity across ALL available GPU backends!
    const std::vector<cynfi::Backend> backends = {
        cynfi::Backend::GpuFp16,
        cynfi::Backend::GpuDp4a,
        cynfi::Backend::GpuCoopMat,
        cynfi::Backend::GpuCoopVec
    };
    const auto inlineCompat = cynnl::vk::queryInlineCompatibility(cpuNet.config(), caps);
    for (auto b : backends) {
        if (b == cynfi::Backend::GpuDp4a && !inlineCompat.dp4a.supported) {
            std::cout << "  Skip [GpuDp4a]: " << inlineCompat.dp4a.reason << "\n";
            continue;
        }
        if (b == cynfi::Backend::GpuCoopMat && !(caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum)) {
            std::cout << "  Skip [GpuCoopMat]: no 16x16x16 FP16-accumulator cooperative matrix\n";
            continue;
        }
        if (b == cynfi::Backend::GpuCoopVec && !inlineCompat.coopVec.supported) {
            std::cout << "  Skip [GpuCoopVec]: " << inlineCompat.coopVec.reason << "\n";
            continue;
        }

        REQUIRE(vkSess.setBackend(b).ok());
        CHECK(vkSess.activeBackend() == b);
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(vkSess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.slice()).ok());
        }).ok());

        auto gpuOut = downloadVecFromGpu<cynfi::Float4>(dev, bOut.slice(), N);
        REQUIRE(gpuOut.ok());
        const auto& ref = (b == cynfi::Backend::GpuDp4a) ? cpuDp4aOut : cpuFp32Out;
        const double meanD = meanAbsColorDiff(gpuOut.value(), ref);
        const double maxD  = maxAbsColorDiff(gpuOut.value(), ref);
        std::cout << "  Parity [" << cynfi::backendName(b) << "]: meanAbsDiff=" << meanD
                  << "  maxAbsDiff=" << maxD << "\n";
        CHECK(meanD < 2e-3);
    }

    // 5. Output gradient (split training) GPU vs CPU parity
    {
        auto bW0Cpu = uploadVecToGpu<cynfi::Float4>(dev, cpuSess.lastWarp().warp0); REQUIRE(bW0Cpu.ok());
        auto bW1Cpu = uploadVecToGpu<cynfi::Float4>(dev, cpuSess.lastWarp().warp1); REQUIRE(bW1Cpu.ok());
        auto bAuxCpu = uploadVecToGpu<cynfi::WarpAuxPixel>(dev, cpuSess.lastWarp().aux); REQUIRE(bAuxCpu.ok());

        cynfi::NfiLossConfig lossCfg{};
        // CPU reference gradient (before the weight update!)
        std::vector<float> cpuFeats(static_cast<size_t>(N) * cynfi::kNfiFeatureDim);
        cynfi::PixelBlendContext dummyCtx{};
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const uint32_t idx = y * W + x;
                cynfi::extractPixelFeaturesAndContext(
                    cpuSess.lastWarp(), x, y, 0.5f, cynfi::GenerationMode::Interpolation,
                    cpuSess.config().warp, lossCfg,
                    std::span<float, cynfi::kNfiFeatureDim>(cpuFeats.data() + idx * cynfi::kNfiFeatureDim, cynfi::kNfiFeatureDim),
                    dummyCtx);
            }
        }
        std::vector<float> cpuLogits(static_cast<size_t>(N) * cynfi::kNfiOutputDim);
        std::vector<float> cpuGrad(static_cast<size_t>(N) * cynfi::kNfiOutputDim);
        cpuNet.infer(cpuFeats, cpuLogits, N, false, cynnl::CpuPrecisionMode::Fp32, 0u);
        const auto cpuLossRes = cynfi::computeNfiOutputGradCpu(
            cpuSess.lastWarp(), cpuLogits, gt05.color, 0.5f, cynfi::GenerationMode::Interpolation,
            cpuSess.config().warp, lossCfg, cpuGrad);

        // GPU train step from the exact same warp; loss read back in the same submission
        // (non-blocking readback API, no extra submit).
        auto lossRb = cynfi::vk::GpuBuffer::create(
            dev.ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        REQUIRE(lossRb.ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(vkSess.recordTrainStepFromWarp(cmd, bW0Cpu.value().slice(), bW1Cpu.value().slice(),
                                                 bAuxCpu.value().slice(), bGt.value().slice(),
                                                 0.5f, cynfi::GenerationMode::Interpolation, lossCfg).ok());
            CHECK(vkSess.recordTrainLossReadback(cmd, lossRb.value().slice(0, sizeof(float))).ok());
        }).ok());
        float rbLoss = -1.0f;
        REQUIRE(lossRb.value().downloadHost(&rbLoss, sizeof(rbLoss)).ok());

        auto gpuLossRes = cynfi::vk::readTrainLossSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess);
        REQUIRE(gpuLossRes.ok());
        CHECK(gpuLossRes.value() == rbLoss);
        auto gpuGrad = downloadVecFromGpu<float>(dev, vkSess.lastTrainOutputGradBuffer(),
                                                 static_cast<size_t>(N) * cynfi::kNfiOutputDim);
        REQUIRE(gpuGrad.ok());

        double gMeanDiff = 0.0, gMeanAbs = 0.0;
        for (size_t i = 0; i < cpuGrad.size(); ++i) {
            gMeanDiff += std::fabs(gpuGrad.value()[i] - cpuGrad[i]);
            gMeanAbs += std::fabs(cpuGrad[i]);
        }
        gMeanDiff /= static_cast<double>(cpuGrad.size());
        gMeanAbs /= static_cast<double>(cpuGrad.size());
        std::cout << "  Parity [NfiOutputGrad]: cpuLoss=" << cpuLossRes.totalLoss
                  << " gpuLoss=" << gpuLossRes.value() << " gradMeanAbsDiff=" << gMeanDiff
                  << " (mean |g| = " << gMeanAbs << ")\n";
        CHECK(std::fabs(gpuLossRes.value() - cpuLossRes.totalLoss) < 5e-3);
        CHECK(gMeanDiff < 2e-2 * std::max(1.0, gMeanAbs));
    }

    // 6. GPU UI Overlay exact zero-error test
    vkIn.uiOverlay = bUi.value().slice();
    REQUIRE(vkSess.setBackend(cynfi::Backend::Auto).ok());
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        CHECK(vkSess.recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.slice()).ok());
    }).ok());
    auto gpuHudOut = downloadVecFromGpu<cynfi::Float4>(dev, bOut.slice(), N);
    REQUIRE(gpuHudOut.ok());
    for (uint32_t i = 0; i < N; ++i) {
        if (gt05.uiOverlay[i].a >= 1.0f) {
            CHECK(gpuHudOut.value()[i].r == gt05.uiOverlay[i].r);
            CHECK(gpuHudOut.value()[i].g == gt05.uiOverlay[i].g);
            CHECK(gpuHudOut.value()[i].b == gt05.uiOverlay[i].b);
        }
    }

    // 7. GPU Scene Cut test
    sc.sceneCutAlt = true;
    const auto fCut = cynfi::renderSyntheticScene3D(1.5f, sc);
    auto bColCut = uploadVecToGpu<cynfi::Float4>(dev, fCut.color); REQUIRE(bColCut.ok());
    auto bMvCut  = uploadVecToGpu<cynfi::Float2>(dev, fCut.mvToPrev); REQUIRE(bMvCut.ok());
    vkIn.color1 = bColCut.value().slice();
    vkIn.mv1To0 = bMvCut.value().slice();
    vkIn.uiOverlay = {};
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        CHECK(vkSess.recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.25f}, bOut.slice()).ok());
    }).ok());
    auto cutStats = cynfi::vk::readSceneCutStatsSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess);
    REQUIRE(cutStats.ok());
    CHECK(cutStats.value().isSceneCut);
    auto cutOut = downloadVecFromGpu<cynfi::Float4>(dev, bOut.slice(), N);
    REQUIRE(cutOut.ok());
    // t=0.25 < 0.5 => exact clean fallback to I0 (zero ghosting!)
    CHECK(maxAbsColorDiff(cutOut.value(), f0.color) == doctest::Approx(0.0).epsilon(1e-6));
    checkNoValidationErrors(dev);
}

namespace {

// CPU / GPU comparison of whole frames: the same inputs through both sessions.
struct ParityCase {
    const char* name;
    float exposure;      // factor applied to both input colours
    cynfi::GenerationMode mode;
    float fraction;
    bool  prevMv;        // extrapolation acceleration
    bool  engineData;    // motion vectors + depth
    int32_t radius;      // OpticalFlowConfig::searchRadiusCoarse
    bool  refineMv;      // OpticalFlowConfig::refineEngineMotionVectors
};

std::vector<cynfi::Float4> scaledColors(std::span<const cynfi::Float4> in, float k) {
    std::vector<cynfi::Float4> out(in.begin(), in.end());
    for (auto& c : out) {
        c.r *= k;
        c.g *= k;
        c.b *= k;
    }
    return out;
}

double meanAbsFlowDiff(std::span<const cynfi::Float2> a, std::span<const cynfi::Float2> b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += static_cast<double>(std::fabs(a[i].x - b[i].x)) + static_cast<double>(std::fabs(a[i].y - b[i].y));
    }
    return s / (2.0 * static_cast<double>(a.size()));
}

} // namespace

TEST_CASE("Vulkan CPU vs GPU parity: exposure, extrapolation, search radius, kept engine vectors") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 128;
    sc.height = 72;
    sc.includeHud = false;
    const uint32_t W = sc.width, H = sc.height, N = W * H;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);

    auto netRes = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 321));
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();

    cynfi::vk::VkNfiSessionCreateInfo vkInfo{};
    vkInfo.shaderSource = dev.nfiSource();
    vkInfo.width = W;
    vkInfo.height = H;
    vkInfo.backend = cynfi::Backend::Analytical;
    auto vkSessRes = cynfi::vk::VkNfiSession::create(dev.ctx, vkInfo);
    REQUIRE(vkSessRes.ok());
    auto& vkSess = vkSessRes.value();
    for (auto slot : {cynfi::vk::NfiNetworkSlot::Interp, cynfi::vk::NfiNetworkSlot::Extrap}) {
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess, slot, net).ok());
    }

    auto bDep0 = uploadVecToGpu<float>(dev, f0.depth);            REQUIRE(bDep0.ok());
    auto bDep1 = uploadVecToGpu<float>(dev, f1.depth);            REQUIRE(bDep1.ok());
    auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, f0.mvToNext); REQUIRE(bMv01.ok());
    auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, f1.mvToPrev); REQUIRE(bMv10.ok());
    auto bPrev = uploadVecToGpu<cynfi::Float2>(dev, f0.mvToPrev); REQUIRE(bPrev.ok());
    auto bOutRes = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOutRes.ok());
    auto& bOut = bOutRes.value();

    constexpr auto kInterp = cynfi::GenerationMode::Interpolation;
    constexpr auto kExtrap = cynfi::GenerationMode::Extrapolation;
    const std::vector<ParityCase> cases = {
        {"interp, exposure x0.05",        0.05f, kInterp, 0.5f,  false, true,  2, true},
        {"interp, exposure x20",          20.0f, kInterp, 0.25f, false, true,  2, true},
        {"interp, search radius 1",       1.0f,  kInterp, 0.5f,  false, true,  1, true},
        {"interp, search radius 3",       1.0f,  kInterp, 0.5f,  false, true,  3, true},
        {"interp, engine vectors kept",   1.0f,  kInterp, 0.75f, false, true,  2, false},
        {"interp, colour only",           1.0f,  kInterp, 0.5f,  false, false, 2, true},
        {"extrap",                        1.0f,  kExtrap, 0.5f,  false, true,  2, true},
        {"extrap, acceleration, x4",      4.0f,  kExtrap, 0.75f, true,  true,  2, true},
        {"extrap, colour only",           1.0f,  kExtrap, 0.25f, false, false, 2, true},
    };
    const std::vector<cynfi::Backend> backends = {cynfi::Backend::Analytical, cynfi::Backend::GpuFp16,
                                                  cynfi::Backend::GpuCoopMat, cynfi::Backend::GpuCoopVec};
    const auto inlineCompat = cynnl::vk::queryInlineCompatibility(net.config(), caps);

    for (const auto& c : cases) {
        CAPTURE(c.name);
        const auto col0 = scaledColors(f0.color, c.exposure);
        const auto col1 = scaledColors(f1.color, c.exposure);

        cynfi::NfiPipelineConfig cfg{};
        cfg.opticalFlow.searchRadiusCoarse = c.radius;
        cfg.opticalFlow.refineEngineMotionVectors = c.refineMv;
        cfg.warp.extrapMaxSafeFlowPx = 1000.0f; // the guardrail would replace the frame by I1

        cynfi::CpuFrameInputs cpuIn{};
        cpuIn.width = W;
        cpuIn.height = H;
        cpuIn.color0 = col0;
        cpuIn.color1 = col1;
        if (c.engineData) {
            cpuIn.depth0 = f0.depth;
            cpuIn.depth1 = f1.depth;
            cpuIn.mv0To1 = f0.mvToNext;
            cpuIn.mv1To0 = f1.mvToPrev;
        }
        if (c.prevMv) cpuIn.mvPrev1To0 = f0.mvToPrev;

        cynfi::CpuNfiSessionCreateInfo cpuInfo{};
        cpuInfo.backend = cynfi::Backend::Analytical;
        cpuInfo.config = cfg;
        auto cpuSessRes = cynfi::CpuNfiSession::create(cpuInfo);
        REQUIRE(cpuSessRes.ok());
        auto& cpuSess = cpuSessRes.value();
        std::vector<cynfi::Float4> cpuAna(N), cpuNeural(N);
        REQUIRE(cpuSess.generateFrame(cpuIn, {c.mode, c.fraction}, cpuAna).ok());
        cynfi::runNeuralBlendCpu(cpuSess.lastWarp(), c.fraction, c.mode, cfg.warp, net, true,
                                 cynnl::CpuPrecisionMode::Fp32, cpuNeural);

        auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, col0); REQUIRE(bCol0.ok());
        auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, col1); REQUIRE(bCol1.ok());
        cynfi::vk::VkFrameInputs vkIn{};
        vkIn.color0 = bCol0.value().slice();
        vkIn.color1 = bCol1.value().slice();
        if (c.engineData) {
            vkIn.depth0 = bDep0.value().slice();
            vkIn.depth1 = bDep1.value().slice();
            vkIn.mv0To1 = bMv01.value().slice();
            vkIn.mv1To0 = bMv10.value().slice();
        }
        if (c.prevMv) vkIn.mvPrev1To0 = bPrev.value().slice();
        REQUIRE(vkSess.setPipelineConfig(cfg).ok());

        for (auto b : backends) {
            if (b == cynfi::Backend::GpuCoopMat && !(caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum)) continue;
            if (b == cynfi::Backend::GpuCoopVec && !inlineCompat.coopVec.supported) continue;
            REQUIRE(vkSess.setBackend(b).ok());
            REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
                CHECK(vkSess.recordGenerateFrame(cmd, vkIn, {c.mode, c.fraction}, bOut.slice()).ok());
            }).ok());
            auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.slice(), N);
            REQUIRE(out.ok());
            const auto& ref = (b == cynfi::Backend::Analytical) ? cpuAna : cpuNeural;
            const double d = meanAbsColorDiff(out.value(), ref) / static_cast<double>(c.exposure);
            std::cout << "  Parity [" << c.name << "] " << cynfi::backendName(b) << ": meanAbsDiff=" << d << "\n";
            CHECK(d < 2e-3);
        }

        // Intermediate results: statistics, flow and the channels the warp packs for the blend.
        auto stats = cynfi::vk::readSceneCutStatsSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess);
        REQUIRE(stats.ok());
        CHECK(stats.value().exposureScale == doctest::Approx(cpuSess.lastFlow().exposureScale).epsilon(1e-3));
        CHECK_FALSE(stats.value().isSceneCut);
        auto gpuF01 = downloadVecFromGpu<cynfi::Float2>(dev, vkSess.lastFlow0To1Buffer(), N);
        auto gpuF10 = downloadVecFromGpu<cynfi::Float2>(dev, vkSess.lastFlow1To0Buffer(), N);
        REQUIRE(gpuF01.ok());
        REQUIRE(gpuF10.ok());
        const double flowDiff = std::max(meanAbsFlowDiff(gpuF01.value(), cpuSess.lastFlow().flow0To1),
                                         meanAbsFlowDiff(gpuF10.value(), cpuSess.lastFlow().flow1To0));
        std::cout << "  Parity [" << c.name << "] flow: meanAbsDiff=" << flowDiff << " px\n";
        CHECK(flowDiff < (c.engineData ? 5e-3 : 2e-2));
        if (!c.refineMv) {
            CHECK(meanAbsFlowDiff(gpuF01.value(), f0.mvToNext) == 0.0);
            CHECK(meanAbsFlowDiff(gpuF10.value(), f1.mvToPrev) == 0.0);
        }

        auto w0 = downloadVecFromGpu<cynfi::Float4>(dev, vkSess.lastWarp0Buffer(), N);
        auto w1 = downloadVecFromGpu<cynfi::Float4>(dev, vkSess.lastWarp1Buffer(), N);
        auto aux = downloadVecFromGpu<cynfi::WarpAuxPixel>(dev, vkSess.lastWarpAuxBuffer(), N);
        REQUIRE(w0.ok());
        REQUIRE(w1.ok());
        REQUIRE(aux.ok());
        uint32_t badPacked = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const auto& a = aux.value()[i];
            const bool v0 = a.valid0 > 0.5f, v1 = a.valid1 > 0.5f;
            const float vis = w0.value()[i].a, depth = w1.value()[i].a;
            bool ok = vis >= 0.0f && vis <= 1.0f && ((depth >= 0.0f) == (v0 || v1));
            if (v0 && !v1) ok = ok && vis == 0.0f && depth == a.depth0;
            if (v1 && !v0) ok = ok && vis == 1.0f && depth == a.depth1;
            if (v0 && v1) ok = ok && (depth == a.depth0 || depth == a.depth1);
            badPacked += ok ? 0u : 1u;
        }
        CHECK(badPacked == 0u);
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan CPU vs GPU parity: holes past the reach of the wide fill") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();

    constexpr uint32_t W = 320, H = 64, N = W * H;
    const auto world = [](float x, float y) { // smooth, never close to black
        const float v = 0.35f + 0.10f * std::sin(x * 0.05f) + 0.08f * std::sin(y * 0.07f + x * 0.011f);
        return cynfi::Float4{v, 0.9f * v, 0.8f * v, 1.0f};
    };
    auto netRes = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 321));
    REQUIRE(netRes.ok());

    cynfi::NfiPipelineConfig cfg{};
    cfg.opticalFlow.refineEngineMotionVectors = false;
    cfg.warp.extrapMaxSafeFlowPx = 100000.0f; // the guardrail would replace the frame by I1
    cfg.sceneCut = {1e9f, 1e9f, 1e9f, 1e9f};  // the pans below cover a large part of a small frame

    cynfi::vk::VkNfiSessionCreateInfo vkInfo{};
    vkInfo.shaderSource = dev.nfiSource();
    vkInfo.width = W;
    vkInfo.height = H;
    vkInfo.backend = cynfi::Backend::Analytical;
    vkInfo.config = cfg;
    auto vkSessRes = cynfi::vk::VkNfiSession::create(dev.ctx, vkInfo);
    REQUIRE(vkSessRes.ok());
    auto& vkSess = vkSessRes.value();
    for (auto slot : {cynfi::vk::NfiNetworkSlot::Interp, cynfi::vk::NfiNetworkSlot::Extrap}) {
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess, slot, netRes.value()).ok());
    }
    auto bOutRes = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOutRes.ok());

    struct HoleCase {
        const char* name;
        cynfi::GenerationMode mode;
        float fraction;
        cynfi::Float2 mv01, mv10;
    };
    const HoleCase cases[] = {
        {"extrap, pan right", cynfi::GenerationMode::Extrapolation, 0.75f, {130.0f, 0.0f}, {-130.0f, 0.0f}},
        {"extrap, pan left and up", cynfi::GenerationMode::Extrapolation, 0.5f, {-150.0f, -9.0f}, {150.0f, 9.0f}},
        // Contradictory vectors: both frames leave the same side empty.
        {"interp, both frames leave", cynfi::GenerationMode::Interpolation, 0.25f, {240.0f, 0.0f}, {80.0f, 0.0f}},
    };
    const auto inlineCompat = cynnl::vk::queryInlineCompatibility(netRes.value().config(), caps);
    for (const auto& c : cases) {
        CAPTURE(c.name);
        std::vector<cynfi::Float4> col0(N), col1(N), cpuAna(N), cpuNeural(N);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                col0[y * W + x] = world(static_cast<float>(x), static_cast<float>(y));
                col1[y * W + x] = world(static_cast<float>(x) - c.mv01.x, static_cast<float>(y) - c.mv01.y);
            }
        }
        const std::vector<cynfi::Float2> mv01(N, c.mv01), mv10(N, c.mv10);
        cynfi::CpuFrameInputs cpuIn{};
        cpuIn.width = W;
        cpuIn.height = H;
        cpuIn.color0 = col0;
        cpuIn.color1 = col1;
        cpuIn.mv0To1 = mv01;
        cpuIn.mv1To0 = mv10;
        cynfi::CpuNfiSessionCreateInfo cpuInfo{};
        cpuInfo.config = cfg;
        auto cpuSess = cynfi::CpuNfiSession::create(cpuInfo);
        REQUIRE(cpuSess.ok());
        REQUIRE(cpuSess.value().generateFrame(cpuIn, {c.mode, c.fraction}, cpuAna).ok());
        cynfi::runNeuralBlendCpu(cpuSess.value().lastWarp(), c.fraction, c.mode, cfg.warp, netRes.value(), true,
                                 cynnl::CpuPrecisionMode::Fp32, cpuNeural);

        auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, col0); REQUIRE(bCol0.ok());
        auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, col1); REQUIRE(bCol1.ok());
        auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, mv01); REQUIRE(bMv01.ok());
        auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, mv10); REQUIRE(bMv10.ok());
        cynfi::vk::VkFrameInputs vkIn{};
        vkIn.color0 = bCol0.value().slice();
        vkIn.color1 = bCol1.value().slice();
        vkIn.mv0To1 = bMv01.value().slice();
        vkIn.mv1To0 = bMv10.value().slice();
        for (auto b : {cynfi::Backend::Analytical, cynfi::Backend::GpuFp16, cynfi::Backend::GpuCoopMat,
                       cynfi::Backend::GpuCoopVec}) {
            if (b == cynfi::Backend::GpuCoopMat && !(caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum)) continue;
            if (b == cynfi::Backend::GpuCoopVec && !inlineCompat.coopVec.supported) continue;
            CAPTURE(cynfi::backendName(b));
            REQUIRE(vkSess.setBackend(b).ok());
            REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
                CHECK(vkSess.recordGenerateFrame(cmd, vkIn, {c.mode, c.fraction}, bOutRes.value().slice()).ok());
            }).ok());
            auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOutRes.value().slice(), N);
            REQUIRE(out.ok());
            const double d = maxAbsColorDiff(out.value(), b == cynfi::Backend::Analytical ? cpuAna : cpuNeural);
            std::cout << "  Parity [" << c.name << "] " << cynfi::backendName(b) << ": maxAbsDiff=" << d << "\n";
            CHECK(d < 5e-3);
            uint32_t black = 0;
            for (const auto& p : out.value()) black += (p.r < 0.05f) ? 1u : 0u;
            CHECK(black == 0u);
        }
        auto aux = downloadVecFromGpu<cynfi::WarpAuxPixel>(dev, vkSess.lastWarpAuxBuffer(), N);
        REQUIRE(aux.ok());
        uint32_t holes = 0;
        for (const auto& a : aux.value()) holes += (a.valid0 < 0.5f && a.valid1 < 0.5f) ? 1u : 0u;
        CHECK(holes > 40u * H); // wider than the 32 px reach
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan streaming frame IDs reuse the luma pyramid without changing the output") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 192;
    sc.height = 108;
    const uint32_t N = sc.width * sc.height;
    struct GpuFrame { cynfi::vk::GpuBuffer color, depth, mvNext, mvPrev; };
    std::vector<GpuFrame> frames;
    for (int i = 0; i < 5; ++i) {
        const auto f = cynfi::renderSyntheticScene3D(0.5f + static_cast<float>(i), sc);
        auto c = uploadVecToGpu<cynfi::Float4>(dev, f.color);    REQUIRE(c.ok());
        auto d = uploadVecToGpu<float>(dev, f.depth);            REQUIRE(d.ok());
        auto n = uploadVecToGpu<cynfi::Float2>(dev, f.mvToNext); REQUIRE(n.ok());
        auto p = uploadVecToGpu<cynfi::Float2>(dev, f.mvToPrev); REQUIRE(p.ok());
        frames.push_back({std::move(c.value()), std::move(d.value()), std::move(n.value()), std::move(p.value())});
    }
    // Pair (i, j) of the sequence; IDs 100 + index when streaming.
    const auto pair = [&](int i, bool withIds) {
        cynfi::vk::VkFrameInputs in{};
        in.color0 = frames[i].color.slice();
        in.color1 = frames[i + 1].color.slice();
        in.depth0 = frames[i].depth.slice();
        in.depth1 = frames[i + 1].depth.slice();
        in.mv0To1 = frames[i].mvNext.slice();
        in.mv1To0 = frames[i + 1].mvPrev.slice();
        if (withIds) {
            in.frameId0 = 100u + static_cast<uint64_t>(i);
            in.frameId1 = 101u + static_cast<uint64_t>(i);
        }
        return in;
    };
    cynfi::vk::VkNfiSessionCreateInfo si{};
    si.shaderSource = dev.nfiSource();
    si.width = sc.width;
    si.height = sc.height;
    si.backend = cynfi::Backend::Analytical;
    auto plain = cynfi::vk::VkNfiSession::create(dev.ctx, si);    REQUIRE(plain.ok());
    auto streamed = cynfi::vk::VkNfiSession::create(dev.ctx, si); REQUIRE(streamed.ok());
    auto bOut = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOut.ok());
    const auto generate = [&](cynfi::vk::VkNfiSession& s, const cynfi::vk::VkFrameInputs& in, float t) {
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(s.recordGenerateFrame(cmd, in, {cynfi::GenerationMode::Interpolation, t}, bOut.value().slice()).ok());
        }).ok());
        auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.value().slice(), N);
        REQUIRE(out.ok());
        return std::move(out.value());
    };
    const auto same = [&](const std::vector<cynfi::Float4>& a, const std::vector<cynfi::Float4>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(cynfi::Float4)) == 0;
    };

    std::vector<cynfi::Float4> ref;
    for (int i = 0; i < 4; ++i) {
        CAPTURE(i);
        ref = generate(plain.value(), pair(i, false), 0.5f);
        CHECK(same(generate(streamed.value(), pair(i, true), 0.5f), ref));
    }
    CHECK(plain.value().pyramidBuildCount() == 8u);
    CHECK(streamed.value().pyramidBuildCount() == 5u); // 2 for the first pair, then 1 per new frame
    // The same pair again (e.g. a second fraction) builds nothing.
    ref = generate(plain.value(), pair(3, false), 0.25f);
    CHECK(same(generate(streamed.value(), pair(3, true), 0.25f), ref));
    CHECK(streamed.value().pyramidBuildCount() == 5u);

    // A recording that fails is discarded, the pyramids it recorded included: nothing is reused after it.
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = dev.commandPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer lost = VK_NULL_HANDLE;
        REQUIRE(dev.ctx.table().vkAllocateCommandBuffers(dev.ctx.device(), &ai, &lost) == VK_SUCCESS);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        REQUIRE(dev.ctx.table().vkBeginCommandBuffer(lost, &bi) == VK_SUCCESS);
        cynfi::vk::BufferSlice tooSmall = bOut.value().slice();
        tooSmall.size = 16;
        CHECK_FALSE(streamed.value().recordGenerateFrame(lost, pair(0, true), {cynfi::GenerationMode::Interpolation, 0.5f},
                                                         tooSmall).ok());
        REQUIRE(dev.ctx.table().vkEndCommandBuffer(lost) == VK_SUCCESS);
        dev.ctx.table().vkFreeCommandBuffers(dev.ctx.device(), dev.commandPool, 1, &lost); // never submitted
    }).ok());
    ref = generate(plain.value(), pair(0, false), 0.5f);
    CHECK(same(generate(streamed.value(), pair(0, true), 0.5f), ref));
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan session working memory per pixel") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    cynfi::vk::VkNfiSessionCreateInfo si{};
    si.shaderSource = dev.nfiSource();
    si.width = 1920;
    si.height = 1080;
    auto sess = cynfi::vk::VkNfiSession::create(dev.ctx, si);
    REQUIRE(sess.ok());
    const double perPixel = static_cast<double>(sess.value().allocatedDeviceMemoryBytes()) / (1920.0 * 1080.0);
    std::cout << "  Session memory: " << perPixel << " bytes per pixel\n";
    // Full resolution: flow 16, photometric weight 8, FB error 8, splat winners 8, warped colours 32,
    // aux 32; pyramids 2. Raw flow and splat keys live in the warped colours' memory.
    CHECK(perPixel < 107.0);
}

TEST_CASE("Vulkan CPU vs GPU parity: extrapolation guardrail") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();
    auto netRes = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Tiny, 5));
    REQUIRE(netRes.ok());

    constexpr uint32_t H = 64;
    struct Case {
        const char* name;
        uint32_t width;
        float pan;          // motion of every pixel...
        uint32_t oddPixels; // ...but the first ones of the frame,
        float oddMotion;    // which move by this much
        bool guard;
    };
    const Case cases[] = {
        {"one corrupt vector", 1920, 4.0f, 1u, 5000.0f, false},
        {"0.5 % of fast pixels", 1920, 4.0f, 1920u * H / 200u, 300.0f, false},
        {"3 % of fast pixels", 1920, 4.0f, 1920u * H * 3u / 100u, 300.0f, true},
        {"150 px at 1920", 1920, 150.0f, 0u, 0.0f, true},
        {"150 px at 3840 (75 px at 1920)", 3840, 150.0f, 0u, 0.0f, false},
        {"100 px at 1280 (150 px at 1920)", 1280, 100.0f, 0u, 0.0f, true},
    };
    for (const auto& c : cases) {
        CAPTURE(std::string(c.name));
        const uint32_t W = c.width, N = W * H;
        std::vector<cynfi::Float4> c0(N), c1(N);
        for (uint32_t i = 0; i < N; ++i) {
            const float x = static_cast<float>(i % W), y = static_cast<float>(i / W);
            const auto l = [&](float u) { return 0.4f + 0.2f * std::sin(u * 0.21f) + 0.1f * std::sin(y * 0.17f + u * 0.05f); };
            c0[i] = {l(x), l(x), l(x), 1.0f};
            c1[i] = {l(x - c.pan), l(x - c.pan), l(x - c.pan), 1.0f};
        }
        std::vector<cynfi::Float2> m01(N, {c.pan, 0.0f}), m10(N, {-c.pan, 0.0f});
        for (uint32_t i = 0; i < c.oddPixels; ++i) m10[i] = {-c.oddMotion, 0.0f};
        cynfi::NfiPipelineConfig cfg{};
        cfg.opticalFlow.refineEngineMotionVectors = false;
        cfg.sceneCut = {1e9f, 1e9f, 1e9f, 1e9f}; // only the guardrail

        cynfi::CpuFrameInputs cpuIn{};
        cpuIn.width = W;
        cpuIn.height = H;
        cpuIn.color0 = c0;
        cpuIn.color1 = c1;
        cpuIn.mv0To1 = m01;
        cpuIn.mv1To0 = m10;
        cynfi::CpuNfiSessionCreateInfo cpuInfo{};
        cpuInfo.config = cfg;
        auto cpuSess = cynfi::CpuNfiSession::create(cpuInfo);
        REQUIRE(cpuSess.ok());
        std::vector<cynfi::Float4> cpuOut(N);
        cynfi::FrameGenerateDiagnostics diag{};
        REQUIRE(cpuSess.value().generateFrame(cpuIn, {cynfi::GenerationMode::Extrapolation, 0.5f}, cpuOut, &diag).ok());
        CHECK(diag.usedExtrapGuardrail == c.guard);

        cynfi::vk::VkNfiSessionCreateInfo vkInfo{};
        vkInfo.shaderSource = dev.nfiSource();
        vkInfo.width = W;
        vkInfo.height = H;
        vkInfo.config = cfg;
        vkInfo.backend = cynfi::Backend::Analytical;
        auto vkSessRes = cynfi::vk::VkNfiSession::create(dev.ctx, vkInfo);
        REQUIRE(vkSessRes.ok());
        auto& vkSess = vkSessRes.value();
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess,
                                             cynfi::vk::NfiNetworkSlot::Extrap, netRes.value()).ok());
        auto b0 = uploadVecToGpu<cynfi::Float4>(dev, c0);      REQUIRE(b0.ok());
        auto b1 = uploadVecToGpu<cynfi::Float4>(dev, c1);      REQUIRE(b1.ok());
        auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, m01); REQUIRE(bMv01.ok());
        auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, m10); REQUIRE(bMv10.ok());
        auto bOut = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        REQUIRE(bOut.ok());
        cynfi::vk::VkFrameInputs in{};
        in.color0 = b0.value().slice();
        in.color1 = b1.value().slice();
        in.mv0To1 = bMv01.value().slice();
        in.mv1To0 = bMv10.value().slice();

        // The CoopMat kernel has its own copy of the check.
        for (auto b : {cynfi::Backend::Analytical, cynfi::Backend::GpuFp16, cynfi::Backend::GpuCoopMat}) {
            if (b == cynfi::Backend::GpuCoopMat && !(caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum)) continue;
            CAPTURE(std::string(cynfi::backendName(b)));
            REQUIRE(vkSess.setBackend(b).ok());
            REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
                CHECK(vkSess.recordGenerateFrame(cmd, in, {cynfi::GenerationMode::Extrapolation, 0.5f}, bOut.value().slice()).ok());
            }).ok());
            auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.value().slice(), N);
            REQUIRE(out.ok());
            CHECK(sameColors(out.value(), c1) == c.guard); // the guardrail shows I1
        }
        auto st = cynfi::vk::readSceneCutStatsSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess);
        REQUIRE(st.ok());
        std::cout << "  Guardrail [" << c.name << "] fast pixels: CPU " << diag.sceneCut.unsafeFlowPixels << " GPU "
                  << st.value().unsafeFlowPixels << ", allowed " << cynfi::extrapMaxUnsafePixels(W, H) << "\n";
        CHECK(st.value().unsafeFlowPixels == diag.sceneCut.unsafeFlowPixels);
        CHECK(st.value().maxFlowMagPx == doctest::Approx(diag.sceneCut.maxFlowMagPx));
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan CPU vs GPU parity: scene-cut statistics with a very bright source") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();

    constexpr uint32_t W = 640, H = 360, N = W * H;
    cynfi::vk::VkNfiSessionCreateInfo vkInfo{};
    vkInfo.shaderSource = dev.nfiSource();
    vkInfo.width = W;
    vkInfo.height = H;
    vkInfo.backend = cynfi::Backend::Analytical;
    auto vkSess = cynfi::vk::VkNfiSession::create(dev.ctx, vkInfo);
    REQUIRE(vkSess.ok());

    const float pan = 4.0f;
    const auto image = [&](float shift, bool otherScene, float sunLuma) {
        std::vector<cynfi::Float4> img(N);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const float u = static_cast<float>(x) - shift, v = static_cast<float>(y);
                float l = otherScene ? (((x / 80u + y / 60u) & 1u) != 0u ? 0.9f : 0.1f)
                                     : 0.35f + 0.10f * std::sin(u * 0.05f) + 0.08f * std::sin(v * 0.07f + u * 0.011f);
                if ((u - 300.0f) * (u - 300.0f) + (v - 100.0f) * (v - 100.0f) < 25.0f) l = sunLuma;
                img[y * W + x] = {l, l, l, 1.0f};
            }
        }
        return img;
    };
    const std::vector<cynfi::Float2> mv01(N, {pan, 0.0f}), mv10(N, {-pan, 0.0f});
    auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, mv01); REQUIRE(bMv01.ok());
    auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, mv10); REQUIRE(bMv10.ok());

    struct Sun { float luma; bool cut; };
    for (const Sun s : {Sun{0.35f, false}, Sun{50000.0f, false}, Sun{50000.0f, true},
                        Sun{std::numeric_limits<float>::infinity(), false}}) {
        CAPTURE(s.luma);
        CAPTURE(s.cut);
        const auto c0 = image(0.0f, false, s.luma), c1 = image(pan, s.cut, s.luma);
        cynfi::LumaPyramid p0{}, p1{};
        cynfi::buildLumaPyramidCpu(c0, W, H, p0);
        cynfi::buildLumaPyramidCpu(c1, W, H, p1);
        const auto cpu = cynfi::detectSceneCutCpu(p0, p1, mv01, mv10, {});
        CHECK(cpu.isSceneCut == s.cut);

        auto b0 = uploadVecToGpu<cynfi::Float4>(dev, c0); REQUIRE(b0.ok());
        auto b1 = uploadVecToGpu<cynfi::Float4>(dev, c1); REQUIRE(b1.ok());
        cynfi::vk::VkFrameInputs in{};
        in.color0 = b0.value().slice();
        in.color1 = b1.value().slice();
        in.mv0To1 = bMv01.value().slice();
        in.mv1To0 = bMv10.value().slice();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(vkSess.value().recordPrepareFlow(cmd, in).ok());
        }).ok());
        auto st = cynfi::vk::readSceneCutStatsSync(dev.ctx, dev.computeQueue, dev.commandPool, vkSess.value());
        REQUIRE(st.ok());
        const auto& gpu = st.value();
        std::cout << "  Scene cut [sun " << s.luma << (s.cut ? ", cut" : ", pan") << "] warpedSad * e: CPU "
                  << cpu.warpedLumaSad * cpu.exposureScale << " GPU " << gpu.warpedLumaSad * gpu.exposureScale << "\n";
        CHECK(gpu.isSceneCut == s.cut);
        CHECK(gpu.exposureScale == doctest::Approx(cpu.exposureScale).epsilon(1e-3));
        CHECK(gpu.meanLuma0 == doctest::Approx(cpu.meanLuma0).epsilon(1e-3));
        CHECK(gpu.meanLuma1 == doctest::Approx(cpu.meanLuma1).epsilon(1e-3));
        CHECK(gpu.rawLumaSad == doctest::Approx(cpu.rawLumaSad).epsilon(1e-3));
        CHECK(gpu.warpedLumaSad == doctest::Approx(cpu.warpedLumaSad).epsilon(1e-3));
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan blend backends match the CPU for every preset and hidden width") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 64;
    sc.height = 48;
    sc.includeHud = false;
    const uint32_t W = sc.width, H = sc.height, N = W * H;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    cynfi::CpuFrameInputs cpuIn{};
    cpuIn.width = W;
    cpuIn.height = H;
    cpuIn.color0 = f0.color;
    cpuIn.color1 = f1.color;
    cynfi::CpuNfiSessionCreateInfo cpuInfo{};
    cpuInfo.backend = cynfi::Backend::Analytical;
    auto cpuSess = cynfi::CpuNfiSession::create(cpuInfo);
    REQUIRE(cpuSess.ok());
    std::vector<cynfi::Float4> ref(N);
    REQUIRE(cpuSess.value().generateFrame(cpuIn, {cynfi::GenerationMode::Interpolation, 0.5f}, ref).ok());

    auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(bCol0.ok());
    auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(bCol1.ok());
    auto bOut = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOut.ok());
    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.value().slice();
    vkIn.color1 = bCol1.value().slice();

    struct Net { const char* name; cynnl::NetworkConfig cfg; };
    // One subcase per network: each compiles its own pipelines (minutes with a cold driver cache), so
    // `-sc=<name>` lets several processes share the work.
    std::vector<Net> nets;
    SUBCASE("Tiny 2x16") {
        nets.push_back({"Tiny 2x16", cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Tiny, 11)});
    }
    SUBCASE("Ultra 3x64") {
        nets.push_back({"Ultra 3x64", cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Ultra, 12)});
    }
    SUBCASE("2x128") {
        nets.push_back({"2x128", cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 13)});
        nets.back().cfg.mlp.hiddenWidth = 128;
    }
    SUBCASE("2x48") {
        nets.push_back({"2x48", cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 14)});
        nets.back().cfg.mlp.hiddenWidth = 48;
    }
    SUBCASE("triangle wave 2x32") {
        // Not an identity encoding: the CoopVec kernel, which has no encoder, must not be selected.
        nets.push_back({"triangle wave 2x32", cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 15)});
        nets.back().cfg.encoding = cynnl::EncodingConfig::makeTriangleWave(cynfi::kNfiFeatureDim, 1u);
    }
    REQUIRE(nets.size() == 1u);

    for (const auto& n : nets) {
        CAPTURE(n.name);
        auto net = cynnl::CpuNetwork::create(n.cfg);
        REQUIRE(net.ok());
        cynfi::runNeuralBlendCpu(cpuSess.value().lastWarp(), 0.5f, cynfi::GenerationMode::Interpolation, {}, net.value(),
                                 true, cynnl::CpuPrecisionMode::Fp32, ref);
        cynfi::vk::VkNfiSessionCreateInfo si{};
        si.shaderSource = dev.nfiSource();
        si.width = W;
        si.height = H;
        auto sess = cynfi::vk::VkNfiSession::create(dev.ctx, si);
        REQUIRE(sess.ok());
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess.value(),
                                             cynfi::vk::NfiNetworkSlot::Interp, net.value()).ok());
        const bool identity = n.cfg.encoding.type == cynnl::EncodingType::Identity;
        const bool coopVec = identity && cynnl::vk::queryInlineCompatibility(n.cfg, caps).coopVec.supported;
        for (auto b : {cynfi::Backend::GpuFp16, cynfi::Backend::GpuCoopVec}) {
            REQUIRE(sess.value().setBackend(b).ok());
            if (b == cynfi::Backend::GpuCoopVec) {
                CHECK((sess.value().activeBackend() == cynfi::Backend::GpuCoopVec) == coopVec);
                if (!identity && sess.value().activeBackend() == cynfi::Backend::GpuCoopMat) continue;
            }
            REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
                CHECK(sess.value().recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f},
                                                       bOut.value().slice()).ok());
            }).ok());
            auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.value().slice(), N);
            REQUIRE(out.ok());
            const double d = meanAbsColorDiff(out.value(), ref);
            std::cout << "  Parity [" << n.name << "] requested " << cynfi::backendName(b) << ", used "
                      << cynfi::backendName(sess.value().activeBackend()) << ": meanAbsDiff=" << d << "\n";
            CHECK(d < 2e-3);
        }
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan GPU End-to-End Validation: Interp X2/X3/X4 & Extrap X2/X3/X4 Neural vs Analytical vs Baseline") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();

    // Train Balanced (2x32) Interpolation & Extrapolation models on GPU
    cynfi::NfiTrainConfig tc{};
    tc.backend = cynfi::TrainBackend::Gpu;
    tc.preset = cynfi::NfiPreset::Balanced;
    tc.trainWidth = 192;
    tc.trainHeight = 108;
    tc.numSequences = 4;
    tc.epochs = 15;
    tc.learningRate = 5e-3f;
    tc.gpuDeviceIndex = gDeviceIndex;
    tc.verbose = false;

    tc.mode = cynfi::GenerationMode::Interpolation;
    auto iTrainRes = cynfi::trainNfiModel(tc);
    reloadHostInstancePointers(dev);
    REQUIRE(iTrainRes.ok());
    auto& [interpNet, iRep] = iTrainRes.value();
    std::cout << std::fixed << std::setprecision(2)
              << "[GPU Train Interp] loss " << iRep.initialLoss << " -> " << iRep.finalLoss
              << " | Global Ana=" << iRep.analyticalEval.psnr << " dB Neural=" << iRep.neuralEval.psnr << " dB"
              << " | Disocc Ana=" << iRep.disoccAnalytical.psnr << " dB Neural=" << iRep.disoccNeural.psnr << " dB"
              << " | Shadow/Ref Ana=" << iRep.shadowAnalytical.psnr << " dB Neural=" << iRep.shadowNeural.psnr << " dB\n";
    CHECK(iRep.finalLoss < iRep.initialLoss);

    tc.mode = cynfi::GenerationMode::Extrapolation;
    auto eTrainRes = cynfi::trainNfiModel(tc);
    reloadHostInstancePointers(dev);
    REQUIRE(eTrainRes.ok());
    auto& [extrapNet, eRep] = eTrainRes.value();
    std::cout << std::fixed << std::setprecision(2)
              << "[GPU Train Extrap] loss " << eRep.initialLoss << " -> " << eRep.finalLoss
              << " | Global Ana=" << eRep.analyticalEval.psnr << " dB Neural=" << eRep.neuralEval.psnr << " dB"
              << " | Disocc Ana=" << eRep.disoccAnalytical.psnr << " dB Neural=" << eRep.disoccNeural.psnr << " dB\n";
    CHECK(eRep.finalLoss < eRep.initialLoss);

    // Evaluate on held-out test frame pair on GPU across X2, X3, X4!
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 256;
    sc.height = 144;
    sc.includeHud = false;
    const uint32_t W = sc.width, H = sc.height, N = W * H;

    const auto f0 = cynfi::renderSyntheticScene3D(0.8f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.8f, sc);

    auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(bCol0.ok());
    auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(bCol1.ok());
    auto bDep0 = uploadVecToGpu<float>(dev, f0.depth);         REQUIRE(bDep0.ok());
    auto bDep1 = uploadVecToGpu<float>(dev, f1.depth);         REQUIRE(bDep1.ok());
    auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, f0.mvToNext); REQUIRE(bMv01.ok());
    auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, f1.mvToPrev); REQUIRE(bMv10.ok());

    auto bOutRes = cynfi::vk::GpuBuffer::create(
        dev.ctx, N * sizeof(cynfi::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOutRes.ok());

    cynfi::vk::VkNfiSessionCreateInfo si{};

    si.shaderSource = dev.nfiSource();
    si.width = W; si.height = H;
    si.backend = cynfi::Backend::Auto;
    auto sessRes = cynfi::vk::VkNfiSession::create(dev.ctx, si);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, cynfi::vk::NfiNetworkSlot::Interp, interpNet).ok());
    REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, cynfi::vk::NfiNetworkSlot::Extrap, extrapNet).ok());

    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.value().slice();
    vkIn.color1 = bCol1.value().slice();
    vkIn.depth0 = bDep0.value().slice();
    vkIn.depth1 = bDep1.value().slice();
    vkIn.mv0To1 = bMv01.value().slice();
    vkIn.mv1To0 = bMv10.value().slice();

    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        CHECK(sess.recordPrepareFlow(cmd, vkIn).ok());
    }).ok());

    // Interpolation X2/X3/X4 validation
    for (float t : {0.25f, 1.0f / 3.0f, 0.5f, 2.0f / 3.0f, 0.75f}) {
        const auto gt = cynfi::renderSyntheticScene3D(0.8f + t, sc);
        const auto disocc = cynfi::computeDisocclusionMask(f0, f1, gt);

        std::vector<cynfi::Float4> lin(N);
        for (uint32_t i = 0; i < N; ++i) {
            lin[i] = {
                (1.0f - t) * f0.color[i].r + t * f1.color[i].r,
                (1.0f - t) * f0.color[i].g + t * f1.color[i].g,
                (1.0f - t) * f0.color[i].b + t * f1.color[i].b,
                1.0f
            };
        }

        REQUIRE(sess.setBackend(cynfi::Backend::Analytical).ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, t}, bOutRes.value().slice()).ok());
        }).ok());
        auto ana = downloadVecFromGpu<cynfi::Float4>(dev, bOutRes.value().slice(), N);
        REQUIRE(ana.ok());

        REQUIRE(sess.setBackend(cynfi::Backend::Auto).ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, t}, bOutRes.value().slice()).ok());
        }).ok());
        auto neu = downloadVecFromGpu<cynfi::Float4>(dev, bOutRes.value().slice(), N);
        REQUIRE(neu.ok());

        const auto mLin = cynfi::computeImageMetrics(lin, gt.color, W, H);
        const auto mAna = cynfi::computeImageMetrics(ana.value(), gt.color, W, H);
        const auto mNeu = cynfi::computeImageMetrics(neu.value(), gt.color, W, H);
        const auto dAna = cynfi::computeImageMetrics(ana.value(), gt.color, W, H, disocc);
        const auto dNeu = cynfi::computeImageMetrics(neu.value(), gt.color, W, H, disocc);
        std::cout << "  [Interp t=" << t << "] Linear=" << mLin.psnr << " dB | Analytical=" << mAna.psnr
                  << " dB (SSIM " << mAna.ssim << ") | CyNFI Neural=" << mNeu.psnr << " dB (SSIM " << mNeu.ssim
                  << ") | Disocc: Ana=" << dAna.psnr << " -> Neural=" << dNeu.psnr << " dB\n";
        CHECK(mNeu.psnr > mLin.psnr + 3.0);
        CHECK(mNeu.psnr >= mAna.psnr - 0.15);
    }

    // Extrapolation X2/X3/X4 validation
    for (float dt : {0.25f, 1.0f / 3.0f, 0.5f, 2.0f / 3.0f, 0.75f}) {
        const auto gt = cynfi::renderSyntheticScene3D(1.8f + dt, sc);

        REQUIRE(sess.setBackend(cynfi::Backend::Analytical).ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Extrapolation, dt}, bOutRes.value().slice()).ok());
        }).ok());
        auto ana = downloadVecFromGpu<cynfi::Float4>(dev, bOutRes.value().slice(), N);
        REQUIRE(ana.ok());

        REQUIRE(sess.setBackend(cynfi::Backend::Auto).ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Extrapolation, dt}, bOutRes.value().slice()).ok());
        }).ok());
        auto neu = downloadVecFromGpu<cynfi::Float4>(dev, bOutRes.value().slice(), N);
        REQUIRE(neu.ok());

        const auto mDup = cynfi::computeImageMetrics(f1.color, gt.color, W, H);
        const auto mAna = cynfi::computeImageMetrics(ana.value(), gt.color, W, H);
        const auto mNeu = cynfi::computeImageMetrics(neu.value(), gt.color, W, H);
        std::cout << "  [Extrap dt=" << dt << "] DupI1=" << mDup.psnr << " dB | Analytical=" << mAna.psnr
                  << " dB (SSIM " << mAna.ssim << ") | CyNFI Neural=" << mNeu.psnr << " dB (SSIM " << mNeu.ssim << ")\n";
        CHECK(mNeu.psnr > mDup.psnr + 2.5);
        CHECK(mNeu.psnr >= mAna.psnr - 0.15);
    }
    checkNoValidationErrors(dev);
}

TEST_CASE("Vulkan session CyNNL 0.3 contract: Status, frames in flight, batched train steps") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 64;
    sc.height = 48;
    sc.includeHud = false;
    const uint32_t W = sc.width, H = sc.height, N = W * H;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    const auto gt = cynfi::renderSyntheticScene3D(1.0f, sc);

    // maxTrainPixels smaller than a frame is refused at creation (was a silent overflow before)
    {
        cynfi::vk::VkNfiSessionCreateInfo bad{};
        bad.shaderSource = dev.nfiSource();
        bad.width = W; bad.height = H;
        bad.enableTraining = true;
        bad.maxTrainPixels = N / 2u;
        auto r = cynfi::vk::VkNfiSession::create(dev.ctx, bad);
        CHECK_FALSE(r.ok());
    }

    // A session without any network blends analytically (Auto and explicit GPU backends alike)
    {
        cynfi::vk::VkNfiSessionCreateInfo ni{};
        ni.shaderSource = dev.nfiSource();
        ni.width = W; ni.height = H;
        ni.backend = cynfi::Backend::GpuCoopVec;
        auto noNet = cynfi::vk::VkNfiSession::create(dev.ctx, ni);
        REQUIRE(noNet.ok());
        CHECK(noNet.value().activeBackend() == cynfi::Backend::Analytical);
        auto c0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(c0.ok());
        auto c1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(c1.ok());
        auto o = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        REQUIRE(o.ok());
        cynfi::vk::VkFrameInputs in{};
        in.color0 = c0.value().slice();
        in.color1 = c1.value().slice();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(noNet.value().recordGenerateFrame(cmd, in, {cynfi::GenerationMode::Extrapolation, 0.5f}, o.value().slice()).ok());
        }).ok());
    }

    auto netRes = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Tiny, 7));
    REQUIRE(netRes.ok());
    auto cpuNet = std::move(netRes.value());

    cynfi::vk::VkNfiSessionCreateInfo si{};

    si.shaderSource = dev.nfiSource();
    si.width = W; si.height = H;
    si.backend = cynfi::Backend::Auto;
    si.enableTraining = true;
    si.maxFramesInFlight = 2;
    auto sessRes = cynfi::vk::VkNfiSession::create(dev.ctx, si);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, cynfi::vk::NfiNetworkSlot::Interp, cpuNet).ok());

    auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(bCol0.ok());
    auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(bCol1.ok());
    auto bGt   = uploadVecToGpu<cynfi::Float4>(dev, gt.color); REQUIRE(bGt.ok());
    auto bOut = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOut.ok());

    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.value().slice();
    vkIn.color1 = bCol1.value().slice();

    // Invalid arguments return an error Status and record nothing
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        cynfi::vk::VkFrameInputs noColor{};
        CHECK_FALSE(sess.recordPrepareFlow(cmd, noColor).ok());
        CHECK_FALSE(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, {}).ok());
        CHECK_FALSE(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, NAN}, bOut.value().slice()).ok());
        CHECK_FALSE(sess.recordTrainStepFromWarp(cmd, {}, {}, {}, {}, 0.5f, cynfi::GenerationMode::Interpolation, {}).ok());
        CHECK_FALSE(sess.recordTrainStepFromWarp(cmd, sess.lastWarp0Buffer(), sess.lastWarp1Buffer(),
                                                 sess.lastWarpAuxBuffer(), bGt.value().slice(), 0.5f,
                                                 cynfi::GenerationMode::Extrapolation, {}).ok()); // no Extrap network
    }).ok());

    // Several frames with explicit frame slots (DescriptorArena + VkNetwork::beginFrame)
    for (uint32_t frame = 0; frame < 4u; ++frame) {
        sess.beginFrame(frame % si.maxFramesInFlight); // previous submission waited: slot is free
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sess.recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.value().slice()).ok());
        }).ok());
    }
    CHECK(sess.activeBackend() != cynfi::Backend::Analytical);

    // Eight train steps + their loss readbacks in ONE submission (no per-step host sync)
    constexpr uint32_t kSteps = 8;
    auto lossRb = cynfi::vk::GpuBuffer::create(dev.ctx, kSteps * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(lossRb.ok());
    cynfi::NfiLossConfig lossCfg{};
    sess.beginFrame(0u);
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        for (uint32_t k = 0; k < kSteps; ++k) {
            CHECK(sess.recordTrainStepFromWarp(cmd, sess.lastWarp0Buffer(), sess.lastWarp1Buffer(),
                                               sess.lastWarpAuxBuffer(), bGt.value().slice(), 0.5f,
                                               cynfi::GenerationMode::Interpolation, lossCfg).ok());
            CHECK(sess.recordTrainLossReadback(cmd, lossRb.value().slice(k * sizeof(float), sizeof(float))).ok());
        }
    }).ok());
    std::vector<float> losses(kSteps);
    REQUIRE(lossRb.value().downloadHost(losses.data(), kSteps * sizeof(float)).ok());
    for (float l : losses) CHECK(std::isfinite(l));
    std::cout << "  [Batched GPU train] loss step 1 = " << losses.front() << " -> step " << kSteps
              << " = " << losses.back() << "\n";
    CHECK(losses.back() < losses.front());

    // Samples smaller than the session, with their own exposure scale: loss and gradient of the CPU
    {
        cynfi::SyntheticSceneConfig small = sc;
        small.width = 40;
        small.height = 30;
        const uint32_t n = small.width * small.height;
        const auto s0 = cynfi::renderSyntheticScene3D(0.5f, small);
        const auto s1 = cynfi::renderSyntheticScene3D(1.5f, small);
        const auto sGt = cynfi::renderSyntheticScene3D(1.0f, small);
        cynfi::CpuFrameInputs in{};
        in.width = small.width;
        in.height = small.height;
        in.color0 = s0.color;
        in.color1 = s1.color;
        in.mv0To1 = s0.mvToNext;
        in.mv1To0 = s1.mvToPrev;
        cynfi::CpuNfiSessionCreateInfo ci{};
        ci.backend = cynfi::Backend::Analytical;
        auto cpuSess = cynfi::CpuNfiSession::create(ci);
        REQUIRE(cpuSess.ok());
        std::vector<cynfi::Float4> tmp(n);
        REQUIRE(cpuSess.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, tmp).ok());
        cynfi::WarpResult warp = cpuSess.value().lastWarp();
        warp.exposureScale = 2.5f; // unlike the one the session measured: the option must win

        REQUIRE(cynfi::vk::downloadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess,
                                               cynfi::vk::NfiNetworkSlot::Interp, cpuNet).ok());
        std::vector<cynfi::PixelBlendContext> ctxs(n);
        std::vector<float> feats(static_cast<size_t>(n) * cynfi::kNfiFeatureDim);
        std::vector<float> logits(static_cast<size_t>(n) * cynfi::kNfiOutputDim), grad(logits.size());
        cynfi::extractFrameBlendContexts(warp, 0.5f, cynfi::GenerationMode::Interpolation, {}, lossCfg, ctxs, feats);
        cpuNet.infer(feats, logits, n, false, cynnl::CpuPrecisionMode::Fp32, 0u);
        const auto cpuLoss = cynfi::computeNfiOutputGradFromContextsCpu(ctxs, small.width, small.height, logits,
                                                                        sGt.color, lossCfg, grad);

        auto w0 = uploadVecToGpu<cynfi::Float4>(dev, warp.warp0);       REQUIRE(w0.ok());
        auto w1 = uploadVecToGpu<cynfi::Float4>(dev, warp.warp1);       REQUIRE(w1.ok());
        auto ax = uploadVecToGpu<cynfi::WarpAuxPixel>(dev, warp.aux);   REQUIRE(ax.ok());
        auto g  = uploadVecToGpu<cynfi::Float4>(dev, sGt.color);        REQUIRE(g.ok());
        const cynfi::vk::NfiTrainStepOptions opt{small.width, small.height, warp.exposureScale};
        sess.beginFrame(1u);
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            auto step = [&](const cynfi::vk::NfiTrainStepOptions& o) {
                return sess.recordTrainStepFromWarp(cmd, w0.value().slice(), w1.value().slice(), ax.value().slice(),
                                                    g.value().slice(), 0.5f, cynfi::GenerationMode::Interpolation,
                                                    lossCfg, o);
            };
            CHECK_FALSE(step({W, H + 1u, 1.0f}).ok()); // more pixels than the session
            CHECK_FALSE(step({W, H, 1.0f}).ok());      // buffers too small for that size
            CHECK_FALSE(step({small.width, small.height, NAN}).ok());
            CHECK(step(opt).ok());
        }).ok());
        auto gpuLoss = cynfi::vk::readTrainLossSync(dev.ctx, dev.computeQueue, dev.commandPool, sess);
        REQUIRE(gpuLoss.ok());
        auto gpuGrad = downloadVecFromGpu<float>(dev, sess.lastTrainOutputGradBuffer(), grad.size());
        REQUIRE(gpuGrad.ok());
        double diff = 0.0, mag = 0.0;
        for (size_t i = 0; i < grad.size(); ++i) {
            diff += static_cast<double>(std::fabs(gpuGrad.value()[i] - grad[i]));
            mag += static_cast<double>(std::fabs(grad[i]));
        }
        std::cout << "  [Smaller train sample] cpuLoss=" << cpuLoss.totalLoss << " gpuLoss=" << gpuLoss.value()
                  << " grad diff / magnitude = " << diff / mag << "\n";
        CHECK(std::fabs(static_cast<double>(gpuLoss.value()) - cpuLoss.totalLoss) < 5e-3);
        CHECK(diff < 2e-2 * mag);
    }

    // Weights trained on the GPU still drive the blend (FP16 path is always live)
    REQUIRE(sess.setBackend(cynfi::Backend::GpuFp16).ok());
    CHECK(sess.activeBackend() == cynfi::Backend::GpuFp16);
    REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        CHECK(sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.value().slice()).ok());
    }).ok());
    auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.value().slice(), N);
    REQUIRE(out.ok());
    for (const auto& c : out.value()) {
        REQUIRE(std::isfinite(c.r));
    }
    checkNoValidationErrors(dev);
}

namespace {

// A host-visible, host-coherent staging buffer the test (the "host") owns and maps.
struct HostStaging {
    const cynfi::vk::VkContext* ctx = nullptr;
    cynfi::vk::GpuBuffer buf;
    void* mapped = nullptr;
    HostStaging() = default;
    HostStaging(const HostStaging&) = delete;
    HostStaging& operator=(const HostStaging&) = delete;
    ~HostStaging() {
        if (mapped != nullptr) ctx->table().vkUnmapMemory(ctx->device(), buf.memory());
    }
    [[nodiscard]] cynfi::vk::StagingRange range() const noexcept { return {buf.slice(), mapped}; }
};

std::unique_ptr<HostStaging> makeHostStaging(const TestDevice& dev, uint64_t bytes, VkBufferUsageFlags usage) {
    auto st = std::make_unique<HostStaging>();
    st->ctx = &dev.ctx;
    auto b = cynfi::vk::GpuBuffer::create(dev.ctx, std::max<uint64_t>(bytes, 16u), usage,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!b.ok()) return nullptr;
    st->buf = std::move(b.value());
    if (dev.ctx.table().vkMapMemory(dev.ctx.device(), st->buf.memory(), st->buf.memoryOffset(), VK_WHOLE_SIZE, 0,
                                    &st->mapped) != VK_SUCCESS) {
        st->mapped = nullptr;
        return nullptr;
    }
    return st;
}

bool sameFloats(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

} // namespace

TEST_CASE("Vulkan host contract: record transfers, frozen weights, forced common path, SPIR-V from files") {
    auto devRes = makeTestDevice();
    INFO("device creation: " << (devRes.ok() ? std::string("ok") : devRes.status().message));
    REQUIRE(devRes.ok());
    auto& dev = *devRes.value();
    using cynfi::vk::NfiNetworkSlot;

    cynfi::SyntheticSceneConfig sc{};
    sc.width = 64;
    sc.height = 48;
    sc.includeHud = false;
    const uint32_t W = sc.width, H = sc.height, N = W * H;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    const auto gt = cynfi::renderSyntheticScene3D(1.0f, sc);

    const auto netCfg = cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 11);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    REQUIRE(netRes.ok());
    const auto cpuNet = std::move(netRes.value());

    auto bCol0 = uploadVecToGpu<cynfi::Float4>(dev, f0.color); REQUIRE(bCol0.ok());
    auto bCol1 = uploadVecToGpu<cynfi::Float4>(dev, f1.color); REQUIRE(bCol1.ok());
    auto bDep0 = uploadVecToGpu<float>(dev, f0.depth);         REQUIRE(bDep0.ok());
    auto bDep1 = uploadVecToGpu<float>(dev, f1.depth);         REQUIRE(bDep1.ok());
    auto bMv01 = uploadVecToGpu<cynfi::Float2>(dev, f0.mvToNext); REQUIRE(bMv01.ok());
    auto bMv10 = uploadVecToGpu<cynfi::Float2>(dev, f1.mvToPrev); REQUIRE(bMv10.ok());
    auto bGt   = uploadVecToGpu<cynfi::Float4>(dev, gt.color);    REQUIRE(bGt.ok());
    auto bOut = cynfi::vk::GpuBuffer::create(dev.ctx, N * sizeof(cynfi::Float4),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(bOut.ok());
    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.value().slice();
    vkIn.color1 = bCol1.value().slice();
    vkIn.depth0 = bDep0.value().slice();
    vkIn.depth1 = bDep1.value().slice();
    vkIn.mv0To1 = bMv01.value().slice();
    vkIn.mv1To0 = bMv10.value().slice();

    auto renderFrame = [&](cynfi::vk::VkNfiSession& sess) -> std::vector<cynfi::Float4> {
        cynfi::Status recSt = cynfi::Status::success();
        const auto st = cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            recSt = sess.recordGenerateFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.value().slice());
        });
        REQUIRE(st.ok());
        REQUIRE(recSt.ok());
        auto out = downloadVecFromGpu<cynfi::Float4>(dev, bOut.value().slice(), N);
        REQUIRE(out.ok());
        return std::move(out.value());
    };
    auto downloadNet = [&](const cynfi::vk::VkNfiSession& sess, NfiNetworkSlot slot) -> cynnl::CpuNetwork {
        auto dst = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 999));
        REQUIRE(dst.ok());
        const uint64_t bytes = sess.downloadStagingBytes(slot);
        REQUIRE(bytes > 0u);
        auto stg = makeHostStaging(dev, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        REQUIRE(stg != nullptr);
        cynfi::Status recSt = cynfi::Status::success();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            recSt = sess.recordDownloadNetwork(cmd, slot, stg->buf.slice());
        }).ok());
        REQUIRE(recSt.ok());
        REQUIRE(sess.applyDownloadNetwork(slot, stg->mapped, bytes, dst.value()).ok());
        return std::move(dst.value());
    };

    // --- 1. Upload recorded into the host's command buffer, staging owned by the host ---------------
    auto infoA = cynfi::vk::VkNfiSessionCreateInfo{};
    infoA.shaderSource = dev.nfiSource();
    infoA.width = W; infoA.height = H;
    infoA.backend = cynfi::Backend::GpuFp16;
    auto sessARes = cynfi::vk::VkNfiSession::create(dev.ctx, infoA);
    REQUIRE(sessARes.ok());
    auto& sessA = sessARes.value();
    CHECK(sessA.uploadStagingBytes(NfiNetworkSlot::Interp) == 0u); // no network yet
    auto stagingBytes = sessA.prepareNetwork(NfiNetworkSlot::Interp, cpuNet.config());
    REQUIRE(stagingBytes.ok());
    CHECK(stagingBytes.value() == sessA.uploadStagingBytes(NfiNetworkSlot::Interp));
    auto upStg = makeHostStaging(dev, stagingBytes.value(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    REQUIRE(upStg != nullptr);
    {
        cynfi::Status recSt = cynfi::Status::success();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            // Too small a staging range is refused and records nothing.
            cynfi::vk::StagingRange tiny{upStg->buf.slice(0, 16), upStg->mapped};
            CHECK_FALSE(sessA.recordUploadNetwork(cmd, NfiNetworkSlot::Interp, cpuNet, tiny).ok());
            recSt = sessA.recordUploadNetwork(cmd, NfiNetworkSlot::Interp, cpuNet, upStg->range());
        }).ok());
        REQUIRE(recSt.ok());
    }
    CHECK(sessA.hasInterpNetwork());
    CHECK(sessA.activeBackend() == cynfi::Backend::GpuFp16);
    const auto frameA = renderFrame(sessA);

    // Same network through the synchronous tool helper: same frame, bit for bit.
    auto infoB = infoA;
    auto sessBRes = cynfi::vk::VkNfiSession::create(dev.ctx, infoB);
    REQUIRE(sessBRes.ok());
    REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sessBRes.value(),
                                         NfiNetworkSlot::Interp, cpuNet).ok());
    CHECK(sameColors(frameA, renderFrame(sessBRes.value())));

    // --- 2. Download recorded + applied after the wait: the exact weights --------------------------
    {
        const auto back = downloadNet(sessA, NfiNetworkSlot::Interp);
        CHECK(sameFloats(back.mlpMasterParams(), cpuNet.mlpMasterParams()));
    }

    // --- 3. Reinitialize to a known state (seed) -------------------------------------------------
    {
        cynfi::Status recSt = cynfi::Status::success();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            recSt = sessA.recordReinitializeNetwork(cmd, NfiNetworkSlot::Interp, upStg->range(), 5u);
        }).ok());
        REQUIRE(recSt.ok());
        auto ref = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 5));
        REQUIRE(ref.ok());
        const auto back = downloadNet(sessA, NfiNetworkSlot::Interp);
        CHECK(sameFloats(back.mlpMasterParams(), ref.value().mlpMasterParams()));
        // ... and back to the trained weights for the next checks.
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sessA,
                                             NfiNetworkSlot::Interp, cpuNet).ok());
        CHECK(sameColors(frameA, renderFrame(sessA)));
    }

    // --- 4. Frozen weights: train steps change nothing, frames repeat exactly ---------------------
    {
        auto infoT = infoA;
        infoT.enableTraining = true;
        infoT.deterministicTraining = true;
        auto sessTRes = cynfi::vk::VkNfiSession::create(dev.ctx, infoT);
        REQUIRE(sessTRes.ok());
        auto& sessT = sessTRes.value();
        // Prepared but not uploaded: no weights to train or to download yet.
        REQUIRE(sessT.prepareNetwork(NfiNetworkSlot::Interp, cpuNet.config()).ok());
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            CHECK(sessT.recordTrainStepFromWarp(cmd, sessT.lastWarp0Buffer(), sessT.lastWarp1Buffer(),
                                                sessT.lastWarpAuxBuffer(), bGt.value().slice(), 0.5f,
                                                cynfi::GenerationMode::Interpolation, {}).code ==
                  cynfi::StatusCode::InvalidArgument);
            auto stg = makeHostStaging(dev, sessT.downloadStagingBytes(NfiNetworkSlot::Interp),
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            REQUIRE(stg != nullptr);
            CHECK(sessT.recordDownloadNetwork(cmd, NfiNetworkSlot::Interp, stg->buf.slice()).code ==
                  cynfi::StatusCode::InvalidArgument);
        }).ok());
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sessT,
                                             NfiNetworkSlot::Interp, cpuNet).ok());
        const auto before = renderFrame(sessT);
        CHECK(sameColors(before, frameA));
        auto trainSteps = [&](uint32_t n) {
            cynfi::Status recSt = cynfi::Status::success();
            REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
                for (uint32_t k = 0; k < n && recSt.ok(); ++k) {
                    recSt = sessT.recordTrainStepFromWarp(cmd, sessT.lastWarp0Buffer(), sessT.lastWarp1Buffer(),
                                                          sessT.lastWarpAuxBuffer(), bGt.value().slice(), 0.5f,
                                                          cynfi::GenerationMode::Interpolation, {});
                }
            }).ok());
            REQUIRE(recSt.ok());
        };
        sessT.setWeightsFrozen(true);
        CHECK(sessT.weightsFrozen());
        trainSteps(3);
        CHECK(sameFloats(downloadNet(sessT, NfiNetworkSlot::Interp).mlpMasterParams(), cpuNet.mlpMasterParams()));
        CHECK(sameColors(renderFrame(sessT), before));
        sessT.setWeightsFrozen(false);
        trainSteps(3);
        CHECK_FALSE(sameFloats(downloadNet(sessT, NfiNetworkSlot::Interp).mlpMasterParams(), cpuNet.mlpMasterParams()));
    }

    // --- 5. Two paths: chosen from what the device enabled, common path forced by the host --------
    {
        auto infoAuto = infoA;
        infoAuto.backend = cynfi::Backend::Auto;
        auto sessAutoRes = cynfi::vk::VkNfiSession::create(dev.ctx, infoAuto);
        REQUIRE(sessAutoRes.ok());
        REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sessAutoRes.value(),
                                             NfiNetworkSlot::Interp, cpuNet).ok());
        const auto autoBackend = sessAutoRes.value().activeBackend(NfiNetworkSlot::Interp);
        const auto frameAuto = renderFrame(sessAutoRes.value());

        auto ext = dev.externalContext();
        ext.disableCooperativeVector = true;
        ext.disableCooperativeMatrix = true;
        auto ctxCommonRes = cynfi::vk::VkContext::create(ext);
        REQUIRE(ctxCommonRes.ok());
        const auto& capsCommon = ctxCommonRes.value().capabilities();
        CHECK_FALSE(capsCommon.supportsCoopVec);
        CHECK_FALSE(capsCommon.canUseCoopMat16x16x16);
        CHECK(capsCommon.coopVecDisabledByHost == dev.ctx.capabilities().supportsCoopVec);

        auto sessCommonRes = cynfi::vk::VkNfiSession::create(ctxCommonRes.value(), infoAuto);
        REQUIRE(sessCommonRes.ok());
        REQUIRE(cynfi::vk::uploadNetworkSync(ctxCommonRes.value(), dev.computeQueue, dev.commandPool,
                                             sessCommonRes.value(), NfiNetworkSlot::Interp, cpuNet).ok());
        const auto commonBackend = sessCommonRes.value().activeBackend(NfiNetworkSlot::Interp);
        CHECK(commonBackend == cynfi::Backend::GpuFp16);
        const auto frameCommon = renderFrame(sessCommonRes.value());
        // The forced common path is the FP16 path, bit for bit.
        CHECK(sameColors(frameCommon, frameA));
        const double diff = meanAbsColorDiff(frameAuto, frameCommon);
        std::cout << "  [Two paths] device path = " << cynfi::backendName(autoBackend)
                  << ", forced common path = " << cynfi::backendName(commonBackend)
                  << ", mean |diff| = " << diff << "\n";
        CHECK(diff < 1e-3);
    }

    // --- 6. SPIR-V given by the host (files written by the build) ----------------------------------
    {
        cynfi::vk::NfiSpirvLibrary lib;
        CHECK_FALSE(lib.add("not_a_cynfi_program", std::span<const uint32_t>{}).ok());
        const std::vector<uint32_t> notSpirv{1u, 2u, 3u, 4u, 5u};
        CHECK_FALSE(lib.add("luma_down4", notSpirv).ok());
        auto n = lib.loadDirectory(CYNFI_TEST_NFI_SPIRV_DIR, true);
        INFO("loadDirectory: " << (n.ok() ? std::string("ok") : n.status().message));
        REQUIRE(n.ok());
        CHECK(n.value() == cynfi::vk::nfiSpirvPrograms().size());
        CHECK(lib.size() == n.value());
        for (const auto& prog : cynfi::vk::nfiSpirvPrograms()) {
            CHECK(cynfi::vk::findNfiSpirvProgram(prog.name) == &prog);
            const auto code = lib.spirv(prog.name);
            REQUIRE(code.size() > 5u);
            // Only the training programs may need subgroup arithmetic: VkNfiSession::create asks for it
            // when training is enabled. OpCapability = 17, GroupNonUniformArithmetic = 63.
            bool subgroupArithmetic = false;
            for (size_t w = 5u; w + 1u < code.size() && (code[w] & 0xFFFFu) == 17u; w += code[w] >> 16u) {
                subgroupArithmetic = subgroupArithmetic || code[w + 1u] == 63u;
            }
            CAPTURE(std::string(prog.name));
            CHECK((!subgroupArithmetic || std::string_view(prog.name).starts_with("train_")));
            if (cynfi::vk::hasEmbeddedNfiSpirv()) {
                CHECK(lib.spirv(prog.name).size() == cynfi::vk::embeddedNfiSpirv(prog.name).size());
            }
        }

        auto infoF = infoA;
        infoF.shaderSource = &lib;
        const auto memBefore = cynnl::hostMemoryStats().allocatedBytes;
        {
            auto sessFRes = cynfi::vk::VkNfiSession::create(dev.ctx, infoF);
            REQUIRE(sessFRes.ok());
            CHECK(cynnl::hostMemoryStats().allocatedBytes > memBefore); // the session lives in host memory
            REQUIRE(cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sessFRes.value(),
                                                 NfiNetworkSlot::Interp, cpuNet).ok());
            CHECK(sameColors(renderFrame(sessFRes.value()), frameA));
        }
        CHECK(cynnl::hostMemoryStats().allocatedBytes == memBefore); // nothing kept after destruction

        if (!cynfi::vk::hasEmbeddedNfiSpirv()) {
            // Without embedded SPIR-V, a source missing a Required program makes create fail.
            cynfi::vk::NfiSpirvLibrary partial;
            REQUIRE(partial.add("luma_down4", lib.spirv("luma_down4")).ok());
            auto infoP = infoA;
            infoP.shaderSource = &partial;
            CHECK_FALSE(cynfi::vk::VkNfiSession::create(dev.ctx, infoP).ok());
        }
    }

    // --- 7. Scene-cut statistics: recorded readback + decode --------------------------------------
    {
        auto stg = makeHostStaging(dev, cynfi::vk::VkNfiSession::kSceneCutStatsBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        REQUIRE(stg != nullptr);
        (void)renderFrame(sessA);
        cynfi::Status recSt = cynfi::Status::success();
        REQUIRE(cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            recSt = sessA.recordSceneCutStatsReadback(cmd, stg->buf.slice());
        }).ok());
        REQUIRE(recSt.ok());
        auto stats = cynfi::vk::VkNfiSession::decodeSceneCutStats(stg->mapped, cynfi::vk::VkNfiSession::kSceneCutStatsBytes);
        REQUIRE(stats.ok());
        CHECK_FALSE(stats.value().isSceneCut);
        CHECK(std::isfinite(stats.value().meanLuma0));
        CHECK_FALSE(cynfi::vk::VkNfiSession::decodeSceneCutStats(stg->mapped, 4u).ok());
    }
    checkNoValidationErrors(dev);
}

int main(int argc, char** argv) {
    // Unbuffered: a crash (fail-fast) must not swallow the log of the test that triggered it.
    std::cout.setf(std::ios::unitbuf);
    std::vector<char*> filtered;
    filtered.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--device" && i + 1 < argc) {
            gDeviceIndex = std::stoi(argv[++i]);
        } else if (std::string(argv[i]) == "--validation") {
            gValidation = true;
        } else {
            filtered.push_back(argv[i]);
        }
    }
    doctest::Context context;
    context.applyCommandLine(static_cast<int>(filtered.size()), filtered.data());
    return context.run();
}
