// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/format.hpp"
#include "cynfi/core/optical_flow.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynfi/train/trainer.hpp"
#include "cynfi/vk/session.hpp"
#include "cynfi/vk/tools/device_helper.hpp"
#include "cynfi/vk/tools/sync_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

// Bench setup steps have no sensible fallback: report the failing step and stop.
template <typename R>
auto valueOrExit(R&& r, const char* what) {
    if (!r.ok()) {
        std::cerr << "[cynfi-bench] " << what << " failed: " << r.status().message << "\n";
        std::exit(1);
    }
    return std::move(r.value());
}

template <typename T>
cynfi::Result<cynfi::vk::GpuBuffer> uploadVec(const cynfi::vk::StandaloneVkDevice& dev,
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
    if (auto s = cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0, 0, bytes};
            dev.ctx.table().vkCmdCopyBuffer(cmd, stg.value().handle(), devBuf.value().handle(), 1, &cp);
            dev.ctx.barrierTransferToCompute(cmd);
        }); !s.ok()) return s;
    return std::move(devBuf.value());
}

template <typename T>
cynfi::Result<std::vector<T>> downloadVec(const cynfi::vk::StandaloneVkDevice& dev,
                                          cynfi::vk::BufferSlice slice,
                                          size_t count) {
    const VkDeviceSize bytes = count * sizeof(T);
    auto stg = cynfi::vk::GpuBuffer::create(
        dev.ctx, bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg.ok()) return stg.status();
    if (auto s = cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{slice.offset, 0, bytes};
            dev.ctx.barrierComputeToTransfer(cmd);
            dev.ctx.table().vkCmdCopyBuffer(cmd, slice.buffer, stg.value().handle(), 1, &cp);
            dev.ctx.barrierToHost(cmd);
        }); !s.ok()) return s;
    std::vector<T> out(count);
    if (auto dl = stg.value().downloadHost(out.data(), bytes); !dl.ok()) return dl;
    return out;
}

struct StageTimingsMs {
    double flowMs  = 0.0;
    double warpMs  = 0.0;
    double blendMs = 0.0;
    double uiMs    = 0.0;
    double totalX2() const noexcept { return flowMs + warpMs + blendMs + uiMs; }
    double perGenX3() const noexcept { return flowMs * 0.5 + warpMs + blendMs + uiMs; }
    double perGenX4() const noexcept { return flowMs / 3.0 + warpMs + blendMs + uiMs; }
};

StageTimingsMs measureTimings(const cynfi::vk::StandaloneVkDevice& dev,
                              cynfi::vk::VkNfiSession& sess,
                              const cynfi::vk::VkFrameInputs& in,
                              cynfi::vk::BufferSlice outBuf,
                              cynfi::GenerationMode mode,
                              uint32_t warmupIters,
                              uint32_t benchIters) {
    auto profRes = cynfi::vk::VkTimestampProfiler::create(dev.ctx, 16);
    if (!profRes.ok()) {
        std::cerr << "[cynfi-bench] GPU timestamps unavailable: " << profRes.status().message << "\n";
        return {};
    }
    auto& prof = profRes.value();
    cynfi::vk::VkStageTimestampSlots ts{&prof, 0u};

    for (uint32_t i = 0; i < warmupIters; ++i) {
        (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            prof.reset(cmd, 8u);
            if (auto st = sess.recordGenerateFrame(cmd, in, {mode, 0.5f}, outBuf, &ts); !st.ok()) {
                std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
            }
        });
    }

    std::vector<double> tFlow, tWarp, tBlend, tUi;
    tFlow.reserve(benchIters);
    tWarp.reserve(benchIters);
    tBlend.reserve(benchIters);
    tUi.reserve(benchIters);

    for (uint32_t i = 0; i < benchIters; ++i) {
        (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            prof.reset(cmd, 8u);
            if (auto st = sess.recordGenerateFrame(cmd, in, {mode, 0.5f}, outBuf, &ts); !st.ok()) {
                std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
            }
        });
        auto ticks = prof.readResults(8u);
        if (ticks.ok()) {
            const auto& q = ticks.value();
            tFlow.push_back(prof.ticksToMs(q[0], q[1]));
            tWarp.push_back(prof.ticksToMs(q[2], q[3]));
            tBlend.push_back(prof.ticksToMs(q[4], q[5]));
            tUi.push_back(prof.ticksToMs(q[6], q[7]));
        }
    }

    auto median = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    return {median(tFlow), median(tWarp), median(tBlend), median(tUi)};
}

// Median time of recordPrepareFlow over a stream of frames, with or without frame IDs. The stream goes
// back and forth between the two frames of `in`, every new image with its own ID.
double measureStreamedFlowMs(const cynfi::vk::StandaloneVkDevice& dev, cynfi::vk::VkNfiSession& sess,
                             const cynfi::vk::VkFrameInputs& in, bool withIds, uint32_t iters) {
    auto prof = cynfi::vk::VkTimestampProfiler::create(dev.ctx, 2);
    if (!prof.ok()) return 0.0;
    const cynfi::vk::VkStageTimestampSlots ts{&prof.value(), 0u};
    cynfi::vk::VkFrameInputs back = in;
    std::swap(back.color0, back.color1);
    std::swap(back.depth0, back.depth1);
    std::swap(back.mv0To1, back.mv1To0);
    std::vector<double> ms;
    for (uint32_t i = 0; i < iters + 4u; ++i) {
        cynfi::vk::VkFrameInputs pair = (i % 2u == 0u) ? in : back;
        pair.frameId0 = withIds ? 1000u + i : 0u;
        pair.frameId1 = withIds ? 1001u + i : 0u;
        (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            prof.value().reset(cmd, 2u);
            if (auto st = sess.recordPrepareFlow(cmd, pair, &ts); !st.ok()) {
                std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
            }
        });
        const auto ticks = prof.value().readResults(2u);
        if (ticks.ok() && i >= 4u) ms.push_back(prof.value().ticksToMs(ticks.value()[0], ticks.value()[1]));
    }
    std::sort(ms.begin(), ms.end());
    return ms.empty() ? 0.0 : ms[ms.size() / 2];
}

void dumpComparisonImages(const cynfi::vk::StandaloneVkDevice& dev,
                          const std::filesystem::path& dumpDir,
                          const cynfi::NfiModelPackage& pkg) {
    std::cout << "\n=== Exporting comparative .ppm images to " << dumpDir.string() << " ===\n";
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 640;
    sc.height = 360;
    sc.includeHud = true;
    const uint32_t W = sc.width, H = sc.height, N = W * H;

    const auto f0       = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1       = cynfi::renderSyntheticScene3D(1.5f, sc);
    const auto gt025    = cynfi::renderSyntheticScene3D(0.75f, sc);
    const auto gt05     = cynfi::renderSyntheticScene3D(1.0f, sc);
    const auto gt075    = cynfi::renderSyntheticScene3D(1.25f, sc);
    const auto gtExtrap = cynfi::renderSyntheticScene3D(2.0f, sc);

    auto bCol0 = valueOrExit(uploadVec<cynfi::Float4>(dev, f0.color), "bCol0");
    auto bCol1 = valueOrExit(uploadVec<cynfi::Float4>(dev, f1.color), "bCol1");
    auto bDep0 = valueOrExit(uploadVec<float>(dev, f0.depth), "bDep0");
    auto bDep1 = valueOrExit(uploadVec<float>(dev, f1.depth), "bDep1");
    auto bMv01 = valueOrExit(uploadVec<cynfi::Float2>(dev, f0.mvToNext), "bMv01");
    auto bMv10 = valueOrExit(uploadVec<cynfi::Float2>(dev, f1.mvToPrev), "bMv10");
    auto bUi   = valueOrExit(uploadVec<cynfi::Float4>(dev, gt05.uiOverlay), "bUi");

    auto bOut = valueOrExit(cynfi::vk::GpuBuffer::create(
        dev.ctx, N * sizeof(cynfi::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "bOut");

    cynfi::vk::VkNfiSessionCreateInfo si{};
    si.shaderSource = dev.nfiShaderSource();
    si.width = W; si.height = H;
    si.config = pkg.config;
    si.backend = cynfi::Backend::Auto;
    auto sess = valueOrExit(cynfi::vk::VkNfiSession::create(dev.ctx, si), "sess");
    (void)cynfi::vk::uploadModelPackageSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, pkg);

    cynfi::vk::VkFrameInputs vkIn{};
    vkIn.color0 = bCol0.slice(); vkIn.color1 = bCol1.slice();
    vkIn.depth0 = bDep0.slice(); vkIn.depth1 = bDep1.slice();
    vkIn.mv0To1 = bMv01.slice(); vkIn.mv1To0 = bMv10.slice();
    vkIn.uiOverlay = bUi.slice();

    (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        if (auto st = sess.recordPrepareFlow(cmd, vkIn); !st.ok()) {
            std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
        }
    });

    auto synthAndSave = [&](cynfi::Backend b, cynfi::GenerationMode m, float frac, const char* filename,
                            const cynfi::SyntheticFrameData& gt) {
        (void)sess.setBackend(b);
        (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            if (auto st = sess.recordSynthesizeFrame(cmd, vkIn, {m, frac}, bOut.slice()); !st.ok()) {
                std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
            }
        });
        auto img = valueOrExit(downloadVec<cynfi::Float4>(dev, bOut.slice(), N), "img");
        (void)cynfi::writePpm(dumpDir / filename, img, W, H);

        // Compute metrics against GT+HUD
        auto gtHud = gt.color;
        cynfi::compositeUiCpu(gtHud, gt.uiOverlay, W, H, false);
        const auto met = cynfi::computeImageMetrics(img, gtHud, W, H);
        std::cout << "  Wrote " << std::setw(26) << std::left << filename
                  << "  PSNR=" << std::fixed << std::setprecision(2) << met.psnr
                  << " dB  SSIM=" << std::setprecision(4) << met.ssim << "\n";
    };

    // GT t=0.5 & GT Extrap (+HUD)
    {
        auto gt05Hud = gt05.color;
        cynfi::compositeUiCpu(gt05Hud, gt05.uiOverlay, W, H, false);
        (void)cynfi::writePpm(dumpDir / "gt_t05.ppm", gt05Hud, W, H);

        auto gtExHud = gtExtrap.color;
        cynfi::compositeUiCpu(gtExHud, gtExtrap.uiOverlay, W, H, false);
        (void)cynfi::writePpm(dumpDir / "gt_extrap.ppm", gtExHud, W, H);

        // Linear blend baseline
        std::vector<cynfi::Float4> lin(N);
        for (uint32_t i = 0; i < N; ++i) {
            lin[i] = {
                0.5f * (f0.color[i].r + f1.color[i].r),
                0.5f * (f0.color[i].g + f1.color[i].g),
                0.5f * (f0.color[i].b + f1.color[i].b),
                1.0f
            };
        }
        cynfi::compositeUiCpu(lin, gt05.uiOverlay, W, H, false);
        (void)cynfi::writePpm(dumpDir / "linear_blend.ppm", lin, W, H);
        const auto mLin = cynfi::computeImageMetrics(lin, gt05Hud, W, H);
        std::cout << "  Wrote " << std::setw(26) << std::left << "linear_blend.ppm"
                  << "  PSNR=" << std::fixed << std::setprecision(2) << mLin.psnr
                  << " dB  SSIM=" << std::setprecision(4) << mLin.ssim << "\n";
    }

    synthAndSave(cynfi::Backend::Analytical, cynfi::GenerationMode::Interpolation, 0.5f,  "analytical_interp.ppm", gt05);
    synthAndSave(cynfi::Backend::Auto,       cynfi::GenerationMode::Interpolation, 0.5f,  "cynfi_interp_x2.ppm", gt05);
    synthAndSave(cynfi::Backend::Auto,       cynfi::GenerationMode::Interpolation, 0.25f, "cynfi_interp_x4_t025.ppm", gt025);
    synthAndSave(cynfi::Backend::Auto,       cynfi::GenerationMode::Interpolation, 0.75f, "cynfi_interp_x4_t075.ppm", gt075);
    synthAndSave(cynfi::Backend::Auto,       cynfi::GenerationMode::Extrapolation, 0.5f,  "cynfi_extrap_x2.ppm", gtExtrap);

    // Export flow visualization & disocclusion mask
    {
        auto flow01 = valueOrExit(downloadVec<cynfi::Float2>(dev, sess.lastFlow0To1Buffer(), N), "flow01");
        std::vector<cynfi::Float4> flowViz;
        cynfi::visualizeFlowToRgba(flow01, W, H, 25.0f, flowViz);
        (void)cynfi::writePpm(dumpDir / "flow_viz.ppm", flowViz, W, H);

        // Run Interp t=0.5 warp to inspect disocclusion/hole mask directly from WarpAuxPixel
        (void)cynfi::vk::submitOneShot(dev.ctx, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            if (auto st = sess.recordSynthesizeFrame(cmd, vkIn, {cynfi::GenerationMode::Interpolation, 0.5f}, bOut.slice()); !st.ok()) {
                std::cerr << "[cynfi-bench] record failed: " << st.message << "\n";
            }
        });
        auto aux = valueOrExit(downloadVec<cynfi::WarpAuxPixel>(dev, sess.lastWarpAuxBuffer(), N), "aux");
        std::vector<cynfi::Float4> maskImg(N);
        for (uint32_t i = 0; i < N; ++i) {
            const bool v0 = (aux[i].valid0 > 0.5f);
            const bool v1 = (aux[i].valid1 > 0.5f);
            if (!v0 && !v1)       maskImg[i] = {1.0f, 0.1f, 0.1f, 1.0f}; // Red: true hole
            else if (v0 && !v1)   maskImg[i] = {0.1f, 0.85f, 0.2f, 1.0f}; // Green: I0-only disocclusion
            else if (!v0 && v1)   maskImg[i] = {0.15f, 0.45f, 1.0f, 1.0f}; // Blue: I1-only disocclusion
            else                  maskImg[i] = {0.12f, 0.12f, 0.14f, 1.0f}; // Dark gray: both valid
        }
        (void)cynfi::writePpm(dumpDir / "disocclusion_mask.ppm", maskImg, W, H);
        std::cout << "  Wrote flow_viz.ppm and disocclusion_mask.ppm\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    int32_t deviceIndex = -1;
    uint32_t iters = 15;
    std::filesystem::path dumpDir;
    std::filesystem::path modelPath;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) deviceIndex = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--dump-images" && i + 1 < argc) dumpDir = argv[++i];
        else if (arg == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: cynfi-bench [--device <idx>] [--iters <N>] [--model <file.cynfi>] [--dump-images <dir>]\n";
            return 0;
        }
    }

    auto devRes = cynfi::vk::StandaloneVkDevice::create(deviceIndex);
    if (!devRes.ok()) {
        std::cerr << "Vulkan init failed: " << devRes.status().message << "\n";
        return 1;
    }
    auto& dev = *devRes.value();
    const auto& caps = dev.ctx.capabilities();

    std::cout << "=====================================================================================\n"
              << " CyNFI Vulkan 1.3 Benchmark (CyNNL 0.3 Inline Zero-Copy)\n"
              << " GPU: " << caps.deviceName
              << " | CoopVec=" << caps.supportsCoopVec << " (Opt=" << caps.coopVecSupportsOptimalLayout << ")"
              << " | CoopMat=" << caps.canUseCoopMat16x16x16
              << " | DP4a=" << caps.supportsDp4a
              << " | FP16=" << caps.supportsFp16 << "\n"
              << "=====================================================================================\n";

    // Build preset networks (or load trained model for Balanced / PPM dumps)
    cynfi::NfiModelPackage dumpPkg{};
    if (!modelPath.empty()) {
        auto mRes = cynfi::loadCynfiFile(modelPath);
        if (!mRes.ok()) {
            std::cerr << "Failed loading model " << modelPath << ": " << mRes.status().message << "\n";
            return 1;
        }
        dumpPkg = std::move(mRes.value());
    }

    struct Resolution { const char* label; uint32_t w, h; };
    const std::array<Resolution, 2> resolutions = {{
        {"1080p", 1920, 1080},
        {"1440p", 2560, 1440}
    }};

    std::vector<cynfi::Backend> backends = {
        cynfi::Backend::Analytical,
        cynfi::Backend::GpuFp16
    };
    if (caps.supportsDp4a) backends.push_back(cynfi::Backend::GpuDp4a);
    if (caps.canUseCoopMat16x16x16) backends.push_back(cynfi::Backend::GpuCoopMat);
    if (caps.supportsCoopVec) backends.push_back(cynfi::Backend::GpuCoopVec);

    const std::array<cynfi::NfiPreset, 3> presets = {
        cynfi::NfiPreset::Tiny,
        cynfi::NfiPreset::Balanced,
        cynfi::NfiPreset::Ultra
    };

    auto sampleBilin4 = [](const std::vector<cynfi::Float4>& img, uint32_t sw, uint32_t sh, float fx, float fy) -> cynfi::Float4 {
        const float cx = std::clamp(fx, 0.0f, static_cast<float>(sw - 1u));
        const float cy = std::clamp(fy, 0.0f, static_cast<float>(sh - 1u));
        const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
        const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
        const uint32_t x1 = std::min(x0 + 1u, sw - 1u);
        const uint32_t y1 = std::min(y0 + 1u, sh - 1u);
        const float wx = cx - static_cast<float>(x0);
        const float wy = cy - static_cast<float>(y0);
        const auto& c00 = img[y0 * sw + x0];
        const auto& c10 = img[y0 * sw + x1];
        const auto& c01 = img[y1 * sw + x0];
        const auto& c11 = img[y1 * sw + x1];
        const float w00 = (1.0f - wx) * (1.0f - wy);
        const float w10 = wx * (1.0f - wy);
        const float w01 = (1.0f - wx) * wy;
        const float w11 = wx * wy;
        return {
            w00 * c00.r + w10 * c10.r + w01 * c01.r + w11 * c11.r,
            w00 * c00.g + w10 * c10.g + w01 * c01.g + w11 * c11.g,
            w00 * c00.b + w10 * c10.b + w01 * c01.b + w11 * c11.b,
            1.0f
        };
    };

    for (const auto& res : resolutions) {
        std::cout << "\n--- Resolution: " << res.label << " (" << res.w << "x" << res.h << ") ---\n";
        std::cout << std::left
                  << std::setw(8)  << "Mode"
                  << std::setw(10) << "Preset"
                  << std::setw(12) << "Backend"
                  << std::right
                  << std::setw(9)  << "Flow(ms)"
                  << std::setw(9)  << "Warp(ms)"
                  << std::setw(10) << "Blend(ms)"
                  << std::setw(8)  << "UI(ms)"
                  << std::setw(10) << "X2(ms/f)"
                  << std::setw(10) << "X3(ms/f)"
                  << std::setw(10) << "X4(ms/f)" << "\n";
        std::cout << std::string(96, '-') << "\n";

        // Generate a realistic scene at 1/2 res and smoothly upsample colors so photometry is realistic (no 4x4 blockiness)
        cynfi::SyntheticSceneConfig sc{};
        sc.width = res.w / 2u;
        sc.height = res.h / 2u;
        sc.includeHud = true;
        const auto f0s = cynfi::renderSyntheticScene3D(0.5f, sc);
        const auto f1s = cynfi::renderSyntheticScene3D(1.5f, sc);

        const size_t N = static_cast<size_t>(res.w) * res.h;
        std::vector<cynfi::Float4> c0(N), c1(N), ui(N);
        std::vector<float> d0(N), d1(N);
        std::vector<cynfi::Float2> mv01(N), mv10(N);
        for (uint32_t y = 0; y < res.h; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
            const uint32_t sy = std::min(y / 2u, sc.height - 1u);
            for (uint32_t x = 0; x < res.w; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
                const uint32_t sx = std::min(x / 2u, sc.width - 1u);
                const size_t dst = static_cast<size_t>(y) * res.w + x;
                const size_t src = static_cast<size_t>(sy) * sc.width + sx;
                c0[dst] = sampleBilin4(f0s.color, sc.width, sc.height, fx, fy);
                c1[dst] = sampleBilin4(f1s.color, sc.width, sc.height, fx, fy);
                d0[dst] = f0s.depth[src];
                d1[dst] = f1s.depth[src];
                mv01[dst] = {f0s.mvToNext[src].x * 2.0f, f0s.mvToNext[src].y * 2.0f};
                mv10[dst] = {f1s.mvToPrev[src].x * 2.0f, f1s.mvToPrev[src].y * 2.0f};
                ui[dst] = f0s.uiOverlay[src];
            }
        }

        auto bCol0 = valueOrExit(uploadVec<cynfi::Float4>(dev, c0), "bCol0");
        auto bCol1 = valueOrExit(uploadVec<cynfi::Float4>(dev, c1), "bCol1");
        auto bDep0 = valueOrExit(uploadVec<float>(dev, d0), "bDep0");
        auto bDep1 = valueOrExit(uploadVec<float>(dev, d1), "bDep1");
        auto bMv01 = valueOrExit(uploadVec<cynfi::Float2>(dev, mv01), "bMv01");
        auto bMv10 = valueOrExit(uploadVec<cynfi::Float2>(dev, mv10), "bMv10");
        auto bUi   = valueOrExit(uploadVec<cynfi::Float4>(dev, ui), "bUi");
        auto bOut  = valueOrExit(cynfi::vk::GpuBuffer::create(
            dev.ctx, N * sizeof(cynfi::Float4),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "bOut");

        cynfi::vk::VkFrameInputs vkIn{};
        vkIn.color0 = bCol0.slice(); vkIn.color1 = bCol1.slice();
        vkIn.depth0 = bDep0.slice(); vkIn.depth1 = bDep1.slice();
        vkIn.mv0To1 = bMv01.slice(); vkIn.mv1To0 = bMv10.slice();
        vkIn.uiOverlay = bUi.slice();

        cynfi::vk::VkNfiSessionCreateInfo si{};
        si.shaderSource = dev.nfiShaderSource();
        si.width = res.w; si.height = res.h;
        si.enableTraining = false;
        si.config.warp.extrapMaxSafeFlowPx = 320.0f; // Scale guardrail cleanly for 1080p/1440p benchmarks
        auto sess = valueOrExit(cynfi::vk::VkNfiSession::create(dev.ctx, si), "sess");

        std::cout << "Streamed flow (ms): " << std::fixed << std::setprecision(3)
                  << measureStreamedFlowMs(dev, sess, vkIn, false, 4u * iters) << " without frame IDs, "
                  << measureStreamedFlowMs(dev, sess, vkIn, true, 4u * iters) << " with frame IDs\n";
        std::cout << "Session memory: " << std::setprecision(1)
                  << static_cast<double>(sess.allocatedDeviceMemoryBytes()) / static_cast<double>(N)
                  << " bytes per pixel\n" << std::flush;

        const bool isFastGpu = (caps.supportsCoopVec || caps.deviceName.find("RTX") != std::string::npos);

        for (auto mode : {cynfi::GenerationMode::Interpolation, cynfi::GenerationMode::Extrapolation}) {
            (void)sess.setBackend(cynfi::Backend::Analytical);
            const auto tAna = measureTimings(dev, sess, vkIn, bOut.slice(), mode, 2, iters);
            std::cout << std::left
                      << std::setw(8)  << cynfi::modeName(mode)
                      << std::setw(10) << "-"
                      << std::setw(12) << "Analytical"
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(9)  << tAna.flowMs
                      << std::setw(9)  << tAna.warpMs
                      << std::setw(10) << tAna.blendMs
                      << std::setw(8)  << tAna.uiMs
                      << std::setw(10) << tAna.totalX2()
                      << std::setw(10) << tAna.perGenX3()
                      << std::setw(10) << tAna.perGenX4() << "\n" << std::flush;

            for (auto preset : presets) {
                auto net = valueOrExit(cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(preset, 42)), "net");
                if (mode == cynfi::GenerationMode::Interpolation) {
                    (void)cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, cynfi::vk::NfiNetworkSlot::Interp, net);
                } else {
                    (void)cynfi::vk::uploadNetworkSync(dev.ctx, dev.computeQueue, dev.commandPool, sess, cynfi::vk::NfiNetworkSlot::Extrap, net);
                }

                for (auto b : backends) {
                    if (b == cynfi::Backend::Analytical) continue;
                    // On integrated GPUs, skip scalar GpuFp16 Ultra (can exceed Windows 2s TDR timeout)
                    const bool isHeavyRow = (preset == cynfi::NfiPreset::Ultra && b == cynfi::Backend::GpuFp16);
                    if (!isFastGpu && isHeavyRow) {
                        std::cout << std::left
                                  << std::setw(8)  << cynfi::modeName(mode)
                                  << std::setw(10) << cynfi::presetName(preset)
                                  << std::setw(12) << cynfi::backendName(b)
                                  << "   (skipped on iGPU: scalar FP16 Ultra exceeds 2s TDR)\n" << std::flush;
                        continue;
                    }
                    const uint32_t wIters = !isFastGpu ? 1u : 2u;
                    const uint32_t bIters = !isFastGpu ? std::min(iters, 3u)
                                                       : (isHeavyRow ? std::min(iters, 5u) : iters);
                    (void)sess.setBackend(b);
                    const auto tm = measureTimings(dev, sess, vkIn, bOut.slice(), mode, wIters, bIters);
                    std::cout << std::left
                              << std::setw(8)  << cynfi::modeName(mode)
                              << std::setw(10) << cynfi::presetName(preset)
                              << std::setw(12) << cynfi::backendName(b)
                              << std::right << std::fixed << std::setprecision(3)
                              << std::setw(9)  << tm.flowMs
                              << std::setw(9)  << tm.warpMs
                              << std::setw(10) << tm.blendMs
                              << std::setw(8)  << tm.uiMs
                              << std::setw(10) << tm.totalX2()
                              << std::setw(10) << tm.perGenX3()
                              << std::setw(10) << tm.perGenX4() << "\n" << std::flush;
                }
            }
        }
    }

    if (!dumpDir.empty()) {
        if (!dumpPkg.interpNetwork.has_value() || !dumpPkg.extrapNetwork.has_value()) {
            std::cout << "\n[cynfi-bench] No --model provided; quickly training Balanced GPU Interp + Extrap for PPM dumps...\n";
            cynfi::NfiTrainConfig tc{};
            tc.backend = cynfi::TrainBackend::Gpu;
            tc.preset = cynfi::NfiPreset::Balanced;
            tc.trainWidth = 256; tc.trainHeight = 144;
            tc.numSequences = 5; tc.epochs = 20;
            tc.gpuDeviceIndex = deviceIndex;
            tc.verbose = false;

            tc.mode = cynfi::GenerationMode::Interpolation;
            dumpPkg.interpNetwork = valueOrExit(cynfi::trainNfiModel(tc), "interp training").first;
            tc.mode = cynfi::GenerationMode::Extrapolation;
            dumpPkg.extrapNetwork = valueOrExit(cynfi::trainNfiModel(tc), "extrap training").first;
        }
        dumpComparisonImages(dev, dumpDir, dumpPkg);
    }

    return 0;
}
