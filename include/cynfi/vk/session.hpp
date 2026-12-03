// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/format.hpp"
#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/session.hpp"
#include "cynfi/core/types.hpp"
#include "cynfi/train/trainer.hpp"
#include "cynfi/vk/context.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynfi::vk {

struct VkNfiSessionCreateInfo {
    uint32_t          width          = 1920;
    uint32_t          height         = 1080;
    NfiPipelineConfig config{};
    Backend           backend        = Backend::Auto; // Auto, Analytical, GpuFp16, GpuDp4a, GpuCoopMat, GpuCoopVec
    bool              useEmaWeights  = true;
    bool              enableTraining = false;         // Allocates CyNNL training buffers only when true
    uint32_t          maxTrainPixels = 0;             // 0 => width * height; otherwise must be >= width * height
    // Frames the host keeps in flight. Only used without VK_KHR_push_descriptor: descriptor sets then
    // come from per-frame pools and the host calls beginFrame(slot) once per frame. 0 = implicit
    // recycling (CyNNL 0.2 behaviour, safe only with few frames in flight).
    uint32_t          maxFramesInFlight = 0;
};

// Non-owning Vulkan buffer views for one real frame pair (I0, I1) -> generated frame(s).
// Buffers are standard VK_BUFFER_USAGE_STORAGE_BUFFER_BIT containing flat [W*H] arrays:
//   color0/color1/outColor/uiOverlay : Float4 (RGBA32F)
//   depth0/depth1                    : float  (linear [0=near, 1=far])
//   mv0To1/mv1To0/mvPrev1To0         : Float2 (pixel displacement)
struct VkFrameInputs {
    BufferSlice color0{};          // Required
    BufferSlice color1{};          // Required
    BufferSlice depth0{};          // Optional
    BufferSlice depth1{};          // Optional
    BufferSlice mv0To1{};          // Optional
    BufferSlice mv1To0{};          // Optional
    BufferSlice mvPrev1To0{};      // Optional (Extrap acceleration)
    BufferSlice uiOverlay{};       // Optional (HUD RGBA overlay)
    bool        uiPremultiplied = false;
};

// Optional GPU timestamp query slots recorded per stage when a profiler is passed.
// Slot mapping (8 timestamps = 4 intervals):
//   [0..1] Pyramid + SceneCut + HybridOpticalFlow
//   [2..3] WarpZ (BidirWarpZ or ExtrapWarpZ)
//   [4..5] NeuralBlendAndInpaint (fused CyNNL 0.3 inline evaluator or Analytical)
//   [6..7] CompositeUi
struct VkStageTimestampSlots {
    const VkTimestampProfiler* profiler = nullptr;
    uint32_t baseQuery = 0; // Uses 8 consecutive queries [baseQuery .. baseQuery+7]
};

// Non-owning Vulkan 1.3 + Slang NFI session.
// NEVER owns VkDevice or VkQueue; records compute dispatches + vkCmdPipelineBarrier2
// directly into the caller-provided VkCommandBuffer. Keeps its own copy of the (shared) VkContext.
class VkNfiSession {
public:
    VkNfiSession();
    ~VkNfiSession();

    VkNfiSession(const VkNfiSession&) = delete;
    VkNfiSession& operator=(const VkNfiSession&) = delete;
    VkNfiSession(VkNfiSession&&) noexcept;
    VkNfiSession& operator=(VkNfiSession&&) noexcept;

    static Result<VkNfiSession> create(const VkContext& ctx, const VkNfiSessionCreateInfo& info);

    // Upload trained CPU weights into the GPU CyNNL networks (one-shot synchronous transfer).
    // The network topology must match makeNfiNetworkConfig() (32 inputs, 10 outputs, Identity encoding).
    Status uploadInterpNetwork(VkQueue queue, VkCommandPool cmdPool, const cynnl::CpuNetwork& cpuNet);
    Status uploadExtrapNetwork(VkQueue queue, VkCommandPool cmdPool, const cynnl::CpuNetwork& cpuNet);
    Status uploadModelPackage(VkQueue queue, VkCommandPool cmdPool, const NfiModelPackage& pkg);
    Status downloadInterpNetwork(VkQueue queue, VkCommandPool cmdPool, cynnl::CpuNetwork& cpuNet) const;
    Status downloadExtrapNetwork(VkQueue queue, VkCommandPool cmdPool, cynnl::CpuNetwork& cpuNet) const;

    // Switch backend dynamically (Analytical / GpuFp16 / GpuDp4a / GpuCoopMat / GpuCoopVec / Auto)
    Status setBackend(Backend backend);
    void   setUseEmaWeights(bool useEma) noexcept;

    // When maxFramesInFlight > 0: call once per frame, after the frame that last used `frameSlot`
    // has completed (recycles this session's and its networks' descriptor pools for that slot).
    void   beginFrame(uint32_t frameSlot) noexcept;

    // -----------------------------------------------------------------------
    // Command-buffer recording API (zero ownership of VkDevice / VkQueue).
    // Every record* returns a Status: on error nothing more is recorded (the command buffer may
    // already hold the passes recorded before the failing one; discard it).
    // -----------------------------------------------------------------------
    // Stage 1 + 2: Luma pyramid + SceneCutDetector + HybridOpticalFlow (run ONCE per (I0, I1) pair!)
    [[nodiscard]] Status recordPrepareFlow(VkCommandBuffer cmd,
                           const VkFrameInputs& inputs,
                           const VkStageTimestampSlots* ts = nullptr);

    // Stage 3 + 4 + 5: WarpZ + NeuralBlendAndInpaint (inline CyNNL evaluator) + CompositeUi
    // Call once for X2, twice for X3, 3 times for X4, or for any continuous t/dt!
    [[nodiscard]] Status recordSynthesizeFrame(VkCommandBuffer cmd,
                               const VkFrameInputs& inputs,
                               const FrameGenerateRequest& req,
                               BufferSlice outColor,
                               const VkStageTimestampSlots* ts = nullptr);

    // Convenience: records PrepareFlow + SynthesizeFrame for a single target frame.
    [[nodiscard]] Status recordGenerateFrame(VkCommandBuffer cmd,
                             const VkFrameInputs& inputs,
                             const FrameGenerateRequest& req,
                             BufferSlice outColor,
                             const VkStageTimestampSlots* ts = nullptr);

    // Convenience: records PrepareFlow ONCE + SynthesizeFrame for all X2/X3/X4 outputs!
    [[nodiscard]] Status recordGenerateMultiFrame(VkCommandBuffer cmd,
                                  const VkFrameInputs& inputs,
                                  GenerationMode mode,
                                  FrameMultiplier multiplier,
                                  std::span<const BufferSlice> outColors);

    // -----------------------------------------------------------------------
    // GPU Training step recording (used by cynfi::train GPU & parity tests)
    // Assumes inputs are already warped into warp0/warp1/aux (or via recordPrepareFlow + warp).
    // Uses CyNNL's split training: recordTrainForward -> CyNFI loss gradient -> recordTrainBackward.
    // A step whose gradients are not finite is skipped by CyNNL (weights and step count unchanged).
    // -----------------------------------------------------------------------
    [[nodiscard]] Status recordTrainStepFromWarp(VkCommandBuffer cmd,
                                 BufferSlice warp0Buf,
                                 BufferSlice warp1Buf,
                                 BufferSlice auxBuf,
                                 BufferSlice gtColorBuf,
                                 float tOrDt,
                                 GenerationMode mode,
                                 const NfiLossConfig& lossCfg);

    // Non-blocking loss readback: copies the 4-byte mean loss of the last recorded train step into
    // `dst` (any offset multiple of 4, TRANSFER_DST usage), barriers included. Read it after the fence.
    [[nodiscard]] Status recordTrainLossReadback(VkCommandBuffer cmd, BufferSlice dst) const;

    // Readback helpers (for parity tests & diagnostics; synchronous)
    [[nodiscard]] Result<SceneCutStats> readLastSceneCutStats(VkQueue queue, VkCommandPool cmdPool) const;
    [[nodiscard]] Result<float>         readLastTrainLoss(VkQueue queue, VkCommandPool cmdPool) const;
    [[nodiscard]] BufferSlice           lastFlow0To1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFlow1To0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFbErr0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFbErr1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarp0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarp1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarpAuxBuffer() const noexcept;
    // Per-pixel dL_pixel/dlogits [W*H][10] of the last train step (mean-loss gradient = this / (W*H)).
    [[nodiscard]] BufferSlice           lastTrainOutputGradBuffer() const noexcept;

    // Inspection
    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] Backend  activeBackend() const noexcept;
    [[nodiscard]] bool     hasInterpNetwork() const noexcept;
    [[nodiscard]] bool     hasExtrapNetwork() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Standalone GPU end-to-end trainer invoked by cynfi::trainNfiModel when backend is Auto/Gpu.
[[nodiscard]] Result<NfiTrainReport> trainNfiModelGpu(const NfiTrainConfig& cfg,
                                                      const std::vector<NfiTrainSample>& dataset,
                                                      cynnl::CpuNetwork& ioNet);

} // namespace cynfi::vk
