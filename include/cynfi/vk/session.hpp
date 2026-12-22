// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Conventions of the GPU inputs and outputs (the CPU session, cynfi/core/session.hpp, uses the same).
//
//   Images. Every image is a flat buffer of width x height elements in row-major order: pixel (x, y)
//   is element y * width + x, x to the right, y downwards, (0, 0) the top-left pixel. All frames of
//   one session share its width and height; there is no internal rescaling.
//
//   Colour. color0 / color1 / outColor / uiOverlay are RGBA32F (Float4) in any linear space the host
//   chooses (scene-referred HDR is fine); CyNFI never converts colour spaces or applies a tone curve.
//   Values are clamped to +-65000 before the blend (finite in FP16); alpha is carried through.
//   uiOverlay is straight alpha unless VkFrameInputs::uiPremultiplied.
//
//   Depth. depth0 / depth1 are FP32 depth normalised to [0, 1], 0 = near, 1 = far (reversed-Z depth
//   is flipped by the host: 1 - z). Linear depth is expected: splatting only uses the order, but the
//   occlusion test of the blend compares depth differences with an absolute epsilon (WarpConfig::depthOcclusionEps, 0.015 by
//   default), which assumes a linear scale.
//
//   Motion vectors. mv0To1 / mv1To0 / mvPrev1To0 are Float2 displacements in PIXELS of this
//   session's resolution, in both directions: mv0To1 at pixel p of I0 points to where p moved in
//   I1 (p + mv0To1 in I1), mv1To0 is the reverse. +x is right, +y is down (image rows). An engine
//   that stores motion in NDC or UV units, or from current to previous, converts before the call.
//   NaN / Inf become 0 and magnitudes are clamped to 8192 px.
//
//   World. CyNFI has no camera and no world frame: Cyngine's centimetres and X-forward / Y-right /
//   Z-up axes never reach it; only screen-space pixels and normalised depth do.
//
//   Time. FrameGenerateRequest::fraction is t in [0, 1] between I0 (0) and I1 (1) for interpolation,
//   dt in [0, 1.5] frames after I1 for extrapolation.
//
//   Execution. Every record* call records into the host's command buffer; nothing is submitted or
//   waited on, and no thread is created. The host presents and paces the frames. Network transfers
//   use staging ranges the host owns (StagingRange). Synchronous helpers for tools and tests are in
//   cynfi/vk/tools/sync_helpers.hpp (target cynfi::vk_tools).

#pragma once

#include "cynfi/core/format.hpp"
#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/session.hpp"
#include "cynfi/core/types.hpp"
#include "cynfi/vk/context.hpp"
#include "cynfi/vk/shader_source.hpp"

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
    // SPIR-V of CyNFI's programs (nfiSpirvPrograms()), e.g. an NfiSpirvLibrary loaded from
    // Shaders/CyNFI. nullptr or a program it lacks = the embedded SPIR-V (none when built with
    // CYNFI_EMBED_SPIRV=OFF). Must outlive the session. CyNNL's programs come from the context
    // (ExternalVkContext::shaderSource).
    const IShaderBinarySource* shaderSource = nullptr;
    // Sum the training loss and gradients in a fixed order (CyNNL deterministicReductions): identical
    // inputs give bit-identical updates on one device. Only used with enableTraining.
    bool              deterministicTraining = false;
};

// The two networks a session holds.
enum class NfiNetworkSlot : uint32_t { Interp = 0, Extrap = 1 };

using StagingRange = cynnl::vk::StagingRange;

// Non-owning Vulkan buffer views for one real frame pair (I0, I1) -> generated frame(s); see the
// conventions at the top of this file. Buffers are VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, flat [W*H]:
//   color0/color1/outColor/uiOverlay : Float4 (RGBA32F, linear)
//   depth0/depth1                    : float  (normalised, 0 = near, 1 = far)
//   mv0To1/mv1To0/mvPrev1To0         : Float2 (pixels, +x right, +y down)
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

    // Optional host IDs of color0 / color1 (0 = unknown, never reused), as in CpuFrameInputs. An ID
    // names one image content: when frameId0 equals the previous call's frameId1 (streaming
    // (I0,I1) -> (I1,I2)), or a call repeats the same IDs, recordPrepareFlow keeps the luma pyramids it
    // already recorded instead of building them again. The reuse follows the RECORDING order: submit the
    // command buffers in the order they were recorded, and after discarding one that holds a
    // recordPrepareFlow (or resubmitting an older one), give 0 for both IDs of the next pair.
    uint64_t    frameId0 = 0;
    uint64_t    frameId1 = 0;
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

// Optional arguments of recordTrainStepFromWarp.
struct NfiTrainStepOptions {
    // Frame size of the sample, 0 = the session's. Any shape whose pixel count fits in the session.
    uint32_t width  = 0;
    uint32_t height = 0;
    // WarpResult::exposureScale of a sample warped on the CPU. <= 0: the scale measured by the last
    // recordPrepareFlow of this session (1 when there was none).
    float exposureScale = 0.0f;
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

    // -----------------------------------------------------------------------
    // Network transfers (record forms: nothing submitted, nothing waited on).
    //   1. prepareNetwork(slot, config): creates the GPU network for that topology (pipelines and
    //      buffers, no GPU work) and returns the staging bytes an upload needs. A new topology
    //      replaces the slot's network: the host must have waited for every frame that used it.
    //   2. recordUploadNetwork(cmd, slot, cpuNet, staging), staging >= uploadStagingBytes(slot).
    //      Frames recorded after it (same or later submissions) use the new weights.
    //   download: recordDownloadNetwork(cmd, slot, staging) with staging >= downloadStagingBytes(slot),
    //      then, once the submission completed, applyDownloadNetwork(slot, bytes, cpuNet).
    //   reset   : recordReinitializeNetwork(cmd, slot, staging, seed), staging >= uploadStagingBytes:
    //      the state of a fresh network created with `seed` (a known state for frame fingerprints).
    // The topology must match makeNfiNetworkConfig() (32 inputs, 10 outputs, one network).
    // -----------------------------------------------------------------------
    [[nodiscard]] Result<uint64_t> prepareNetwork(NfiNetworkSlot slot, const cynnl::NetworkConfig& config);
    [[nodiscard]] uint64_t uploadStagingBytes(NfiNetworkSlot slot) const noexcept;   // 0 = no network
    [[nodiscard]] uint64_t downloadStagingBytes(NfiNetworkSlot slot) const noexcept; // 0 = no network
    [[nodiscard]] Status recordUploadNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot,
                                             const cynnl::CpuNetwork& cpuNet, const StagingRange& staging);
    [[nodiscard]] Status recordDownloadNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot, BufferSlice staging) const;
    [[nodiscard]] Status applyDownloadNetwork(NfiNetworkSlot slot, const void* stagingData, uint64_t bytes,
                                              cynnl::CpuNetwork& cpuNet) const;
    [[nodiscard]] Status recordReinitializeNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot,
                                                   const StagingRange& staging, uint64_t seed);

    // A whole .cynfi package: prepareModelPackage validates it, creates its networks and returns the
    // staging bytes of recordUploadModelPackage (both networks, one range). The package's pipeline
    // config is applied by recordUploadModelPackage. A rejected package leaves the session unchanged.
    [[nodiscard]] Result<uint64_t> prepareModelPackage(const NfiModelPackage& pkg);
    [[nodiscard]] Status recordUploadModelPackage(VkCommandBuffer cmd, const NfiModelPackage& pkg,
                                                  const StagingRange& staging);

    // Pipeline thresholds (scene cut, flow, warp) used by the next record* calls. The extrapolation
    // guardrail (WarpConfig::extrapMaxSafeFlowPx) is measured by recordPrepareFlow.
    [[nodiscard]] Status setPipelineConfig(const NfiPipelineConfig& config);
    [[nodiscard]] const NfiPipelineConfig& pipelineConfig() const noexcept;

    // Frozen weights: while frozen, recordTrainStepFromWarp records nothing and returns success, so
    // weights, EMA, optimizer moments and the last loss stay exactly as they are and inference is
    // reproducible frame after frame. Uploads and recordReinitializeNetwork still apply.
    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;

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
                                 const NfiLossConfig& lossCfg,
                                 const NfiTrainStepOptions& options = {});

    // Non-blocking loss readback: copies the 4-byte mean loss of the last recorded train step into
    // `dst` (any offset multiple of 4, TRANSFER_DST usage), barriers included. Read it after the fence.
    [[nodiscard]] Status recordTrainLossReadback(VkCommandBuffer cmd, BufferSlice dst) const;

    // Non-blocking scene-cut readback: copies the statistics of the last recordPrepareFlow into `dst`
    // (kSceneCutStatsBytes, TRANSFER_DST usage), barrier to the host included. After the submission
    // completed, decodeSceneCutStats(the bytes).
    static constexpr uint64_t kSceneCutStatsBytes = 40;
    [[nodiscard]] Status recordSceneCutStatsReadback(VkCommandBuffer cmd, BufferSlice dst) const;
    [[nodiscard]] static Result<SceneCutStats> decodeSceneCutStats(const void* data, uint64_t bytes);

    // Diagnostics: buffers of the last recorded passes (valid until the session is destroyed). The next
    // recordPrepareFlow / recordSynthesizeFrame reuses the memory of the warped colours for its own
    // intermediates: read them after a recordSynthesizeFrame and before the next record* call.
    // The w channels of the warped colours are not alpha: warp0.w is the analytical blend weight of
    // warp1, warp1.w the depth of the visible surface or -1 where neither stream covers the pixel.
    [[nodiscard]] BufferSlice           lastFlow0To1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFlow1To0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFbErr0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastFbErr1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarp0Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarp1Buffer() const noexcept;
    [[nodiscard]] BufferSlice           lastWarpAuxBuffer() const noexcept;
    // Per-pixel dL_pixel/dlogits [W*H][10] of the last train step (mean-loss gradient = this / (W*H)).
    [[nodiscard]] BufferSlice           lastTrainOutputGradBuffer() const noexcept;

    // Inspection. activeBackend: the blend path the next frame uses (Interp network first), chosen
    // from what the device enabled; GpuFp16 / Analytical are the common paths, CoopVec / CoopMat / DP4a
    // the extension paths. Force the common path with setBackend(Backend::GpuFp16), or for the whole
    // context with ExternalVkContext::disableCooperativeVector / disableCooperativeMatrix.
    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] Backend  activeBackend() const noexcept;
    [[nodiscard]] Backend  activeBackend(NfiNetworkSlot slot) const noexcept;
    // The CyNNL network of a slot (nullptr when none): batch inference, readbacks, inline bindings.
    [[nodiscard]] const cynnl::vk::VkNetwork* network(NfiNetworkSlot slot) const noexcept;
    [[nodiscard]] bool     hasInterpNetwork() const noexcept;
    [[nodiscard]] bool     hasExtrapNetwork() const noexcept;
    // Luma pyramids recorded since creation (2 per frame pair without frame IDs, fewer when
    // VkFrameInputs::frameId0/1 let the session reuse them).
    [[nodiscard]] uint32_t pyramidBuildCount() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynfi::vk
