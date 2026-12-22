// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/vk/session.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/core/host_allocator.hpp"
#include "cynnl/vk/inline_eval.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cynfi::vk {

namespace {

using cynnl::vk::BindingHint;
using cynnl::vk::ComputeKernel;
using cynnl::vk::ComputeKernelDesc;
using cynnl::vk::DescriptorArena;
using cynnl::vk::InlineEvalDescBuffer;
using cynnl::vk::InlinePath;

inline uint32_t divUp(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

// Push-constant structs matching the Slang shaders 1:1
struct Down4PC { uint32_t fullW, fullH, dstW, dstH; };
struct Down2PC { uint32_t srcW, srcH, dstW, dstH; };
struct SceneCutPC {
    uint32_t fullW, fullH, w16, h16, hasMv01, hasMv10;
    float meanLumaDiffThresh, warpedLumaSadThresh, rawLumaSadThresh;
    float mvDivergenceThresh, mvConsistencyEpsPx, maxSafeMvPx;
};
struct RefineLevelPC {
    uint32_t w, h, prevW, prevH, fullW, fullH, hasPrev, hasGeomMv;
    int32_t searchRadius;
    float levelScale, smoothnessWeight, maxFlowLevel;
};
struct HybridFusePC {
    uint32_t width, height, w4, h4, hasGeomMv, hasDepth, enablePhotoRefine;
    float photoMargin, maxFlowPx;
    uint32_t pad0;
};
struct FbGatePC { uint32_t width, height, enableGate, pad0; };
struct FbErrPC { uint32_t width, height; float safeFlowPx; uint32_t pad0; };
struct ClearPC { uint32_t pixelCount; };
struct WarpSplatPC {
    uint32_t width, height, hasDepth, isExtrap, isStream1, hasPrevMv;
    float fraction;
    uint32_t pad0;
};
struct GatherPC {
    uint32_t width, height, hasDepth, isExtrap, hasPrevMv;
    float fraction, depthOcclusionEps;
    uint32_t pad0;
};
// neural_blend_common.slang BlendPC (Analytical / FP16 / DP4a / CoopVec)
struct BlendPC {
    uint32_t width, height, isExtrap, networkId;
    float tOrDt, depthOcclusionEps;
    uint32_t maxUnsafePixels, pad0;
};
struct BlendCoopMatPC {
    uint32_t width, height, isExtrap, numLayers, hiddenWidth;
    float tOrDt, depthOcclusionEps;
    uint32_t maxUnsafePixels;
    float leakyAlpha, softplusBeta, safeExpMaxLog;
    uint32_t pad0;
};
struct UiCompositePC { uint32_t width, height, premultiplied, pad0; };
struct TrainNfiPC {
    uint32_t width, height, isExtrap;
    float tOrDt, depthOcclusionEps, charbonnierEps, spatialGradWeight, disoccBoost, shadowReflBoost;
    float exposureScale; // <= 0: the scale the last recordPrepareFlow measured
};
struct SceneCutGpuStruct {
    float meanLuma0, meanLuma1, meanLumaDiff, rawLumaSad, warpedLumaSad, mvDivergence, maxFlowMagPx;
    uint32_t isSceneCut;
    float exposureScale;
    uint32_t unsafeFlowPixels;
};
// Push-constant blocks mirror the shader structs field by field (std430-like scalar packing,
// all members are 4-byte): a size mismatch means a field was added on one side only.
static_assert(sizeof(SceneCutGpuStruct) == 40);                  // cynfi.slang CynfiSceneCutGpuResult
static_assert(sizeof(Down4PC) == 16 && sizeof(Down2PC) == 16);   // luma_pyramid.slang
static_assert(sizeof(SceneCutPC) == 48);                         // luma_pyramid.slang
static_assert(sizeof(RefineLevelPC) == 48);                      // hybrid_flow.slang
static_assert(sizeof(HybridFusePC) == 40);                       // hybrid_flow.slang
static_assert(sizeof(FbGatePC) == 16 && sizeof(FbErrPC) == 16);  // hybrid_flow.slang
static_assert(sizeof(ClearPC) == 4 && sizeof(GatherPC) == 32);   // warp_z.slang
static_assert(sizeof(WarpSplatPC) == 32);                        // warp_z.slang
static_assert(sizeof(BlendPC) == 32);                            // neural_blend_common.slang
static_assert(sizeof(BlendCoopMatPC) == 48);                     // neural_blend_coopmat.slang
static_assert(sizeof(UiCompositePC) == 16);                      // ui_composite.slang
static_assert(sizeof(TrainNfiPC) == 40);                         // nfi_train_kernels.slang
constexpr uint32_t kTrainCtxFloats = 44u; // nfi_train_kernels.slang kCtxFloats

// Largest number of storage buffers one CyNFI kernel binds (warp gather: 13 inputs + 3 outputs).
constexpr uint32_t kMaxKernelBuffers = 16u;

Result<ComputeKernel> makeKernel(const VkContext& ctx,
                                 std::span<const uint32_t> spv,
                                 const char* program,
                                 const char* entry,
                                 uint32_t storageBuffers,
                                 uint32_t pushConstantBytes,
                                 std::span<const uint32_t> specialization = {},
                                 uint32_t requiredSubgroupSize = 0u,
                                 bool requireFullSubgroups = false) {
    if (spv.empty()) {
        return Status::error(StatusCode::Unsupported,
                             std::string("CyNFI program ") + program +
                             " has no SPIR-V (built with CYNFI_EMBED_SPIRV=OFF and missing from VkNfiSessionCreateInfo::shaderSource)");
    }
    ComputeKernelDesc d{};
    d.spirv = spv;
    d.entryPoint = entry;
    d.storageBufferCount = storageBuffers;
    d.pushConstantBytes = pushConstantBytes;
    d.specializationConstants = specialization;
    d.requiredSubgroupSize = requiredSubgroupSize;
    d.requireFullSubgroups = requireFullSubgroups;
    auto res = ComputeKernel::create(ctx, d);
    if (!res.ok()) {
        Status st = res.status();
        st.message = std::string("CyNFI program ") + program + " (" + entry + "): " + st.message;
        return st;
    }
    return std::move(res.value());
}

cynnl::ExecutionBackend toCynnlInferBackend(Backend b) noexcept {
    switch (b) {
    case Backend::GpuFp16:    return cynnl::ExecutionBackend::GpuFp16;
    case Backend::GpuDp4a:    return cynnl::ExecutionBackend::GpuDp4a;
    case Backend::GpuCoopMat: return cynnl::ExecutionBackend::GpuCoopMat;
    case Backend::GpuCoopVec: return cynnl::ExecutionBackend::GpuCoopVec;
    // Analytical: the network is only trained (or not used yet). FP16 is the cheapest batch backend
    // to create, and its inline buffers stay live after every train step.
    case Backend::Analytical: return cynnl::ExecutionBackend::GpuFp16;
    default:                  return cynnl::ExecutionBackend::Auto;
    }
}

} // namespace

// ===========================================================================
// VkNfiSession::Impl
// ===========================================================================
struct VkNfiSession::Impl : cynnl::HostAllocated {
    // One GPU network (Interp or Extrap) + the blend kernels specialized for its hidden width.
    struct NetSlot {
        std::optional<cynnl::vk::VkNetwork> net;
        bool hasWeights = false;
        bool trainedOnGpu = false; // INT8 / CoopVec copies may be stale (see InlineEvalDesc::flags)
        InlineEvalDescBuffer descEma;
        InlineEvalDescBuffer descMaster;
        cynnl::vk::InlineInferBindings bindEma{};
        cynnl::vk::InlineInferBindings bindMaster{};
        cynnl::vk::InlineCompatibility compat{};
        ComputeKernel blendFp16;
        // Optional paths, created on first use (a CoopVec pipeline takes minutes of NVIDIA driver
        // compilation the first time): eligible = the device/config supports it and creation did not fail.
        ComputeKernel blendDp4a;
        ComputeKernel blendCoopVec;
        ComputeKernel blendCoopMat;
        bool dp4aEligible = false;
        bool coopVecEligible = false;
        bool coopMatEligible = false;
        std::string coopMatReason;

        void resetKernels() noexcept {
            blendFp16.destroy();
            blendDp4a.destroy();
            blendCoopVec.destroy();
            blendCoopMat.destroy();
            dp4aEligible = coopVecEligible = coopMatEligible = false;
        }
    };

    VkContext ctx{}; // CyNNL 0.3 shared handle: safe even if the host moves/destroys its VkContext
    uint32_t width = 0, height = 0;
    uint32_t w4 = 0, h4 = 0, w8 = 0, h8 = 0, w16 = 0, h16 = 0;
    NfiPipelineConfig cfg{};
    Backend requestedBackend = Backend::Auto;
    bool useEmaWeights       = true;
    bool enableTraining      = false;
    uint32_t maxTrainPixels  = 0;
    uint32_t maxFramesInFlight = 0;
    uint64_t allocatedDeviceBytes = 0;
    const IShaderBinarySource* shaderSource = nullptr;
    bool deterministicTraining = false;
    bool weightsFrozen = false;
    bool exposureMeasured = false; // a recordPrepareFlow wrote sceneCutBuf
    uint64_t pyrId0 = 0, pyrId1 = 0; // VkFrameInputs::frameId0/1 of luma0_* / luma1_*, 0 = unknown
    uint32_t pyramidBuilds = 0;

    // SPIR-V of one of CyNFI's programs: the host's source first, then the embedded copy.
    std::span<const uint32_t> program(const char* name) const {
        if (shaderSource != nullptr) {
            const auto words = shaderSource->spirv(name);
            if (!words.empty()) return words;
        }
        return embeddedNfiSpirv(name);
    }

    DescriptorArena arena;

    // Kernels (bindings via push descriptors when enabled, otherwise the DescriptorArena)
    ComputeKernel kLumaDown4, kLumaDown2, kSceneCut;
    ComputeKernel kFlowRefine, kFlowFuse, kFlowFbGate, kFlowFbErr;
    ComputeKernel kWarpClear, kWarpSplat, kWarpSplatIndex, kWarpGather;
    ComputeKernel kBlendAnalytical, kUiComposite;
    ComputeKernel kTrainExtract, kTrainRecon, kTrainGrad;

    NetSlot interp;
    NetSlot extrap;

    // Intermediate VRAM buffers
    GpuBuffer dummyBuf;
    GpuBuffer luma0_4, luma0_8, luma0_16; // I0 and I1 of the pair: swapped when the old I1 is the new I0
    GpuBuffer luma1_4, luma1_8, luma1_16;
    GpuBuffer sceneCutBuf;

    GpuBuffer f01_16, f01_8, f01_4;
    GpuBuffer f10_16, f10_8, f10_4;
    GpuBuffer flow01, flow10;
    GpuBuffer photoW0, photoW1;
    GpuBuffer fbErr0, fbErr1;

    GpuBuffer winIdx0, winIdx1; // unique splat winner (source pixel index) per target pixel
    GpuBuffer warp0, warp1;
    GpuBuffer warpAux;
    // The warped colours are the largest working buffers and are only live from the gather to the blend.
    // Before that they lend their memory to the flow recordPrepareFlow hands to its consistency gate
    // (rawFlow), then to the splat keys (zKey), dead once the winners are known. The winners cannot
    // move in too: the gather reads them while it writes the colours (interleaved with the colours, they
    // make the splat atomics 1.5x slower).
    BufferSlice rawFlow01() const noexcept { return pixelSlice(warp0, sizeof(Float2)); }
    BufferSlice rawFlow10() const noexcept { return pixelSlice(warp1, sizeof(Float2)); }
    BufferSlice zKey0() const noexcept { return pixelSlice(warp0, sizeof(uint32_t)); }
    BufferSlice zKey1() const noexcept { return pixelSlice(warp1, sizeof(uint32_t)); }
    BufferSlice pixelSlice(const GpuBuffer& b, VkDeviceSize elemBytes) const noexcept {
        return b.slice(0, static_cast<VkDeviceSize>(width) * height * elemBytes);
    }

    // Training scratch buffers (allocated only when enableTraining == true).
    // The logits live in VkNetwork::trainOutputsBuffer() (split training API).
    GpuBuffer trainFeatBuf;
    GpuBuffer trainReconBuf;
    GpuBuffer trainCtxBuf;   // 44 floats per pixel, see nfi_train_kernels.slang storeContext
    GpuBuffer trainOutGradBuf;
    GpuBuffer trainLossU32Buf;

    // A recording that fails is discarded by the host, and its pyramids with it: forget their IDs
    // unless the function reaches its end.
    struct FrameIdGuard {
        Impl& impl;
        bool recorded = false;
        ~FrameIdGuard() {
            if (!recorded) impl.pyrId0 = impl.pyrId1 = 0u;
        }
    };

    NetSlot& slot(bool isExtrap) noexcept { return isExtrap ? extrap : interp; }
    const NetSlot& slot(bool isExtrap) const noexcept { return isExtrap ? extrap : interp; }

    BufferSlice safeSlice(BufferSlice s) const noexcept {
        return s.valid() ? s : dummyBuf.slice();
    }

    // A caller slice must cover width*height elements and respect the storage-buffer offset
    // alignment (a short slice would be read/written out of bounds by the kernels).
    // elements: number of elements the buffer must hold, 0 = one per session pixel.
    Status checkSlice(BufferSlice s, VkDeviceSize elemBytes, bool required, const char* what,
                      uint64_t elements = 0) const {
        if (!s.valid()) {
            if (!required) return Status::success();
            return Status::error(StatusCode::InvalidArgument, std::string(what) + " is required");
        }
        if (elements == 0u) elements = static_cast<uint64_t>(width) * height;
        const VkDeviceSize need = elements * elemBytes;
        if (s.size < need) {
            return Status::error(StatusCode::InvalidArgument,
                                 std::string(what) + " is smaller than width * height elements");
        }
        const VkDeviceSize align = std::max<VkDeviceSize>(1, ctx.limits().minStorageBufferOffsetAlignment);
        if (s.offset % align != 0u) {
            return Status::error(StatusCode::InvalidArgument,
                                 std::string(what) + " offset is not a multiple of minStorageBufferOffsetAlignment");
        }
        return Status::success();
    }

    Status checkFrameInputs(const VkFrameInputs& in) const {
        if (auto st = checkSlice(in.color0, sizeof(Float4), true, "color0"); !st.ok()) return st;
        if (auto st = checkSlice(in.color1, sizeof(Float4), true, "color1"); !st.ok()) return st;
        if (auto st = checkSlice(in.depth0, sizeof(float), false, "depth0"); !st.ok()) return st;
        if (auto st = checkSlice(in.depth1, sizeof(float), false, "depth1"); !st.ok()) return st;
        if (auto st = checkSlice(in.mv0To1, sizeof(Float2), false, "mv0To1"); !st.ok()) return st;
        if (auto st = checkSlice(in.mv1To0, sizeof(Float2), false, "mv1To0"); !st.ok()) return st;
        if (auto st = checkSlice(in.mvPrev1To0, sizeof(Float2), false, "mvPrev1To0"); !st.ok()) return st;
        return checkSlice(in.uiOverlay, sizeof(Float4), false, "uiOverlay");
    }

    template <typename PC>
    Status run(ComputeKernel& k, VkCommandBuffer cmd, std::span<const BufferSlice> bufs, const PC& pc,
               uint32_t gx, uint32_t gy, uint32_t gz = 1u) {
        if (auto st = k.bind(cmd, bufs, &pc, sizeof(PC), &arena, BindingHint::Transient); !st.ok()) {
            return st;
        }
        k.dispatch(cmd, gx, gy, gz);
        return Status::success();
    }

    template <typename PC>
    Status runLinear(ComputeKernel& k, VkCommandBuffer cmd, std::span<const BufferSlice> bufs, const PC& pc,
                     uint64_t groups) {
        if (auto st = k.bind(cmd, bufs, &pc, sizeof(PC), &arena, BindingHint::Transient); !st.ok()) {
            return st;
        }
        k.dispatchLinear(cmd, groups);
        return Status::success();
    }

    // INT8 / CoopVec weight copies follow GPU training only when CyNNL keeps them live.
    static bool formatLive(const NetSlot& s, Backend b, bool ema) noexcept {
        if (!s.trainedOnGpu) return true; // uploadFromCpu() refreshes every format
        const uint32_t flags = (ema ? s.descEma : s.descMaster).desc().flags;
        if (b == Backend::GpuDp4a) return (flags & cynnl::vk::kInlineFlagDp4aLive) != 0u;
        if (b == Backend::GpuCoopVec) return (flags & cynnl::vk::kInlineFlagCoopVecLive) != 0u;
        return true;
    }

    bool backendUsable(const NetSlot& s, Backend b) const noexcept {
        switch (b) {
        case Backend::GpuFp16:    return s.blendFp16.valid();
        case Backend::GpuDp4a:    return s.dp4aEligible && formatLive(s, b, useEmaWeights);
        case Backend::GpuCoopMat: return s.coopMatEligible;
        case Backend::GpuCoopVec: return s.coopVecEligible && formatLive(s, b, useEmaWeights);
        default:                  return false;
        }
    }

    // Effective blend backend for one network slot (Analytical when it has no weights).
    Backend resolveFor(const NetSlot& s, Backend req) const noexcept {
        if (req == Backend::Analytical || !s.net.has_value() || !s.hasWeights) return Backend::Analytical;
        std::array<Backend, 3> chain{Backend::GpuCoopVec, Backend::GpuCoopMat, Backend::GpuFp16};
        size_t first = 0;
        switch (req) {
        case Backend::GpuCoopVec: first = 0; break;
        case Backend::GpuCoopMat: first = 1; break;
        case Backend::GpuDp4a:
            if (backendUsable(s, Backend::GpuDp4a)) return Backend::GpuDp4a;
            first = 2;
            break;
        case Backend::GpuFp16:    first = 2; break;
        default:                  first = 0; break; // Auto: CoopVec > CoopMat > FP16
        }
        for (size_t i = first; i < chain.size(); ++i) {
            if (backendUsable(s, chain[i])) return chain[i];
        }
        return Backend::Analytical;
    }

    // Creates the FP16 blend kernel (always available) and records which optional paths may be used.
    Status buildBlendKernels(NetSlot& s) {
        s.resetKernels();
        const auto& caps = ctx.capabilities();
        const auto& mlp = s.net->config().mlp;
        const uint32_t hw = mlp.hiddenWidth;

        // FP16: specialized only up to width 32 (CyNNL measured specialized FP16 kernels ~2x slower
        // from width 48 on; its own batch kernels follow the same rule).
        const std::array<uint32_t, 1> specFp16{hw <= 32u ? hw : 0u};
        auto fp16 = makeKernel(ctx, program("blend_inline_fp16"), "blend_inline_fp16", "mainBlendInlineFp16", 13,
                               sizeof(BlendPC), specFp16);
        if (!fp16.ok()) return fp16.status(); // required: every Vulkan 1.3 device has this path
        s.blendFp16 = std::move(fp16.value());

        // A program the host did not provide (CYNFI_EMBED_SPIRV=OFF) disables its path.
        s.dp4aEligible = s.compat.dp4a.supported && !program("blend_inline_dp4a").empty();
        // The CoopVec kernel calls the MLP directly (32 inputs, no encoder): identity encoding only.
        s.coopVecEligible = s.compat.coopVec.supported && !program("blend_inline_coopvec").empty() &&
                            s.net->config().encoding.type == cynnl::EncodingType::Identity;
        // CyNFI's own subgroup CoopMat kernel: 16x16x16 FP16 accumulator, groupshared sized for width <= 64.
        if (program("blend_inline_coopmat").empty()) {
            s.coopMatReason = "the CoopMat blend program is not available (CYNFI_EMBED_SPIRV=OFF)";
        } else if (!caps.canUseCoopMat16x16x16) {
            s.coopMatReason = "no 16x16x16 cooperative matrix with subgroup size 32";
        } else if (!caps.coopMatSupportsFp16Accum) {
            s.coopMatReason = "the device has no FP16-accumulator 16x16x16 cooperative matrix";
        } else if (hw > 64u || mlp.hiddenLayers < 1u) {
            s.coopMatReason = "hidden width > 64 does not fit the CoopMat kernel's groupshared tiles";
        } else {
            s.coopMatReason.clear();
            s.coopMatEligible = true;
        }
        return Status::success();
    }

    // Creates an optional blend kernel on first use. A failure only disables that backend.
    void ensureBlendKernel(NetSlot& s, Backend b) {
        if (!s.net.has_value()) return; // Analytical: no network, nothing to create
        const uint32_t hw = s.net->config().mlp.hiddenWidth;
        if (b == Backend::GpuDp4a && s.dp4aEligible && !s.blendDp4a.valid()) {
            const std::array<uint32_t, 1> specDp4a{hw};
            auto k = makeKernel(ctx, program("blend_inline_dp4a"), "blend_inline_dp4a", "mainBlendInlineDp4a", 15,
                                sizeof(BlendPC), specDp4a);
            if (k.ok()) s.blendDp4a = std::move(k.value());
            else s.dp4aEligible = false;
        } else if (b == Backend::GpuCoopVec && s.coopVecEligible && !s.blendCoopVec.valid()) {
            const std::array<uint32_t, 1> specCoopVec{hw};
            auto k = makeKernel(ctx, program("blend_inline_coopvec"), "blend_inline_coopvec", "mainBlendInlineCoopVec", 14,
                                sizeof(BlendPC), specCoopVec);
            if (k.ok()) s.blendCoopVec = std::move(k.value());
            else s.coopVecEligible = false;
        } else if (b == Backend::GpuCoopMat && s.coopMatEligible && !s.blendCoopMat.valid()) {
            const auto& caps = ctx.capabilities();
            auto k = makeKernel(ctx, program("blend_inline_coopmat"), "blend_inline_coopmat", "mainBlendInlineCoopMat", 9,
                                sizeof(BlendCoopMatPC), {}, 32u, caps.supportsComputeFullSubgroups);
            if (k.ok()) {
                s.blendCoopMat = std::move(k.value());
            } else {
                s.coopMatEligible = false;
                s.coopMatReason = k.status().message;
            }
        }
    }

    // Resolves the backend of a slot and makes sure its kernel exists (falls back on creation failure).
    Backend prepareBackend(NetSlot& s) {
        for (int attempt = 0; attempt < 4; ++attempt) {
            const Backend b = resolveFor(s, requestedBackend);
            ensureBlendKernel(s, b);
            if (backendUsable(s, b) || b == Backend::Analytical) return b;
        }
        return resolveFor(s, requestedBackend);
    }

    Status ensureNetworkCreated(bool isExtrap, const cynnl::NetworkConfig& netCfg) {
        NetSlot& s = slot(isExtrap);
        if (s.net.has_value() && cynnl::checkCompatible(s.net->config(), netCfg).ok()) {
            return Status::success();
        }
        if (auto st = cynnl::validateNetworkConfig(netCfg); !st.ok()) return st;

        cynnl::vk::VkNetworkCreateInfo ni{};
        ni.config = netCfg;
        ni.enableTraining = enableTraining;
        ni.enableFusedInference = true;
        // The blend kernels evaluate the network inline: recordInfer is never used.
        ni.maxBatchSize = 64u;
        ni.maxInferBatchSize = 64u;
        ni.maxTrainBatchSize = enableTraining ? maxTrainPixels : 64u;
        // Keep the requested backend's weight copies live across GPU training steps.
        ni.inferBackend = toCynnlInferBackend(requestedBackend);
        ni.trainBackend = cynnl::ExecutionBackend::Auto;
        ni.maxFramesInFlight = maxFramesInFlight;
        ni.deterministicReductions = enableTraining && deterministicTraining;

        auto res = cynnl::vk::VkNetwork::create(ctx, ni);
        if (!res.ok()) return res.status();
        auto& net = res.value();
        if (net.inputDim() != kNfiFeatureDim || net.outputDim() != kNfiOutputDim || net.config().networkCount != 1u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "CyNFI network must map " + std::to_string(kNfiFeatureDim) + " features to " +
                                 std::to_string(kNfiOutputDim) + " logits with networkCount 1 (got " +
                                 std::to_string(net.inputDim()) + " -> " + std::to_string(net.outputDim()) + ")");
        }
        // Compute passes feed every record* call: narrow CyNNL's entry barrier to compute/transfer
        // writes (no stall of host graphics work) and let it emit the exit barrier for our next pass.
        cynnl::vk::SyncScope scope{};
        scope.entrySrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        scope.entrySrcAccess = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        scope.emitExitBarrier = true;
        scope.exitDstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        scope.exitDstAccess = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                              VK_ACCESS_2_TRANSFER_READ_BIT;
        net.setSyncScope(scope);
        net.setWeightsFrozen(weightsFrozen);

        // Replacing a network (topology change): the host has waited for the frames that used the
        // old one (prepareNetwork contract); nothing is waited on here.
        s.resetKernels();
        s.net = std::move(net);
        s.hasWeights = false;
        s.trainedOnGpu = false;

        auto dEma = InlineEvalDescBuffer::create(ctx, *s.net, true);
        if (!dEma.ok()) return dEma.status();
        auto dMaster = InlineEvalDescBuffer::create(ctx, *s.net, false);
        if (!dMaster.ok()) return dMaster.status();
        s.descEma = std::move(dEma.value());
        s.descMaster = std::move(dMaster.value());
        s.bindEma = cynnl::vk::inlineInferBindings(*s.net, true);
        s.bindMaster = cynnl::vk::inlineInferBindings(*s.net, false);
        s.compat = cynnl::vk::queryInlineCompatibility(netCfg, ctx.capabilities());
        if (!s.compat.fp16.supported) {
            return Status::error(StatusCode::Unsupported, "CyNNL inline FP16 evaluator unavailable: " + s.compat.fp16.reason);
        }
        return buildBlendKernels(s);
    }

    Result<uint64_t> prepareNetwork(bool isExtrap, const cynnl::NetworkConfig& netCfg) {
        // Reject foreign networks before touching the slot (a failed call keeps the previous network).
        if (auto st = validateNfiNetworkConfig(netCfg); !st.ok()) return st;
        if (auto st = ensureNetworkCreated(isExtrap, netCfg); !st.ok()) return st;
        return slot(isExtrap).net->uploadStagingBytes();
    }

    Status recordUploadNetwork(VkCommandBuffer cmd, bool isExtrap, const cynnl::CpuNetwork& cpuNet,
                               const StagingRange& staging) {
        if (cmd == VK_NULL_HANDLE) return Status::error(StatusCode::InvalidArgument, "recordUploadNetwork: null command buffer");
        if (auto st = validateNfiNetworkConfig(cpuNet.config()); !st.ok()) return st;
        NetSlot& s = slot(isExtrap);
        if (!s.net.has_value() || !cynnl::checkCompatible(s.net->config(), cpuNet.config()).ok()) {
            return Status::error(StatusCode::InvalidArgument,
                                 "recordUploadNetwork: call prepareNetwork with this network's config first");
        }
        if (auto st = s.net->recordUploadFromCpu(cmd, cpuNet, staging); !st.ok()) return st;
        s.hasWeights = true;
        s.trainedOnGpu = false;
        (void)prepareBackend(s); // create the selected blend pipeline now, not while recording a frame
        return Status::success();
    }
};

VkNfiSession::VkNfiSession() = default;
VkNfiSession::~VkNfiSession() = default;
VkNfiSession::VkNfiSession(VkNfiSession&&) noexcept = default;
VkNfiSession& VkNfiSession::operator=(VkNfiSession&&) noexcept = default;

Result<VkNfiSession> VkNfiSession::create(const VkContext& ctx, const VkNfiSessionCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNfiSession: invalid VkContext");
    }
    if (info.width == 0u || info.height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNfiSession width/height must be > 0");
    }
    const uint64_t pixels = static_cast<uint64_t>(info.width) * info.height;
    if (pixels > static_cast<uint64_t>(UINT32_MAX) / kNfiFeatureDim) {
        return Status::error(StatusCode::InvalidArgument, "VkNfiSession resolution too large");
    }
    if (info.enableTraining && info.maxTrainPixels != 0u && info.maxTrainPixels < pixels) {
        // The training kernels process whole frames: a smaller batch would overflow the scratch buffers.
        return Status::error(StatusCode::InvalidArgument,
                             "VkNfiSession: maxTrainPixels must be 0 or >= width * height");
    }
    if (auto st = validatePipelineConfig(info.config); !st.ok()) return st;
    switch (info.backend) {
    case Backend::Auto:
    case Backend::Analytical:
    case Backend::GpuFp16:
    case Backend::GpuDp4a:
    case Backend::GpuCoopMat:
    case Backend::GpuCoopVec:
        break;
    default:
        return Status::error(StatusCode::InvalidArgument,
                             std::string("VkNfiSession: CPU backend ") + backendName(info.backend) + " is not a GPU backend");
    }
    const auto& caps = ctx.capabilities();
    // The training loss reduces with subgroup arithmetic.
    if (info.enableTraining && !caps.supportsSubgroupArithmetic) {
        return Status::error(StatusCode::Unsupported,
                             "VkNfiSession: training needs subgroup arithmetic in compute shaders");
    }

    std::unique_ptr<Impl> impl(new Impl()); // Impl's operator new: CyNNL's host allocator
    impl->ctx = ctx;
    impl->shaderSource = info.shaderSource;
    impl->deterministicTraining = info.deterministicTraining;
    impl->width = info.width;
    impl->height = info.height;
    impl->w4 = std::max(1u, (info.width + 3u) / 4u);
    impl->h4 = std::max(1u, (info.height + 3u) / 4u);
    impl->w8 = std::max(1u, (impl->w4 + 1u) / 2u);
    impl->h8 = std::max(1u, (impl->h4 + 1u) / 2u);
    impl->w16 = std::max(1u, (impl->w8 + 1u) / 2u);
    impl->h16 = std::max(1u, (impl->h8 + 1u) / 2u);
    impl->cfg = info.config;
    impl->requestedBackend = info.backend;
    impl->useEmaWeights = info.useEmaWeights;
    impl->enableTraining = info.enableTraining;
    impl->maxTrainPixels = static_cast<uint32_t>(pixels);
    if (info.enableTraining && info.maxTrainPixels != 0u) impl->maxTrainPixels = info.maxTrainPixels;
    impl->maxFramesInFlight = info.maxFramesInFlight;

    // Descriptor sets come from per-frame pools when VK_KHR_push_descriptor is not enabled.
    cynnl::vk::DescriptorArenaDesc ad{};
    if (info.maxFramesInFlight > 0u) ad.frameSlots = info.maxFramesInFlight;
    ad.maxBuffersPerSet = kMaxKernelBuffers;
    auto arenaRes = DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) return arenaRes.status();
    impl->arena = std::move(arenaRes.value());

    auto mk = [&](ComputeKernel& dst, const char* programName, const char* entry,
                  uint32_t nBuf, uint32_t pcBytes) -> Status {
        auto k = makeKernel(ctx, impl->program(programName), programName, entry, nBuf, pcBytes);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    };
    auto chk = [](const Status& st) { return !st.ok(); };

    if (auto st = mk(impl->kLumaDown4, "luma_down4", "mainLumaDown4", 2, sizeof(Down4PC)); chk(st)) return st;
    if (auto st = mk(impl->kLumaDown2, "luma_down2", "mainLumaDown2", 2, sizeof(Down2PC)); chk(st)) return st;
    if (auto st = mk(impl->kSceneCut, "scene_cut_stats", "mainSceneCutStats", 5, sizeof(SceneCutPC)); chk(st)) return st;
    if (auto st = mk(impl->kFlowRefine, "flow_refine_level", "mainRefineFlowLevel", 6, sizeof(RefineLevelPC)); chk(st)) return st;
    if (auto st = mk(impl->kFlowFuse, "flow_hybrid_fuse", "mainHybridFlowFuse", 9, sizeof(HybridFusePC)); chk(st)) return st;
    if (auto st = mk(impl->kFlowFbGate, "flow_fb_gate", "mainFlowFbGate", 8, sizeof(FbGatePC)); chk(st)) return st;
    if (auto st = mk(impl->kFlowFbErr, "flow_fb_err", "mainFlowFbErr", 5, sizeof(FbErrPC)); chk(st)) return st;
    if (auto st = mk(impl->kWarpClear, "warp_clear", "mainWarpClear", 4, sizeof(ClearPC)); chk(st)) return st;
    if (auto st = mk(impl->kWarpSplat, "warp_splat_key", "mainWarpSplatKey", 7, sizeof(WarpSplatPC)); chk(st)) return st;
    if (auto st = mk(impl->kWarpSplatIndex, "warp_splat_index", "mainWarpSplatIndex", 7, sizeof(WarpSplatPC)); chk(st)) return st;
    if (auto st = mk(impl->kWarpGather, "warp_gather", "mainWarpGather", 16, sizeof(GatherPC)); chk(st)) return st;
    if (auto st = mk(impl->kBlendAnalytical, "blend_analytical", "mainBlendAnalytical", 7, sizeof(BlendPC)); chk(st)) return st;
    if (auto st = mk(impl->kUiComposite, "ui_composite", "mainCompositeUi", 2, sizeof(UiCompositePC)); chk(st)) return st;

    if (impl->enableTraining) {
        if (auto st = mk(impl->kTrainExtract, "train_extract_features", "mainExtractTrainFeatures", 11, sizeof(TrainNfiPC)); chk(st)) return st;
        if (auto st = mk(impl->kTrainRecon, "train_reconstruct", "mainReconstructFromLogits", 11, sizeof(TrainNfiPC)); chk(st)) return st;
        if (auto st = mk(impl->kTrainGrad, "train_output_grad", "mainComputeNfiOutputGrad", 11, sizeof(TrainNfiPC)); chk(st)) return st;
    }

    // Allocate device-local working buffers
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkMemoryPropertyFlags kDevMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    auto allocDev = [&](GpuBuffer& dst, VkDeviceSize bytes) -> Status {
        const VkDeviceSize actual = std::max<VkDeviceSize>(64, bytes);
        auto res = GpuBuffer::create(ctx, actual, kStorage, kDevMem);
        if (!res.ok()) return res.status();
        dst = std::move(res.value());
        impl->allocatedDeviceBytes += actual;
        return Status::success();
    };

    const VkDeviceSize N   = static_cast<VkDeviceSize>(info.width) * info.height;
    const VkDeviceSize N4  = static_cast<VkDeviceSize>(impl->w4) * impl->h4;
    const VkDeviceSize N8  = static_cast<VkDeviceSize>(impl->w8) * impl->h8;
    const VkDeviceSize N16 = static_cast<VkDeviceSize>(impl->w16) * impl->h16;

    if (auto st = allocDev(impl->dummyBuf, 64); chk(st)) return st;
    if (auto st = allocDev(impl->luma0_4, N4 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->luma0_8, N8 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->luma0_16, N16 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->luma1_4, N4 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->luma1_8, N8 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->luma1_16, N16 * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->sceneCutBuf, sizeof(SceneCutGpuStruct)); chk(st)) return st;

    if (auto st = allocDev(impl->f01_16, N16 * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->f01_8, N8 * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->f01_4, N4 * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->f10_16, N16 * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->f10_8, N8 * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->f10_4, N4 * sizeof(Float2)); chk(st)) return st;

    if (auto st = allocDev(impl->flow01, N * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->flow10, N * sizeof(Float2)); chk(st)) return st;
    if (auto st = allocDev(impl->photoW0, N * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->photoW1, N * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->fbErr0, N * sizeof(float)); chk(st)) return st;
    if (auto st = allocDev(impl->fbErr1, N * sizeof(float)); chk(st)) return st;

    if (auto st = allocDev(impl->winIdx0, N * sizeof(uint32_t)); chk(st)) return st;
    if (auto st = allocDev(impl->winIdx1, N * sizeof(uint32_t)); chk(st)) return st;
    if (auto st = allocDev(impl->warp0, N * sizeof(Float4)); chk(st)) return st;
    if (auto st = allocDev(impl->warp1, N * sizeof(Float4)); chk(st)) return st;
    if (auto st = allocDev(impl->warpAux, N * sizeof(WarpAuxPixel)); chk(st)) return st;

    if (impl->enableTraining) {
        if (auto st = allocDev(impl->trainFeatBuf, N * kNfiFeatureDim * sizeof(float)); chk(st)) return st;
        if (auto st = allocDev(impl->trainReconBuf, N * sizeof(Float4)); chk(st)) return st;
        if (auto st = allocDev(impl->trainCtxBuf, N * kTrainCtxFloats * sizeof(float)); chk(st)) return st;
        if (auto st = allocDev(impl->trainOutGradBuf, N * kNfiOutputDim * sizeof(float)); chk(st)) return st;
        if (auto st = allocDev(impl->trainLossU32Buf, 16); chk(st)) return st;
    }

    VkNfiSession sess;
    sess.impl_ = std::move(impl);
    return sess;
}

namespace {
constexpr bool isExtrapSlot(NfiNetworkSlot slot) noexcept { return slot == NfiNetworkSlot::Extrap; }
constexpr VkDeviceSize kStagingSplitAlign = 256u; // second network of a package (any copy offset works)
} // namespace

Result<uint64_t> VkNfiSession::prepareNetwork(NfiNetworkSlot slot, const cynnl::NetworkConfig& config) {
    return impl_->prepareNetwork(isExtrapSlot(slot), config);
}

uint64_t VkNfiSession::uploadStagingBytes(NfiNetworkSlot slot) const noexcept {
    const auto& s = impl_->slot(isExtrapSlot(slot));
    return s.net.has_value() ? s.net->uploadStagingBytes() : 0u;
}

uint64_t VkNfiSession::downloadStagingBytes(NfiNetworkSlot slot) const noexcept {
    const auto& s = impl_->slot(isExtrapSlot(slot));
    return s.net.has_value() ? s.net->downloadStagingBytes() : 0u;
}

Status VkNfiSession::recordUploadNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot,
                                         const cynnl::CpuNetwork& cpuNet, const StagingRange& staging) {
    return impl_->recordUploadNetwork(cmd, isExtrapSlot(slot), cpuNet, staging);
}

Status VkNfiSession::recordDownloadNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot, BufferSlice staging) const {
    const auto& s = impl_->slot(isExtrapSlot(slot));
    if (!s.net.has_value() || !s.hasWeights) {
        return Status::error(StatusCode::InvalidArgument, "recordDownloadNetwork: upload a network to this slot first");
    }
    return s.net->recordDownloadToCpu(cmd, staging);
}

Status VkNfiSession::applyDownloadNetwork(NfiNetworkSlot slot, const void* stagingData, uint64_t bytes,
                                          cynnl::CpuNetwork& cpuNet) const {
    const auto& s = impl_->slot(isExtrapSlot(slot));
    if (!s.net.has_value()) return Status::error(StatusCode::InvalidArgument, "applyDownloadNetwork: no GPU network in this slot");
    return s.net->applyDownloadToCpu(stagingData, bytes, cpuNet);
}

Status VkNfiSession::recordReinitializeNetwork(VkCommandBuffer cmd, NfiNetworkSlot slot,
                                               const StagingRange& staging, uint64_t seed) {
    auto& s = impl_->slot(isExtrapSlot(slot));
    if (!s.net.has_value()) return Status::error(StatusCode::InvalidArgument, "recordReinitializeNetwork: no GPU network in this slot");
    if (auto st = s.net->recordReinitialize(cmd, staging, seed); !st.ok()) return st;
    s.hasWeights = true;
    s.trainedOnGpu = false;
    (void)impl_->prepareBackend(s);
    return Status::success();
}

Result<uint64_t> VkNfiSession::prepareModelPackage(const NfiModelPackage& pkg) {
    // Validate everything first: a rejected package leaves the session as it was.
    if (auto st = validatePipelineConfig(pkg.config); !st.ok()) return st;
    if (pkg.interpNetwork.has_value()) {
        if (auto st = validateNfiNetworkConfig(pkg.interpNetwork->config()); !st.ok()) return st;
    }
    if (pkg.extrapNetwork.has_value()) {
        if (auto st = validateNfiNetworkConfig(pkg.extrapNetwork->config()); !st.ok()) return st;
    }
    uint64_t bytes = 0;
    if (pkg.interpNetwork.has_value()) {
        auto r = impl_->prepareNetwork(false, pkg.interpNetwork->config());
        if (!r.ok()) return r.status();
        bytes = r.value();
    }
    if (pkg.extrapNetwork.has_value()) {
        auto r = impl_->prepareNetwork(true, pkg.extrapNetwork->config());
        if (!r.ok()) return r.status();
        if (bytes != 0u) bytes = (bytes + kStagingSplitAlign - 1u) / kStagingSplitAlign * kStagingSplitAlign;
        bytes += r.value();
    }
    return bytes;
}

Status VkNfiSession::recordUploadModelPackage(VkCommandBuffer cmd, const NfiModelPackage& pkg,
                                              const StagingRange& staging) {
    if (auto st = validatePipelineConfig(pkg.config); !st.ok()) return st;
    uint64_t need = 0;
    uint64_t extrapOffset = 0;
    auto& I = *impl_;
    for (int i = 0; i < 2; ++i) {
        const bool ex = (i == 1);
        const auto& net = ex ? pkg.extrapNetwork : pkg.interpNetwork;
        if (!net.has_value()) continue;
        if (auto st = validateNfiNetworkConfig(net->config()); !st.ok()) return st;
        const auto& s = I.slot(ex);
        if (!s.net.has_value() || !cynnl::checkCompatible(s.net->config(), net->config()).ok()) {
            return Status::error(StatusCode::InvalidArgument, "recordUploadModelPackage: call prepareModelPackage first");
        }
        if (ex && need != 0u) need = (need + kStagingSplitAlign - 1u) / kStagingSplitAlign * kStagingSplitAlign;
        if (ex) extrapOffset = need;
        need += s.net->uploadStagingBytes();
    }
    if (!staging.buffer.valid() || staging.mapped == nullptr || staging.buffer.size < need) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordUploadModelPackage: staging must be mapped and hold prepareModelPackage() bytes");
    }
    if (pkg.interpNetwork.has_value()) {
        StagingRange r{BufferSlice{staging.buffer.buffer, staging.buffer.offset, I.interp.net->uploadStagingBytes()},
                       staging.mapped};
        if (auto st = I.recordUploadNetwork(cmd, false, *pkg.interpNetwork, r); !st.ok()) return st;
    }
    if (pkg.extrapNetwork.has_value()) {
        StagingRange r{BufferSlice{staging.buffer.buffer, staging.buffer.offset + extrapOffset,
                                   I.extrap.net->uploadStagingBytes()},
                       static_cast<std::byte*>(staging.mapped) + extrapOffset};
        if (auto st = I.recordUploadNetwork(cmd, true, *pkg.extrapNetwork, r); !st.ok()) return st;
    }
    I.cfg = pkg.config;
    return Status::success();
}

Status VkNfiSession::setPipelineConfig(const NfiPipelineConfig& config) {
    if (auto st = validatePipelineConfig(config); !st.ok()) return st;
    impl_->cfg = config;
    return Status::success();
}

const NfiPipelineConfig& VkNfiSession::pipelineConfig() const noexcept { return impl_->cfg; }

void VkNfiSession::setWeightsFrozen(bool frozen) noexcept {
    impl_->weightsFrozen = frozen;
    if (impl_->interp.net.has_value()) impl_->interp.net->setWeightsFrozen(frozen);
    if (impl_->extrap.net.has_value()) impl_->extrap.net->setWeightsFrozen(frozen);
}

bool VkNfiSession::weightsFrozen() const noexcept { return impl_->weightsFrozen; }

Status VkNfiSession::setBackend(Backend backend) {
    switch (backend) {
    case Backend::Auto:
    case Backend::Analytical:
    case Backend::GpuFp16:
    case Backend::GpuDp4a:
    case Backend::GpuCoopMat:
    case Backend::GpuCoopVec:
        break;
    default:
        return Status::error(StatusCode::InvalidArgument,
                             std::string("VkNfiSession: CPU backend ") + backendName(backend) + " is not a GPU backend");
    }
    impl_->requestedBackend = backend;
    // Create the newly selected blend pipeline now (creation failures fall back, see prepareBackend).
    if (impl_->interp.hasWeights) (void)impl_->prepareBackend(impl_->interp);
    if (impl_->extrap.hasWeights) (void)impl_->prepareBackend(impl_->extrap);
    return Status::success();
}

void VkNfiSession::setUseEmaWeights(bool useEma) noexcept {
    impl_->useEmaWeights = useEma;
}

void VkNfiSession::beginFrame(uint32_t frameSlot) noexcept {
    if (impl_->maxFramesInFlight == 0u) return;
    impl_->arena.beginFrame(frameSlot % impl_->arena.frameSlotCount());
    if (impl_->interp.net.has_value()) impl_->interp.net->beginFrame(frameSlot);
    if (impl_->extrap.net.has_value()) impl_->extrap.net->beginFrame(frameSlot);
}

// ===========================================================================
// Stage 1 + 2: Pyramid + SceneCut + HybridOpticalFlow
// ===========================================================================
Status VkNfiSession::recordPrepareFlow(VkCommandBuffer cmd,
                                       const VkFrameInputs& inputs,
                                       const VkStageTimestampSlots* ts) {
    auto& I = *impl_;
    const auto& ctx = I.ctx;
    const uint32_t W = I.width, H = I.height;
    Impl::FrameIdGuard ids{I};
    if (auto st = I.checkFrameInputs(inputs); !st.ok()) {
        return Status::error(st.code, "recordPrepareFlow: " + st.message);
    }

    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 0u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    // 1A: Luma pyramids for I0 & I1 (Full -> 1/4 -> 1/8 -> 1/16)
    auto down4 = [&](BufferSlice srcRgba, BufferSlice dstL4) {
        const std::array<BufferSlice, 2> bufs = {srcRgba, dstL4};
        return I.run(I.kLumaDown4, cmd, bufs, Down4PC{W, H, I.w4, I.h4}, divUp(I.w4, 16u), divUp(I.h4, 16u));
    };
    auto down2 = [&](BufferSlice src, BufferSlice dst, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh) {
        const std::array<BufferSlice, 2> bufs = {src, dst};
        return I.run(I.kLumaDown2, cmd, bufs, Down2PC{sw, sh, dw, dh}, divUp(dw, 16u), divUp(dh, 16u));
    };

    // Streaming reuse, same rule as CpuNfiSession: a pyramid is kept when the host gives the same
    // non-zero frame ID (I1 of the previous pair becomes I0 of this one). The barrier that ends every
    // recording orders these writes after the previous frames' reads.
    const uint64_t id0 = inputs.frameId0;
    const uint64_t id1 = inputs.frameId1;
    if (id0 != 0u && id0 == I.pyrId1 && id0 != I.pyrId0) {
        std::swap(I.luma0_4, I.luma1_4);
        std::swap(I.luma0_8, I.luma1_8);
        std::swap(I.luma0_16, I.luma1_16);
        std::swap(I.pyrId0, I.pyrId1);
    }
    const bool build0 = (id0 == 0u || id0 != I.pyrId0);
    const bool build1 = (id1 == 0u || id1 != I.pyrId1 || id1 == id0);
    if (build0 || build1) {
        if (build0) {
            if (auto st = down4(inputs.color0, I.luma0_4.slice()); !st.ok()) return st;
        }
        if (build1) {
            if (auto st = down4(inputs.color1, I.luma1_4.slice()); !st.ok()) return st;
        }
        ctx.barrierComputeToCompute(cmd);
        if (build0) {
            if (auto st = down2(I.luma0_4.slice(), I.luma0_8.slice(), I.w4, I.h4, I.w8, I.h8); !st.ok()) return st;
        }
        if (build1) {
            if (auto st = down2(I.luma1_4.slice(), I.luma1_8.slice(), I.w4, I.h4, I.w8, I.h8); !st.ok()) return st;
        }
        ctx.barrierComputeToCompute(cmd);
        if (build0) {
            if (auto st = down2(I.luma0_8.slice(), I.luma0_16.slice(), I.w8, I.h8, I.w16, I.h16); !st.ok()) return st;
        }
        if (build1) {
            if (auto st = down2(I.luma1_8.slice(), I.luma1_16.slice(), I.w8, I.h8, I.w16, I.h16); !st.ok()) return st;
        }
        ctx.barrierComputeToCompute(cmd);
        I.pyramidBuilds += (build0 ? 1u : 0u) + (build1 ? 1u : 0u);
    }
    I.pyrId0 = id0;
    I.pyrId1 = (id1 != id0) ? id1 : 0u;

    // 1B: SceneCutDetector (single 64-thread reduction workgroup)
    {
        const std::array<BufferSlice, 5> bufs = {
            I.luma0_16.slice(), I.luma1_16.slice(),
            I.safeSlice(inputs.mv0To1), I.safeSlice(inputs.mv1To0),
            I.sceneCutBuf.slice()
        };
        const auto& sc = I.cfg.sceneCut;
        const SceneCutPC pc{
            W, H, I.w16, I.h16,
            inputs.mv0To1.valid() ? 1u : 0u,
            inputs.mv1To0.valid() ? 1u : 0u,
            sc.meanLumaDiffThresh, sc.warpedLumaSadThresh, sc.rawLumaSadThresh,
            sc.mvDivergenceThresh, sc.mvConsistencyEpsPx, sc.maxSafeMvPx
        };
        if (auto st = I.run(I.kSceneCut, cmd, bufs, pc, 1u, 1u); !st.ok()) return st;
        I.exposureMeasured = true;
    }
    ctx.barrierComputeToCompute(cmd); // the flow kernels read exposureScale

    // 2A: Coarse-to-Fine Photometric Optical Flow (1/16 -> 1/8 -> 1/4)
    const bool hasMv01 = inputs.mv0To1.valid();
    const bool hasMv10 = inputs.mv1To0.valid();
    const auto& ofCfg = I.cfg.opticalFlow;
    const bool refineMv = refinesEngineMotionVectors(ofCfg, hasMv01, hasMv10);
    const bool runPhoto = refineMv || !hasMv01 || !hasMv10;

    if (runPhoto) {
        auto refine = [&](BufferSlice srcL, BufferSlice dstL, uint32_t w, uint32_t h,
                          BufferSlice prevF, uint32_t pw, uint32_t ph, bool hasPrev,
                          BufferSlice geomMv, bool hasGeom, float levelScale, BufferSlice outF) {
            const std::array<BufferSlice, 6> bufs = {srcL, dstL, prevF, geomMv, outF, I.sceneCutBuf.slice()};
            const RefineLevelPC pc{
                w, h, pw, ph, W, H,
                hasPrev ? 1u : 0u, hasGeom ? 1u : 0u,
                ofCfg.searchRadiusCoarse, levelScale, ofCfg.smoothnessWeight, ofCfg.maxFlowPx / levelScale
            };
            return I.run(I.kFlowRefine, cmd, bufs, pc, divUp(w, 16u), divUp(h, 16u));
        };

        // 1/16
        if (auto st = refine(I.luma0_16.slice(), I.luma1_16.slice(), I.w16, I.h16, I.dummyBuf.slice(), 0, 0, false,
                             I.safeSlice(inputs.mv0To1), hasMv01, 16.0f, I.f01_16.slice()); !st.ok()) return st;
        if (auto st = refine(I.luma1_16.slice(), I.luma0_16.slice(), I.w16, I.h16, I.dummyBuf.slice(), 0, 0, false,
                             I.safeSlice(inputs.mv1To0), hasMv10, 16.0f, I.f10_16.slice()); !st.ok()) return st;
        ctx.barrierComputeToCompute(cmd);
        // 1/8
        if (auto st = refine(I.luma0_8.slice(), I.luma1_8.slice(), I.w8, I.h8, I.f01_16.slice(), I.w16, I.h16, true,
                             I.safeSlice(inputs.mv0To1), hasMv01, 8.0f, I.f01_8.slice()); !st.ok()) return st;
        if (auto st = refine(I.luma1_8.slice(), I.luma0_8.slice(), I.w8, I.h8, I.f10_16.slice(), I.w16, I.h16, true,
                             I.safeSlice(inputs.mv1To0), hasMv10, 8.0f, I.f10_8.slice()); !st.ok()) return st;
        ctx.barrierComputeToCompute(cmd);
        // 1/4
        if (auto st = refine(I.luma0_4.slice(), I.luma1_4.slice(), I.w4, I.h4, I.f01_8.slice(), I.w8, I.h8, true,
                             I.safeSlice(inputs.mv0To1), hasMv01, 4.0f, I.f01_4.slice()); !st.ok()) return st;
        if (auto st = refine(I.luma1_4.slice(), I.luma0_4.slice(), I.w4, I.h4, I.f10_8.slice(), I.w8, I.h8, true,
                             I.safeSlice(inputs.mv1To0), hasMv10, 4.0f, I.f10_4.slice()); !st.ok()) return st;
        ctx.barrierComputeToCompute(cmd);
    }

    // 2B: Full-res Depth-Gated Hybrid Flow Fusion (F0->1 and F1->0)
    const bool hasDepth = inputs.depth0.valid() && inputs.depth1.valid();
    auto fuse = [&](BufferSlice colSrc, BufferSlice colDst, BufferSlice zSrc, BufferSlice zDst,
                    BufferSlice geomMv, bool hasGeom, BufferSlice pyr4, BufferSlice outF, BufferSlice outPw) {
        const std::array<BufferSlice, 9> bufs = {
            colSrc, colDst, I.safeSlice(zSrc), I.safeSlice(zDst),
            I.safeSlice(geomMv), pyr4, outF, outPw, I.sceneCutBuf.slice()
        };
        const HybridFusePC pc{
            W, H, I.w4, I.h4,
            hasGeom ? 1u : 0u, hasDepth ? 1u : 0u,
            refineMv ? 1u : 0u,
            ofCfg.photoMargin, ofCfg.maxFlowPx, 0u
        };
        return I.run(I.kFlowFuse, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u));
    };
    if (auto st = fuse(inputs.color0, inputs.color1, inputs.depth0, inputs.depth1,
                       inputs.mv0To1, hasMv01, I.f01_4.slice(), I.rawFlow01(), I.photoW0.slice()); !st.ok()) return st;
    if (auto st = fuse(inputs.color1, inputs.color0, inputs.depth1, inputs.depth0,
                       inputs.mv1To0, hasMv10, I.f10_4.slice(), I.rawFlow10(), I.photoW1.slice()); !st.ok()) return st;
    ctx.barrierComputeToCompute(cmd);

    // 2C: Bidirectional Consistency Gate
    {
        const std::array<BufferSlice, 8> bufs = {
            I.rawFlow01(), I.rawFlow10(),
            I.safeSlice(inputs.mv0To1), I.safeSlice(inputs.mv1To0),
            I.photoW0.slice(), I.photoW1.slice(),
            I.flow01.slice(), I.flow10.slice()
        };
        const FbGatePC pc{W, H, (hasMv01 && hasMv10 && refineMv) ? 1u : 0u, 0u};
        if (auto st = I.run(I.kFlowFbGate, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    }
    ctx.barrierComputeToCompute(cmd);

    // 2D: Final Forward-Backward Consistency Error Maps
    {
        const std::array<BufferSlice, 5> bufs = {
            I.flow01.slice(), I.flow10.slice(), I.fbErr0.slice(), I.fbErr1.slice(),
            I.sceneCutBuf.slice() // unsafeFlowPixels (extrapolation guardrail) and maxFlowMagPx
        };
        const FbErrPC pc{W, H, extrapSafeFlowPx(I.cfg.warp, W), 0u};
        if (auto st = I.run(I.kFlowFbErr, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    }
    ctx.barrierComputeToCompute(cmd);

    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 1u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    ids.recorded = true;
    return Status::success();
}

// ===========================================================================
// Stage 3 + 4 + 5: WarpZ + NeuralBlendAndInpaint (CyNNL inline evaluator) + UI
// ===========================================================================
Status VkNfiSession::recordSynthesizeFrame(VkCommandBuffer cmd,
                                           const VkFrameInputs& inputs,
                                           const FrameGenerateRequest& req,
                                           BufferSlice outColor,
                                           const VkStageTimestampSlots* ts) {
    auto& I = *impl_;
    const auto& ctx = I.ctx;
    const uint32_t W = I.width, H = I.height, N = W * H;
    Impl::FrameIdGuard ids{I}; // the discarded command buffer may hold this pair's recordPrepareFlow
    if (auto st = I.checkFrameInputs(inputs); !st.ok()) {
        return Status::error(st.code, "recordSynthesizeFrame: " + st.message);
    }
    if (auto st = I.checkSlice(outColor, sizeof(Float4), true, "outColor"); !st.ok()) {
        return Status::error(st.code, "recordSynthesizeFrame: " + st.message);
    }
    if (!std::isfinite(req.fraction)) {
        return Status::error(StatusCode::InvalidArgument, "recordSynthesizeFrame: fraction must be finite");
    }
    const uint32_t isExtrap = (req.mode == GenerationMode::Extrapolation) ? 1u : 0u;
    const float frac = (isExtrap == 0u) ? std::clamp(req.fraction, 0.0f, 1.0f)
                                        : std::clamp(req.fraction, 0.0f, 1.5f);

    // --- Stage 3: Deterministic Closest-Z Splat + Bilinear Gather ---
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 2u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    // 3A: Clear Z keys (1D dispatch folded above maxComputeWorkGroupCount[0])
    {
        const std::array<BufferSlice, 4> bufs = {I.zKey0(), I.zKey1(), I.winIdx0.slice(), I.winIdx1.slice()};
        if (auto st = I.runLinear(I.kWarpClear, cmd, bufs, ClearPC{N}, divUp(N, 256u)); !st.ok()) return st;
    }
    ctx.barrierComputeToCompute(cmd);

    const bool hasPrevMv = I.cfg.warp.enableExtrapAccel && inputs.mvPrev1To0.valid();
    // Depth is used only when both frames have it (one real depth against the 0.5 default would
    // make the two warped streams' depths incomparable). Same rule as the CPU warp.
    const bool hasDepth = inputs.depth0.valid() && inputs.depth1.valid();
    auto warpPass = [&](ComputeKernel& k, uint32_t streamIdx) {
        const bool s1 = (streamIdx != 0u);
        const BufferSlice depthSlice = s1 ? inputs.depth1 : inputs.depth0;
        const std::array<BufferSlice, 7> bufs = {
            I.flow01.slice(), I.flow10.slice(),
            I.safeSlice(inputs.mvPrev1To0), I.safeSlice(hasDepth ? depthSlice : BufferSlice{}),
            s1 ? I.fbErr1.slice() : I.fbErr0.slice(),
            s1 ? I.zKey1() : I.zKey0(),
            s1 ? I.winIdx1.slice() : I.winIdx0.slice()
        };
        const WarpSplatPC pc{W, H, hasDepth ? 1u : 0u, isExtrap, streamIdx, hasPrevMv ? 1u : 0u, frac, 0u};
        return I.run(k, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u));
    };

    // 3B: closest key per target pixel (InterlockedMin), both streams
    if (auto st = warpPass(I.kWarpSplat, 0u); !st.ok()) return st;
    if (auto st = warpPass(I.kWarpSplat, 1u); !st.ok()) return st;
    ctx.barrierComputeToCompute(cmd);
    // 3C: unique winner = lowest source index among the sources holding that key
    if (auto st = warpPass(I.kWarpSplatIndex, 0u); !st.ok()) return st;
    if (auto st = warpPass(I.kWarpSplatIndex, 1u); !st.ok()) return st;
    ctx.barrierComputeToCompute(cmd);
    // 3D: per target pixel, the winner's displacement / depth / FB error, bilinear gather, WarpAuxPixel
    // and the analytical visibility the blend reads from warp0.w / warp1.w
    {
        const std::array<BufferSlice, 16> bufs = {
            inputs.color0, inputs.color1,
            I.winIdx0.slice(), I.winIdx1.slice(),
            I.flow01.slice(), I.flow10.slice(), I.safeSlice(inputs.mvPrev1To0),
            I.safeSlice(hasDepth ? inputs.depth0 : BufferSlice{}), I.safeSlice(hasDepth ? inputs.depth1 : BufferSlice{}),
            I.fbErr0.slice(), I.fbErr1.slice(),
            I.photoW0.slice(), I.photoW1.slice(),
            I.warp0.slice(), I.warp1.slice(),
            I.warpAux.slice()
        };
        const GatherPC pc{W, H, hasDepth ? 1u : 0u, isExtrap, hasPrevMv ? 1u : 0u, frac,
                          I.cfg.warp.depthOcclusionEps, 0u};
        if (auto st = I.run(I.kWarpGather, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    }
    ctx.barrierComputeToCompute(cmd);
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 3u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    // --- Stage 4: Fused Single-Pass NeuralBlendAndInpaint ---
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 4u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    Impl::NetSlot& s = I.slot(isExtrap != 0u);
    const Backend backend = I.prepareBackend(s);
    const BlendPC bpc{W, H, isExtrap, 0u, frac, I.cfg.warp.depthOcclusionEps, extrapMaxUnsafePixels(W, H), 0u};

    std::array<BufferSlice, kMaxKernelBuffers> bufs{};
    uint32_t nb = 0;
    for (BufferSlice b : {inputs.color0, inputs.color1, I.warp0.slice(), I.warp1.slice(),
                          I.warpAux.slice(), I.sceneCutBuf.slice(), outColor}) {
        bufs[nb++] = b;
    }

    Status blendSt = Status::success();
    if (backend == Backend::Analytical) {
        blendSt = I.run(I.kBlendAnalytical, cmd, std::span<const BufferSlice>(bufs.data(), nb), bpc,
                        divUp(W, 16u), divUp(H, 16u));
    } else if (backend == Backend::GpuCoopMat) {
        const auto& net = *s.net;
        const auto& mlpCfg = net.config().mlp;
        bufs[nb++] = net.mlpLayerDescsBuffer();
        bufs[nb++] = net.mlpFp16WeightsBuffer(I.useEmaWeights);
        const BlendCoopMatPC pc{
            W, H, isExtrap, mlpCfg.hiddenLayers + 1u, mlpCfg.hiddenWidth,
            frac, I.cfg.warp.depthOcclusionEps, extrapMaxUnsafePixels(W, H),
            mlpCfg.leakyReluAlpha, mlpCfg.softplusBeta, mlpCfg.safeExpMaxLog, 0u
        };
        blendSt = I.runLinear(s.blendCoopMat, cmd, std::span<const BufferSlice>(bufs.data(), nb), pc, divUp(N, 32u));
    } else {
        // FP16 / DP4a / CoopVec: CyNNL inline contract = descriptor + InlineInferBindings::forPath().
        const bool ema = I.useEmaWeights;
        bufs[nb++] = (ema ? s.descEma : s.descMaster).slice();
        const auto& nb11 = ema ? s.bindEma : s.bindMaster;
        const InlinePath path = (backend == Backend::GpuDp4a) ? InlinePath::Dp4a
                              : (backend == Backend::GpuCoopVec) ? InlinePath::CoopVec
                              : InlinePath::Fp16;
        for (const BufferSlice& b : nb11.forPath(path)) {
            bufs[nb++] = I.safeSlice(b); // e.g. empty grid tables of the Identity encoding
        }
        const std::span<const BufferSlice> view(bufs.data(), nb);
        if (backend == Backend::GpuCoopVec) {
            blendSt = I.run(s.blendCoopVec, cmd, view, bpc, divUp(W, 8u), divUp(H, 8u));
        } else if (backend == Backend::GpuDp4a) {
            blendSt = I.run(s.blendDp4a, cmd, view, bpc, divUp(W, 16u), divUp(H, 16u));
        } else {
            blendSt = I.run(s.blendFp16, cmd, view, bpc, divUp(W, 16u), divUp(H, 16u));
        }
    }
    if (!blendSt.ok()) return blendSt;

    ctx.barrierComputeToCompute(cmd);
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 5u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    // --- Stage 5: Separate UI / HUD Composite ---
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 6u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    if (inputs.uiOverlay.valid()) {
        const std::array<BufferSlice, 2> ub = {outColor, inputs.uiOverlay};
        const UiCompositePC pc{W, H, inputs.uiPremultiplied ? 1u : 0u, 0u};
        if (auto st = I.run(I.kUiComposite, cmd, ub, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
        ctx.barrierComputeToCompute(cmd);
    }
    if (ts && ts->profiler) ts->profiler->writeTimestamp(cmd, ts->baseQuery + 7u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    ids.recorded = true;
    return Status::success();
}

Status VkNfiSession::recordGenerateFrame(VkCommandBuffer cmd,
                                         const VkFrameInputs& inputs,
                                         const FrameGenerateRequest& req,
                                         BufferSlice outColor,
                                         const VkStageTimestampSlots* ts) {
    if (auto st = recordPrepareFlow(cmd, inputs, ts); !st.ok()) return st;
    return recordSynthesizeFrame(cmd, inputs, req, outColor, ts);
}

Status VkNfiSession::recordGenerateMultiFrame(VkCommandBuffer cmd,
                                              const VkFrameInputs& inputs,
                                              GenerationMode mode,
                                              FrameMultiplier multiplier,
                                              std::span<const BufferSlice> outColors) {
    const auto fracs = multiplierFractions(multiplier);
    if (outColors.size() < fracs.size()) {
        return Status::error(StatusCode::InvalidArgument, "recordGenerateMultiFrame: not enough output buffers");
    }
    if (auto st = recordPrepareFlow(cmd, inputs, nullptr); !st.ok()) return st;
    for (size_t k = 0; k < fracs.size(); ++k) {
        if (auto st = recordSynthesizeFrame(cmd, inputs, {mode, fracs[k]}, outColors[k], nullptr); !st.ok()) return st;
    }
    return Status::success();
}

// ===========================================================================
// End-to-End GPU Training Step (CyNNL split training API)
// ===========================================================================
Status VkNfiSession::recordTrainStepFromWarp(VkCommandBuffer cmd,
                                             BufferSlice warp0Buf,
                                             BufferSlice warp1Buf,
                                             BufferSlice auxBuf,
                                             BufferSlice gtColorBuf,
                                             float tOrDt,
                                             GenerationMode mode,
                                             const NfiLossConfig& lossCfg,
                                             const NfiTrainStepOptions& options) {
    auto& I = *impl_;
    if (!I.enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainStepFromWarp: session created without enableTraining");
    }
    if (I.weightsFrozen) return Status::success(); // setWeightsFrozen: nothing changes
    const uint32_t W = options.width != 0u ? options.width : I.width;
    const uint32_t H = options.height != 0u ? options.height : I.height;
    const uint64_t pixels = static_cast<uint64_t>(W) * H;
    if (pixels > static_cast<uint64_t>(I.width) * I.height) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordTrainStepFromWarp: options.width * height exceeds the session's pixel count");
    }
    if (!std::isfinite(options.exposureScale)) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainStepFromWarp: exposureScale must be finite");
    }
    for (const auto& [slice, bytes, name] : {std::tuple{warp0Buf, VkDeviceSize{sizeof(Float4)}, "warp0"},
                                             std::tuple{warp1Buf, VkDeviceSize{sizeof(Float4)}, "warp1"},
                                             std::tuple{auxBuf, VkDeviceSize{sizeof(WarpAuxPixel)}, "aux"},
                                             std::tuple{gtColorBuf, VkDeviceSize{sizeof(Float4)}, "gtColor"}}) {
        if (auto st = I.checkSlice(slice, bytes, true, name, pixels); !st.ok()) {
            return Status::error(st.code, "recordTrainStepFromWarp: " + st.message);
        }
    }
    if (!std::isfinite(tOrDt) || !(lossCfg.charbonnierEps > 0.0f) || !std::isfinite(lossCfg.charbonnierEps)) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainStepFromWarp: tOrDt must be finite and charbonnierEps > 0");
    }
    const auto& ctx = I.ctx;
    const auto& tbl = ctx.table();
    const uint32_t N = static_cast<uint32_t>(pixels);
    const bool isExtrap = (mode == GenerationMode::Extrapolation);
    Impl::NetSlot& s = I.slot(isExtrap);
    if (!s.net.has_value() || !s.hasWeights) { // prepareNetwork alone leaves the weights undefined
        return Status::error(StatusCode::InvalidArgument, "recordTrainStepFromWarp: upload a network for this mode first");
    }
    auto& net = *s.net;
    const BufferSlice logits = net.trainOutputsBuffer();

    const TrainNfiPC pc{
        W, H, isExtrap ? 1u : 0u,
        tOrDt, I.cfg.warp.depthOcclusionEps,
        lossCfg.charbonnierEps, lossCfg.spatialGradWeight,
        lossCfg.disocclusionBoost, lossCfg.shadowReflBoost,
        // Without an explicit scale: the one of the last recordPrepareFlow, 1 when there was none.
        options.exposureScale > 0.0f ? options.exposureScale : (I.exposureMeasured ? 0.0f : 1.0f)
    };
    const std::array<BufferSlice, 11> bufs = {
        warp0Buf, warp1Buf, auxBuf, gtColorBuf,
        logits,
        I.trainFeatBuf.slice(),
        I.trainReconBuf.slice(),
        I.trainOutGradBuf.slice(),
        I.trainLossU32Buf.slice(),
        I.trainCtxBuf.slice(),
        I.sceneCutBuf.slice()
    };

    // Zero the loss accumulator. Prior readers/writers (previous step's atomics, loss readback copy)
    // must finish first, and the fill must be visible to the atomics (fixes the 0.2-era race).
    ctx.memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    tbl.vkCmdFillBuffer(cmd, I.trainLossU32Buf.handle(), 0, 16, 0u);
    ctx.barrierTransferToCompute(cmd);

    // 1. Extract 32-dim features
    if (auto st = I.run(I.kTrainExtract, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    // 2. Forward pass (master weights) into trainOutputsBuffer(). CyNNL's entry barrier covers the
    //    feature writes, its exit barrier (setSyncScope) the reads below.
    if (auto st = net.recordTrainForward(cmd, I.trainFeatBuf.slice(), {}, N, 0u); !st.ok()) return st;
    // 3. Reconstruct I_hat(z) (needed for the 4-neighbor spatial gradient loss). The blend contexts
    //    written in step 1 are covered by CyNNL's exit barrier like the features.
    if (auto st = I.run(I.kTrainRecon, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    ctx.barrierComputeToCompute(cmd);
    // 4. Exact analytical dL_pixel/dz + mean loss
    if (auto st = I.run(I.kTrainGrad, cmd, bufs, pc, divUp(W, 16u), divUp(H, 16u)); !st.ok()) return st;
    // 5. Backprop + optimizer + EMA with dL/dz = grad / N (mean loss). Non-finite steps are skipped by CyNNL.
    if (auto st = net.recordTrainBackward(cmd, I.trainFeatBuf.slice(), I.trainOutGradBuf.slice(), N, 0u,
                                          1.0f / static_cast<float>(N));
        !st.ok()) {
        return st;
    }
    s.trainedOnGpu = true;
    return Status::success();
}

Status VkNfiSession::recordTrainLossReadback(VkCommandBuffer cmd, BufferSlice dst) const {
    const auto& I = *impl_;
    if (!I.enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainLossReadback: session created without enableTraining");
    }
    if (!dst.valid() || dst.size < sizeof(float) || (dst.offset % 4u) != 0u) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainLossReadback: dst must hold 4 bytes at a 4-byte offset");
    }
    I.ctx.barrierComputeToTransfer(cmd);
    const VkBufferCopy cp{0, dst.offset, sizeof(float)};
    I.ctx.table().vkCmdCopyBuffer(cmd, I.trainLossU32Buf.handle(), dst.buffer, 1, &cp);
    I.ctx.barrierToHost(cmd);
    return Status::success();
}

// ===========================================================================
// Readback & Inspection
// ===========================================================================
Status VkNfiSession::recordSceneCutStatsReadback(VkCommandBuffer cmd, BufferSlice dst) const {
    static_assert(kSceneCutStatsBytes == sizeof(SceneCutGpuStruct));
    const auto& I = *impl_;
    if (cmd == VK_NULL_HANDLE || !dst.valid() || dst.size < kSceneCutStatsBytes || (dst.offset % 4u) != 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordSceneCutStatsReadback: dst must hold kSceneCutStatsBytes at a 4-byte offset");
    }
    I.ctx.barrierComputeToTransfer(cmd);
    const VkBufferCopy cp{0, dst.offset, sizeof(SceneCutGpuStruct)};
    I.ctx.table().vkCmdCopyBuffer(cmd, I.sceneCutBuf.handle(), dst.buffer, 1, &cp);
    I.ctx.barrierToHost(cmd);
    return Status::success();
}

Result<SceneCutStats> VkNfiSession::decodeSceneCutStats(const void* data, uint64_t bytes) {
    if (data == nullptr || bytes < kSceneCutStatsBytes) {
        return Status::error(StatusCode::InvalidArgument, "decodeSceneCutStats: need kSceneCutStatsBytes bytes");
    }
    SceneCutGpuStruct raw{};
    std::memcpy(&raw, data, sizeof(raw));
    SceneCutStats out{};
    out.meanLuma0 = raw.meanLuma0;
    out.meanLuma1 = raw.meanLuma1;
    out.meanLumaDiff = raw.meanLumaDiff;
    out.rawLumaSad = raw.rawLumaSad;
    out.warpedLumaSad = raw.warpedLumaSad;
    out.mvDivergence = raw.mvDivergence;
    out.maxFlowMagPx = raw.maxFlowMagPx;
    out.isSceneCut = (raw.isSceneCut != 0u);
    out.exposureScale = raw.exposureScale;
    out.unsafeFlowPixels = raw.unsafeFlowPixels;
    return out;
}

BufferSlice VkNfiSession::lastFlow0To1Buffer() const noexcept { return impl_->flow01.slice(); }
BufferSlice VkNfiSession::lastFlow1To0Buffer() const noexcept { return impl_->flow10.slice(); }
BufferSlice VkNfiSession::lastFbErr0Buffer() const noexcept { return impl_->fbErr0.slice(); }
BufferSlice VkNfiSession::lastFbErr1Buffer() const noexcept { return impl_->fbErr1.slice(); }
BufferSlice VkNfiSession::lastWarp0Buffer() const noexcept { return impl_->warp0.slice(); }
BufferSlice VkNfiSession::lastWarp1Buffer() const noexcept { return impl_->warp1.slice(); }
BufferSlice VkNfiSession::lastWarpAuxBuffer() const noexcept { return impl_->warpAux.slice(); }
BufferSlice VkNfiSession::lastTrainOutputGradBuffer() const noexcept { return impl_->trainOutGradBuf.slice(); }

uint32_t VkNfiSession::width() const noexcept { return impl_->width; }
uint32_t VkNfiSession::height() const noexcept { return impl_->height; }
Backend VkNfiSession::activeBackend() const noexcept {
    const auto& I = *impl_;
    if (I.interp.net.has_value() && I.interp.hasWeights) return I.resolveFor(I.interp, I.requestedBackend);
    if (I.extrap.net.has_value() && I.extrap.hasWeights) return I.resolveFor(I.extrap, I.requestedBackend);
    return Backend::Analytical; // no network yet: every frame uses the analytical blend
}
Backend VkNfiSession::activeBackend(NfiNetworkSlot slot) const noexcept {
    const auto& I = *impl_;
    const auto& s = I.slot(isExtrapSlot(slot));
    return I.resolveFor(s, I.requestedBackend);
}
const cynnl::vk::VkNetwork* VkNfiSession::network(NfiNetworkSlot slot) const noexcept {
    const auto& s = impl_->slot(isExtrapSlot(slot));
    return s.net.has_value() ? &*s.net : nullptr;
}
bool     VkNfiSession::hasInterpNetwork() const noexcept { return impl_->interp.hasWeights; }
bool     VkNfiSession::hasExtrapNetwork() const noexcept { return impl_->extrap.hasWeights; }
uint32_t VkNfiSession::pyramidBuildCount() const noexcept { return impl_->pyramidBuilds; }
uint64_t VkNfiSession::allocatedDeviceMemoryBytes() const noexcept {
    uint64_t total = impl_->allocatedDeviceBytes;
    if (impl_->interp.net.has_value()) total += impl_->interp.net->allocatedDeviceMemoryBytes();
    if (impl_->extrap.net.has_value()) total += impl_->extrap.net->allocatedDeviceMemoryBytes();
    return total;
}

} // namespace cynfi::vk
