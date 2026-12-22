// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cynfi {

using StatusCode = cynnl::StatusCode;
using Status     = cynnl::Status;
template <typename T>
using Result     = cynnl::Result<T>;

// ---------------------------------------------------------------------------
// Core NFI Dimensions (aligned to 16 for CyNNL CoopMat/CoopVec)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kNfiFeatureDim = 32u; // 1x/2x/4x local warped & mask features
inline constexpr uint32_t kNfiOutputDim  = 10u; // 1 visibility logit + 9 (3x3) kernel logits

// ---------------------------------------------------------------------------
// Modes, Multipliers, Presets, and Execution Backends
// ---------------------------------------------------------------------------
enum class GenerationMode : uint8_t {
    Interpolation = 0, // (I0, I1) -> I_t,     t  in (0, 1)
    Extrapolation = 1  // (I0, I1) -> I_{1+dt}, dt > 0 (zero added latency)
};

enum class FrameMultiplier : uint8_t {
    X2 = 2, // {0.5}
    X3 = 3, // {1/3, 2/3}
    X4 = 4  // {0.25, 0.5, 0.75}
};

enum class NfiPreset : uint8_t {
    Tiny     = 0, // 2 hidden layers x 16 width (ARM64 / iGPU ultra-low budget)
    Balanced = 1, // 2 hidden layers x 32 width (Default 1080p/1440p < 1-1.5ms RTX 3090)
    Ultra    = 2  // 3 hidden layers x 64 width (CyNNL-aligned high-quality disocclusion & x4)
};

enum class Backend : uint8_t {
    Auto       = 0, // Best available neural backend (CoopVec > CoopMat > FP16 on GPU; Fp32 on CPU)
    Analytical = 1, // 0 ms AI analytical fallback (Soft-Z + flow consistency + depth-aware BG inpaint)
    CpuFp32    = 2,
    CpuFp16    = 3,
    CpuDp4a    = 4,
    GpuFp16    = 5,
    GpuDp4a    = 6,
    GpuCoopMat = 7,
    GpuCoopVec = 8
};

// Returns standard fractional timestamps t (for Interp) or dt (for Extrap) for X2/X3/X4.
[[nodiscard]] inline std::vector<float> multiplierFractions(FrameMultiplier mult) {
    switch (mult) {
    case FrameMultiplier::X2: return {0.5f};
    case FrameMultiplier::X3: return {1.0f / 3.0f, 2.0f / 3.0f};
    case FrameMultiplier::X4: return {0.25f, 0.5f, 0.75f};
    }
    return {0.5f};
}

[[nodiscard]] inline const char* presetName(NfiPreset preset) noexcept {
    switch (preset) {
    case NfiPreset::Tiny:     return "tiny";
    case NfiPreset::Balanced: return "balanced";
    case NfiPreset::Ultra:    return "ultra";
    }
    return "balanced";
}

[[nodiscard]] inline const char* modeName(GenerationMode mode) noexcept {
    return (mode == GenerationMode::Interpolation) ? "interp" : "extrap";
}

[[nodiscard]] inline const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::Auto:       return "Auto";
    case Backend::Analytical: return "Analytical";
    case Backend::CpuFp32:    return "CpuFp32";
    case Backend::CpuFp16:    return "CpuFp16";
    case Backend::CpuDp4a:    return "CpuDp4a";
    case Backend::GpuFp16:    return "GpuFp16";
    case Backend::GpuDp4a:    return "GpuDp4a";
    case Backend::GpuCoopMat: return "GpuCoopMat";
    case Backend::GpuCoopVec: return "GpuCoopVec";
    }
    return "Unknown";
}

// Builds the CyNNL 0.3 NetworkConfig for a given preset (hidden widths 16/32/64: every inline path, CoopVec included).
[[nodiscard]] inline cynnl::NetworkConfig makeNfiNetworkConfig(NfiPreset preset,
                                                               uint64_t seed = 42ull,
                                                               float learningRate = 3e-3f) {
    cynnl::NetworkConfig cfg{};
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(kNfiFeatureDim);
    cfg.mlp.outputDim = kNfiOutputDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::LeakyReLU;
    cfg.mlp.outputActivation = cynnl::Activation::None; // Exact custom-loss pseudo-target injection
    cfg.mlp.leakyReluAlpha = 0.01f;
    cfg.mlp.useBias = true;

    switch (preset) {
    case NfiPreset::Tiny:
        cfg.mlp.hiddenLayers = 2;
        cfg.mlp.hiddenWidth  = 16;
        break;
    case NfiPreset::Balanced:
        cfg.mlp.hiddenLayers = 2;
        cfg.mlp.hiddenWidth  = 32;
        break;
    case NfiPreset::Ultra:
        cfg.mlp.hiddenLayers = 3;
        cfg.mlp.hiddenWidth  = 64; // CyNNL 0.3: multiple of 16 in [16, 128]
        break;
    }

    cfg.loss = cynnl::LossType::External; // CyNNL 0.3: dL/dz supplied by computeNfiOutputGradCpu / mainComputeNfiOutputGrad
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.weightDecay = 1e-5f;
    cfg.optimizer.lossScale = 128.0f; // Prevents FP16 subnormal underflow on AMD/TensorCore CoopMat training!
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.98f;
    cfg.ema.biasCorrectedWarmup = true;
    cfg.networkCount = 1;
    cfg.seed = seed;
    return cfg;
}

// ---------------------------------------------------------------------------
// Basic Math & Pixel Types (16-byte / 8-byte aligned to match Slang float4/float2)
// ---------------------------------------------------------------------------
struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Float4 {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;
};

static_assert(sizeof(Float2) == 8);
static_assert(sizeof(Float4) == 16);

[[nodiscard]] inline float rgbToLuma(const Float4& c) noexcept {
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

// ---------------------------------------------------------------------------
// Shared numeric conventions (mirrored in shaders/public/cynfi.slang)
// ---------------------------------------------------------------------------
// Engine motion vectors are clamped to +-kMaxMotionVectorPx and NaN/Inf become 0, so a corrupt
// vector can neither poison the flow nor overflow the float -> int conversions of the splat.
inline constexpr float kMaxMotionVectorPx = 8192.0f;
// Feature/blend colors are clamped to this HDR ceiling (largest finite fp16 is 65504), so the
// FP16/DP4a/CoopVec/CoopMat paths cannot overflow to Inf on bright HDR highlights.
inline constexpr float kMaxFeatureColor = 65000.0f;
// Exposure normalisation (computeExposureScale): the photometric thresholds and the network inputs are
// tuned for frames at this luma level (the synthetic training scene's). Each frame pair is brought to it
// by one scale, kept in [1 / kMaxExposureScale, kMaxExposureScale]. Output colours are never rescaled.
inline constexpr float kExposureRefLuma  = 0.40f;
inline constexpr float kMaxExposureScale = 1.0e4f;
// The scene-cut statistics average the 1/16 luma limited to this many exposure-normalised units, five
// times the reference level: ordinary images stay below it, and a sun or a muzzle flash of thousands
// of units, a few cells wide, no longer decides alone for the whole frame.
inline constexpr float kSceneCutMaxLuma  = 2.0f;

[[nodiscard]] inline Float2 sanitizeMotionVector(Float2 v) noexcept {
    const auto fix = [](float c) {
        return std::isfinite(c) ? std::clamp(c, -kMaxMotionVectorPx, kMaxMotionVectorPx) : 0.0f;
    };
    return {fix(v.x), fix(v.y)};
}

// Round half up, identical on CPU and GPU (floor(x + 0.5)); std::lround / Slang round() differ on .5.
[[nodiscard]] inline int32_t roundHalfUp(float x) noexcept {
    return static_cast<int32_t>(std::floor(x + 0.5f));
}

// ---------------------------------------------------------------------------
// Pipeline Configuration (serializable into .cynfi CONF section)
// ---------------------------------------------------------------------------
// The luma thresholds are relative to the exposure-normalised pair (see kExposureRefLuma), so they do
// not depend on the units or the exposure of the host's colours.
struct SceneCutConfig {
    float meanLumaDiffThresh  = 0.16f; // |mean(Y0) - mean(Y1)|
    float warpedLumaSadThresh = 0.14f; // mean(|Y0 - Y1(p + mv)|)
    float rawLumaSadThresh    = 0.22f; // mean(|Y0 - Y1|) when paired with high MV divergence
    float mvDivergenceThresh  = 0.35f; // fraction of divergent 1/16 blocks
    float mvConsistencyEpsPx  = 8.0f;  // pixel threshold for forward-backward divergence
    float maxSafeMvPx         = 256.0f;
};

struct OpticalFlowConfig {
    bool  enablePhotometricRefinement = true;
    // false: when the engine supplies motion vectors in both directions, use them as they are. Much
    // faster, but moving shadows and reflections then follow the geometry. Without engine vectors in
    // both directions the photometric flow always runs.
    bool  refineEngineMotionVectors   = true;
    int32_t searchRadiusCoarse        = 2;     // Search window [-r, +r]^2 at 1/16, 1/8, 1/4
    float photoMargin                 = 0.045f;// Photometric SAD improvement required over engine MV
    float smoothnessWeight            = 0.002f;// Small flow magnitude/regularization weight
    float maxFlowPx                   = 160.0f;
};

struct WarpConfig {
    float depthOcclusionEps = 0.015f; // Depth difference threshold distinguishing FG vs BG
    // Extrapolation guardrail: the frame falls back to I1 when more than 1 % of its pixels (one corrupt
    // vector does not count) move by more than this, in pixels of a 1920 pixel wide frame. The limit
    // follows the width: 140 is 93 px at 1280 and 280 px at 3840. See extrapSafeFlowPx.
    float extrapMaxSafeFlowPx = 140.0f;
    bool  enableExtrapAccel = true;   // Use optional mvPrev1To0 acceleration when supplied
};

// Extrapolation guardrail of a width x height frame: triggered when more than extrapMaxUnsafePixels
// pixels move by more than extrapSafeFlowPx (their 99th percentile is above the limit).
[[nodiscard]] inline float extrapSafeFlowPx(const WarpConfig& cfg, uint32_t width) noexcept {
    return cfg.extrapMaxSafeFlowPx * (static_cast<float>(width) / 1920.0f);
}
[[nodiscard]] inline uint32_t extrapMaxUnsafePixels(uint32_t width, uint32_t height) noexcept {
    return static_cast<uint32_t>(static_cast<uint64_t>(width) * height / 100u);
}

struct NfiPipelineConfig {
    NfiPreset        preset = NfiPreset::Balanced;
    SceneCutConfig   sceneCut{};
    OpticalFlowConfig opticalFlow{};
    WarpConfig       warp{};
};

// Largest accepted OpticalFlowConfig::searchRadiusCoarse ((2r+1)^2 SAD candidates per pixel and level).
inline constexpr int32_t kMaxSearchRadiusCoarse = 8;

[[nodiscard]] inline bool isValidPreset(uint32_t preset) noexcept {
    return preset <= static_cast<uint32_t>(NfiPreset::Ultra);
}

// Whether engine motion vectors are refined photometrically (same rule on the CPU and the GPU).
[[nodiscard]] inline bool refinesEngineMotionVectors(const OpticalFlowConfig& cfg, bool hasMv0To1,
                                                     bool hasMv1To0) noexcept {
    return cfg.enablePhotometricRefinement && (cfg.refineEngineMotionVectors || !hasMv0To1 || !hasMv1To0);
}

// Rejects configurations the CPU and GPU pipelines cannot run safely (NaN thresholds, a negative
// or huge search radius, an unknown preset). Used by both sessions and by the .cynfi loader.
[[nodiscard]] inline Status validatePipelineConfig(const NfiPipelineConfig& cfg) {
    const auto finiteNonNeg = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    const auto finitePos    = [](float v) { return std::isfinite(v) && v > 0.0f; };
    if (!isValidPreset(static_cast<uint32_t>(cfg.preset))) {
        return Status::error(StatusCode::InvalidArgument, "Unknown NfiPreset");
    }
    const SceneCutConfig& sc = cfg.sceneCut;
    if (!finiteNonNeg(sc.meanLumaDiffThresh) || !finiteNonNeg(sc.warpedLumaSadThresh) ||
        !finiteNonNeg(sc.rawLumaSadThresh) || !finiteNonNeg(sc.mvDivergenceThresh) ||
        !finitePos(sc.mvConsistencyEpsPx) || !finitePos(sc.maxSafeMvPx)) {
        return Status::error(StatusCode::InvalidArgument,
                             "SceneCutConfig thresholds must be finite and >= 0 (eps/maxSafeMv > 0)");
    }
    const OpticalFlowConfig& of = cfg.opticalFlow;
    if (of.searchRadiusCoarse < 0 || of.searchRadiusCoarse > kMaxSearchRadiusCoarse) {
        return Status::error(StatusCode::InvalidArgument, "OpticalFlowConfig::searchRadiusCoarse must be in [0, 8]");
    }
    if (!finiteNonNeg(of.photoMargin) || !finiteNonNeg(of.smoothnessWeight) || !finitePos(of.maxFlowPx)) {
        return Status::error(StatusCode::InvalidArgument,
                             "OpticalFlowConfig weights must be finite and >= 0 (maxFlowPx > 0)");
    }
    if (!finiteNonNeg(cfg.warp.depthOcclusionEps) || !finitePos(cfg.warp.extrapMaxSafeFlowPx)) {
        return Status::error(StatusCode::InvalidArgument,
                             "WarpConfig thresholds must be finite (depthOcclusionEps >= 0, extrapMaxSafeFlowPx > 0)");
    }
    return Status::success();
}

// A CyNNL network usable by CyNFI: valid CyNNL 0.3 config, 32 inputs -> 10 logits, one network.
// The hidden width/layers come from the model (any CyNNL-valid MLP works on the FP16 paths;
// CoopMat/CoopVec eligibility is decided separately by the Vulkan session).
[[nodiscard]] inline Status validateNfiNetworkConfig(const cynnl::NetworkConfig& cfg) {
    if (Status st = cynnl::validateNetworkConfig(cfg); !st.ok()) {
        return Status::error(st.code, "Invalid CyNNL network configuration: " + st.message);
    }
    if (cfg.encoding.inputDim != kNfiFeatureDim) {
        return Status::error(StatusCode::Unsupported, "NFI network must take 32 input features");
    }
    if (cfg.mlp.outputDim != kNfiOutputDim) {
        return Status::error(StatusCode::Unsupported, "NFI network must produce 10 output logits");
    }
    if (cfg.networkCount != 1u) {
        return Status::error(StatusCode::Unsupported, "NFI network must have networkCount == 1");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// CPU Image / Frame Input Views (non-owning spans)
// ---------------------------------------------------------------------------
struct CpuFrameInputs {
    uint32_t width  = 0;
    uint32_t height = 0;

    std::span<const Float4> color0;       // Required: I0 [W*H]
    std::span<const Float4> color1;       // Required: I1 [W*H]
    std::span<const float>  depth0;       // Optional: linear [0=near, 1=far] [W*H]
    std::span<const float>  depth1;       // Optional: linear [0=near, 1=far] [W*H]
    std::span<const Float2> mv0To1;       // Optional: pixel displacement I0 -> I1 [W*H]
    std::span<const Float2> mv1To0;       // Optional: pixel displacement I1 -> I0 [W*H]
    std::span<const Float2> mvPrev1To0;   // Optional: previous frame's I0 -> I_{-1} (for Extrap accel)
    std::span<const Float4> uiOverlay;    // Optional: UI/HUD RGBA overlay [W*H]
    bool                    uiPremultiplied = false;

    // Optional caller IDs of color0 / color1 (0 = unknown, never reused). An ID must name one image
    // content: when frameId0 equals the previous call's frameId1 (streaming (I0,I1) -> (I1,I2)),
    // or a call repeats the same IDs, the session reuses the luma pyramids it already built.
    uint64_t frameId0 = 0;
    uint64_t frameId1 = 0;
};

// ---------------------------------------------------------------------------
// Image Quality Metrics & PPM Export
// ---------------------------------------------------------------------------
struct QualityMetrics {
    double mse  = 0.0;
    double psnr = 0.0;
    double ssim = 0.0;
    uint32_t pixelCount = 0;
};

[[nodiscard]] QualityMetrics computeImageMetrics(std::span<const Float4> pred,
                                                 std::span<const Float4> gt,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 std::span<const uint8_t> regionMask = {});

[[nodiscard]] Status writePpm(const std::filesystem::path& path,
                              std::span<const Float4> rgba,
                              uint32_t width,
                              uint32_t height);

} // namespace cynfi
