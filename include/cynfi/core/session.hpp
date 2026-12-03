// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/format.hpp"
#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/optical_flow.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/types.hpp"
#include "cynfi/core/ui_composite.hpp"
#include "cynfi/core/warp.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cynfi {

struct CpuNfiSessionCreateInfo {
    NfiPipelineConfig config{};
    Backend backend = Backend::Auto; // Auto (CpuFp32), Analytical, CpuFp32, CpuFp16, CpuDp4a
    bool useEmaWeights = true;
};

struct FrameGenerateRequest {
    GenerationMode mode = GenerationMode::Interpolation;
    float fraction      = 0.5f; // Interpolation: t in [0, 1]; Extrapolation: dt in [0, 1.5] (finite)
};

struct FrameGenerateDiagnostics {
    SceneCutStats sceneCut{};
    bool          usedSceneCutFallback = false;
    bool          usedExtrapGuardrail  = false;
    Backend       activeBackend        = Backend::Analytical;
};

class CpuNfiSession {
public:
    static Result<CpuNfiSession> create(const CpuNfiSessionCreateInfo& info);
    static Result<CpuNfiSession> createFromModel(NfiModelPackage pkg,
                                                 Backend backend = Backend::Auto,
                                                 bool useEmaWeights = true);

    // Rejects networks CyNFI cannot evaluate (validateNfiNetworkConfig: 32 inputs, 10 outputs, 1 network).
    [[nodiscard]] Status setInterpNetwork(cynnl::CpuNetwork net);
    [[nodiscard]] Status setExtrapNetwork(cynnl::CpuNetwork net);
    // Auto, Analytical, CpuFp32, CpuFp16 or CpuDp4a (Gpu* backends are refused).
    [[nodiscard]] Status setBackend(Backend backend) noexcept;
    void setUseEmaWeights(bool useEma) noexcept { useEmaWeights_ = useEma; }

    [[nodiscard]] const NfiPipelineConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] const std::optional<cynnl::CpuNetwork>& interpNetwork() const noexcept { return interpNet_; }
    [[nodiscard]] const std::optional<cynnl::CpuNetwork>& extrapNetwork() const noexcept { return extrapNet_; }

    // Generate a single frame at arbitrary continuous fraction t (Interpolation) or dt (Extrapolation).
    // The fraction must be finite; it is clamped to [0, 1] (Interp) or [0, 1.5] (Extrap) like the
    // Vulkan session. Optional input spans must be empty or hold width*height elements.
    [[nodiscard]] Status generateFrame(const CpuFrameInputs& inputs,
                                       const FrameGenerateRequest& req,
                                       std::span<Float4> outColor,
                                       FrameGenerateDiagnostics* outDiag = nullptr);

    // Multi-Frame generation (X2 -> 1 frame, X3 -> 2 frames, X4 -> 3 frames) reusing pyramid & hybrid flow!
    [[nodiscard]] Status generateMultiFrame(const CpuFrameInputs& inputs,
                                            GenerationMode mode,
                                            FrameMultiplier multiplier,
                                            std::vector<std::vector<Float4>>& outFrames,
                                            FrameGenerateDiagnostics* outDiag = nullptr);

    // Inspect last intermediate buffers (useful for parity tests & diagnostics / PPM visualization)
    [[nodiscard]] const LumaPyramid&      lastPyr0() const noexcept { return pyr0_; }
    [[nodiscard]] const LumaPyramid&      lastPyr1() const noexcept { return pyr1_; }
    [[nodiscard]] const HybridFlowResult& lastFlow() const noexcept { return flow_; }
    [[nodiscard]] const WarpResult&       lastWarp() const noexcept { return warp_; }
    // Luma pyramids built since creation (2 per frame pair without frame IDs, fewer when
    // CpuFrameInputs::frameId0/1 let the session reuse them).
    [[nodiscard]] uint32_t pyramidBuildCount() const noexcept { return pyramidBuilds_; }

private:
    // Stages 1-5 for every fraction (pyramid, scene cut and flow computed once per frame pair).
    Status runPipeline(const CpuFrameInputs& inputs,
                       GenerationMode mode,
                       std::span<const float> fractions,
                       std::span<const std::span<Float4>> outputs,
                       FrameGenerateDiagnostics* outDiag);

    NfiPipelineConfig cfg_{};
    Backend backend_ = Backend::Auto;
    bool useEmaWeights_ = true;

    std::optional<cynnl::CpuNetwork> interpNet_;
    std::optional<cynnl::CpuNetwork> extrapNet_;

    // Reusable scratch buffers
    LumaPyramid pyr0_{};
    LumaPyramid pyr1_{};
    // Frame IDs and size the pyramids were built for (0 = not reusable), see CpuFrameInputs::frameId0.
    uint64_t pyrId0_ = 0;
    uint64_t pyrId1_ = 0;
    uint32_t pyrW_ = 0;
    uint32_t pyrH_ = 0;
    uint32_t pyramidBuilds_ = 0;
    HybridFlowResult flow_{};
    WarpResult warp_{};
};

} // namespace cynfi
