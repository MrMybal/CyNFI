// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/session.hpp"

#include <algorithm>
#include <utility>
#include <cmath>

namespace cynfi {

namespace {

bool isCpuBackend(Backend b) noexcept {
    switch (b) {
    case Backend::Auto:
    case Backend::Analytical:
    case Backend::CpuFp32:
    case Backend::CpuFp16:
    case Backend::CpuDp4a:
        return true;
    default:
        return false;
    }
}

template <typename T>
bool optionalSpanOk(std::span<const T> s, size_t n) noexcept {
    return s.empty() || s.size() >= n;
}

// Every required span must cover W*H pixels; an optional span is either empty or full-size
// (a short optional span used to be silently ignored, which hid caller bugs).
Status validateFrameInputs(const CpuFrameInputs& in) {
    const size_t N = static_cast<size_t>(in.width) * in.height;
    if (in.width == 0u || in.height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Frame width and height must be > 0");
    }
    if (in.color0.size() < N || in.color1.size() < N) {
        return Status::error(StatusCode::InvalidArgument, "color0/color1 must hold width*height pixels");
    }
    if (!optionalSpanOk(in.depth0, N) || !optionalSpanOk(in.depth1, N)) {
        return Status::error(StatusCode::InvalidArgument, "depth0/depth1 must be empty or hold width*height values");
    }
    if (!optionalSpanOk(in.mv0To1, N) || !optionalSpanOk(in.mv1To0, N) || !optionalSpanOk(in.mvPrev1To0, N)) {
        return Status::error(StatusCode::InvalidArgument,
                             "mv0To1/mv1To0/mvPrev1To0 must be empty or hold width*height vectors");
    }
    if (!optionalSpanOk(in.uiOverlay, N)) {
        return Status::error(StatusCode::InvalidArgument, "uiOverlay must be empty or hold width*height pixels");
    }
    return Status::success();
}

// Same rule as the Vulkan session: finite, then clamped to [0, 1] (Interp) or [0, 1.5] (Extrap).
Result<float> sanitizeFraction(GenerationMode mode, float fraction) {
    if (!std::isfinite(fraction)) {
        return Status::error(StatusCode::InvalidArgument, "fraction must be finite");
    }
    return (mode == GenerationMode::Interpolation) ? std::clamp(fraction, 0.0f, 1.0f)
                                                   : std::clamp(fraction, 0.0f, 1.5f);
}

Status validateCpuNetwork(const cynnl::CpuNetwork& net) {
    return validateNfiNetworkConfig(net.config());
}

} // namespace

Result<CpuNfiSession> CpuNfiSession::create(const CpuNfiSessionCreateInfo& info) {
    if (!isCpuBackend(info.backend)) {
        return Status::error(StatusCode::InvalidArgument,
                             "CpuNfiSession accepts Auto, Analytical, CpuFp32, CpuFp16 or CpuDp4a");
    }
    if (Status st = validatePipelineConfig(info.config); !st.ok()) {
        return st;
    }
    CpuNfiSession s{};
    s.cfg_ = info.config;
    s.backend_ = info.backend;
    s.useEmaWeights_ = info.useEmaWeights;
    return s;
}

Result<CpuNfiSession> CpuNfiSession::createFromModel(NfiModelPackage pkg,
                                                     Backend backend,
                                                     bool useEmaWeights) {
    CpuNfiSessionCreateInfo info{};
    info.config = pkg.config;
    info.backend = backend;
    info.useEmaWeights = useEmaWeights;
    auto res = create(info);
    if (!res.ok()) {
        return res;
    }
    if (pkg.interpNetwork.has_value()) {
        if (Status st = res.value().setInterpNetwork(std::move(*pkg.interpNetwork)); !st.ok()) return st;
    }
    if (pkg.extrapNetwork.has_value()) {
        if (Status st = res.value().setExtrapNetwork(std::move(*pkg.extrapNetwork)); !st.ok()) return st;
    }
    return res;
}

Status CpuNfiSession::setInterpNetwork(cynnl::CpuNetwork net) {
    if (Status st = validateCpuNetwork(net); !st.ok()) return st;
    interpNet_ = std::move(net);
    return Status::success();
}

Status CpuNfiSession::setExtrapNetwork(cynnl::CpuNetwork net) {
    if (Status st = validateCpuNetwork(net); !st.ok()) return st;
    extrapNet_ = std::move(net);
    return Status::success();
}

Status CpuNfiSession::setBackend(Backend backend) noexcept {
    if (!isCpuBackend(backend)) {
        return Status::error(StatusCode::InvalidArgument,
                             "CpuNfiSession accepts Auto, Analytical, CpuFp32, CpuFp16 or CpuDp4a");
    }
    backend_ = backend;
    return Status::success();
}

Status CpuNfiSession::runPipeline(const CpuFrameInputs& inputs,
                                  GenerationMode mode,
                                  std::span<const float> fractions,
                                  std::span<const std::span<Float4>> outputs,
                                  FrameGenerateDiagnostics* outDiag) {
    const size_t N = static_cast<size_t>(inputs.width) * inputs.height;
    FrameGenerateDiagnostics diag{};

    // Stage 1: Luma pyramid (1/4 -> 1/8 -> 1/16) & Scene Cut Detection, once per real frame pair.
    // Streaming reuse: a pyramid is kept when the caller gives the same non-zero frame ID for the
    // same frame size (I1 of the previous pair becomes I0 of this one).
    const bool sameSize = pyrW_ == inputs.width && pyrH_ == inputs.height;
    const uint64_t id0 = inputs.frameId0;
    const uint64_t id1 = inputs.frameId1;
    if (sameSize && id0 != 0u && id0 == pyrId1_ && id0 != pyrId0_) {
        std::swap(pyr0_, pyr1_);
        std::swap(pyrId0_, pyrId1_);
    }
    if (!(sameSize && id0 != 0u && id0 == pyrId0_)) {
        buildLumaPyramidCpu(inputs.color0, inputs.width, inputs.height, pyr0_);
        ++pyramidBuilds_;
    }
    if (!(sameSize && id1 != 0u && id1 == pyrId1_ && id1 != id0)) {
        buildLumaPyramidCpu(inputs.color1, inputs.width, inputs.height, pyr1_);
        ++pyramidBuilds_;
    }
    pyrId0_ = id0;
    pyrId1_ = (id1 != id0) ? id1 : 0u;
    pyrW_ = inputs.width;
    pyrH_ = inputs.height;
    diag.sceneCut = detectSceneCutCpu(pyr0_, pyr1_, inputs.mv0To1, inputs.mv1To0, cfg_.sceneCut);

    // Stage 2: Hybrid Optical Flow (Geometric MV + Coarse-to-Fine Photometric Flow). Computed before
    // the extrapolation guardrail so it also covers inputs without engine motion vectors.
    if (!diag.sceneCut.isSceneCut) {
        computeHybridOpticalFlowCpu(inputs, pyr0_, pyr1_, cfg_.opticalFlow, flow_);
        diag.sceneCut.maxFlowMagPx = std::max(diag.sceneCut.maxFlowMagPx, flow_.maxFlowMagPx);
        diag.sceneCut.unsafeFlowPixels = countFlowAbove(flow_, extrapSafeFlowPx(cfg_.warp, inputs.width));
    }

    const bool extrapGuardrail =
        (mode == GenerationMode::Extrapolation) &&
        (diag.sceneCut.unsafeFlowPixels > extrapMaxUnsafePixels(inputs.width, inputs.height));

    if (diag.sceneCut.isSceneCut || extrapGuardrail) {
        diag.usedSceneCutFallback = diag.sceneCut.isSceneCut;
        diag.usedExtrapGuardrail = extrapGuardrail;
        diag.activeBackend = Backend::Analytical;
        for (size_t k = 0; k < fractions.size(); ++k) {
            const auto src = (mode == GenerationMode::Interpolation && fractions[k] < 0.5f)
                                 ? inputs.color0
                                 : inputs.color1;
            std::copy_n(src.begin(), N, outputs[k].begin());
            if (!inputs.uiOverlay.empty()) {
                compositeUiCpu(outputs[k], inputs.uiOverlay, inputs.width, inputs.height, inputs.uiPremultiplied);
            }
        }
        if (outDiag) *outDiag = diag;
        return Status::success();
    }

    const auto& activeNet = (mode == GenerationMode::Interpolation) ? interpNet_ : extrapNet_;
    const bool useAnalytical = (backend_ == Backend::Analytical) || !activeNet.has_value();
    cynnl::CpuPrecisionMode prec = cynnl::CpuPrecisionMode::Fp32;
    if (useAnalytical) {
        diag.activeBackend = Backend::Analytical;
    } else if (backend_ == Backend::CpuFp16) {
        prec = cynnl::CpuPrecisionMode::Fp16Emulated;
        diag.activeBackend = Backend::CpuFp16;
    } else if (backend_ == Backend::CpuDp4a) {
        prec = cynnl::CpuPrecisionMode::Int8Dp4aEmulated;
        diag.activeBackend = Backend::CpuDp4a;
    } else {
        diag.activeBackend = Backend::CpuFp32;
    }

    for (size_t k = 0; k < fractions.size(); ++k) {
        // Stage 3: Z-Aware Warping
        if (mode == GenerationMode::Interpolation) {
            bidirWarpZCpu(inputs, flow_, fractions[k], cfg_.warp, warp_);
        } else {
            extrapWarpZCpu(inputs, flow_, fractions[k], cfg_.warp, warp_);
        }

        // Stage 4: Neural Blend & Inpaint OR Analytical Fallback
        if (useAnalytical) {
            runAnalyticalBlendCpu(warp_, fractions[k], mode, cfg_.warp, outputs[k]);
        } else {
            runNeuralBlendCpu(warp_, fractions[k], mode, cfg_.warp, *activeNet, useEmaWeights_, prec, outputs[k]);
        }

        // Stage 5: Separate UI / HUD Composite
        if (!inputs.uiOverlay.empty()) {
            compositeUiCpu(outputs[k], inputs.uiOverlay, inputs.width, inputs.height, inputs.uiPremultiplied);
        }
    }

    if (outDiag) *outDiag = diag;
    return Status::success();
}

Status CpuNfiSession::generateFrame(const CpuFrameInputs& inputs,
                                    const FrameGenerateRequest& req,
                                    std::span<Float4> outColor,
                                    FrameGenerateDiagnostics* outDiag) {
    if (Status st = validateFrameInputs(inputs); !st.ok()) return st;
    const size_t N = static_cast<size_t>(inputs.width) * inputs.height;
    if (outColor.size() < N) {
        return Status::error(StatusCode::InvalidArgument, "outColor must hold width*height pixels");
    }
    auto frac = sanitizeFraction(req.mode, req.fraction);
    if (!frac.ok()) return frac.status();

    const float f = frac.value();
    const std::span<Float4> out = outColor.first(N);
    return runPipeline(inputs, req.mode, std::span<const float>(&f, 1),
                       std::span<const std::span<Float4>>(&out, 1), outDiag);
}

Status CpuNfiSession::generateMultiFrame(const CpuFrameInputs& inputs,
                                         GenerationMode mode,
                                         FrameMultiplier multiplier,
                                         std::vector<std::vector<Float4>>& outFrames,
                                         FrameGenerateDiagnostics* outDiag) {
    if (Status st = validateFrameInputs(inputs); !st.ok()) return st;
    const size_t N = static_cast<size_t>(inputs.width) * inputs.height;

    const std::vector<float> fracs = multiplierFractions(multiplier);
    outFrames.resize(fracs.size());
    std::vector<std::span<Float4>> outs(fracs.size());
    for (size_t k = 0; k < fracs.size(); ++k) {
        outFrames[k].resize(N);
        outs[k] = outFrames[k];
    }
    return runPipeline(inputs, mode, fracs, outs, outDiag);
}

} // namespace cynfi
