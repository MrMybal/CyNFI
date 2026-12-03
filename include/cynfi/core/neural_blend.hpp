// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"
#include "cynfi/core/warp.hpp"
#include "cynnl/core/network.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace cynfi {

// Lower bound of charbonnierEps^2 (CPU and nfi_train_kernels.slang): eps = 0 would make the
// Charbonnier derivative diff / sqrt(diff^2 + eps^2) evaluate 0/0 on exact pixels.
inline constexpr float kNfiMinCharbonnierEps2 = 1e-12f;

struct NfiLossConfig {
    float charbonnierEps       = 1e-3f;
    float spatialGradWeight    = 0.25f;
    float disocclusionBoost    = 3.0f; // Extra weight on disoccluded / hole pixels
    float shadowReflBoost      = 2.0f; // Extra weight where photometry diverges (shadow/reflection)
};

// Per-pixel 3x3 reconstruction context (shared by inference, analytical fallback, and exact backprop)
struct PixelBlendContext {
    Float3 c0Safe{};                        // Validated I0 / BG-inpaint color candidate
    Float3 c1Safe{};                        // Validated I1 / BG-inpaint color candidate
    std::array<Float3, 9> tapColors{};      // Neighbor tap colors (tap 4 filled by (1-m)*c0 + m*c1)
    std::array<float, 9>  tapMaskBias{};    // 0.0 for valid BG-compatible taps, -10.0 for masked taps
    float analyticalVis = 0.5f;             // Analytical prior visibility m in [0, 1]
    float importanceWeight = 1.0f;          // Training loss weight omega(q)
    bool  isHole = false;
};

// Build the exact 32-dim local multi-scale (1x/2x/4x) feature vector AND 3x3 blend context for pixel (x, y).
void extractPixelFeaturesAndContext(const WarpResult& warp,
                                    uint32_t x,
                                    uint32_t y,
                                    float tOrDt,
                                    GenerationMode mode,
                                    const WarpConfig& warpCfg,
                                    const NfiLossConfig& lossCfg,
                                    std::span<float, kNfiFeatureDim> outFeatures,
                                    PixelBlendContext& outCtx) noexcept;

// Evaluate exact energy-conserving reconstruction from 10 raw MLP logits:
//   m = sigmoid(z[0])
//   w = softmax(z[1..9] + tapMaskBias)  (sum(w) == 1)
//   I_hat = w[4]*((1-m)*c0 + m*c1) + sum_{j!=4} w[j]*tapColors[j]
[[nodiscard]] Float3 reconstructFromLogits(const PixelBlendContext& ctx,
                                           std::span<const float, kNfiOutputDim> logits,
                                           float* outVis = nullptr,
                                           std::array<float, 9>* outWeights = nullptr) noexcept;

// Evaluate Analytical 0-ms-AI fallback for a full frame (same API for Interp & Extrap).
void runAnalyticalBlendCpu(const WarpResult& warp,
                           float tOrDt,
                           GenerationMode mode,
                           const WarpConfig& warpCfg,
                           std::span<Float4> outColor);

// Evaluate Neural Blend & Inpaint on CPU using a CyNNL CpuNetwork.
void runNeuralBlendCpu(const WarpResult& warp,
                       float tOrDt,
                       GenerationMode mode,
                       const WarpConfig& warpCfg,
                       const cynnl::CpuNetwork& net,
                       bool useEmaWeights,
                       cynnl::CpuPrecisionMode precision,
                       std::span<Float4> outColor);

// ---------------------------------------------------------------------------
// Exact Differentiable Custom Loss & Output Gradient for CyNNL 0.3 split training
// ---------------------------------------------------------------------------
// Given full-frame MLP logits [W*H*10], ground-truth color [W*H], and warp buffers:
//   1) Reconstructs I_hat(z) for all pixels
//   2) Evaluates L_total = mean_pixel(L_charbonnier + L_spatial_grad)
//   3) Writes the EXACT analytical gradient g[p,k] = d(sum_pixel L)/dz[p,k] (NOT divided by N)
// Feed g to CyNNL with gradScale = 1/N (dL_total/dz = g / N):
//   CpuNetwork::trainStepFromOutputGrad(features, g, N, 0, 1.0f / N, loss)    (CPU)
//   VkNetwork::recordTrainBackward(cmd, features, gBuf, N, 0, 1.0f / N)      (GPU)
struct NfiLossResult {
    double totalLoss      = 0.0; // Mean scalar loss over W*H pixels
    double charbonnierLoss = 0.0;
    double spatialGradLoss = 0.0;
};

[[nodiscard]] NfiLossResult computeNfiOutputGradCpu(
    const WarpResult& warp,
    std::span<const float> logits,      // [W*H*10]
    std::span<const Float4> gtColor,    // [W*H]
    float tOrDt,
    GenerationMode mode,
    const WarpConfig& warpCfg,
    const NfiLossConfig& lossCfg,
    std::span<float> outGrad = {},      // Optional [W*H*10]: d(sum_pixel L)/dz (divide by N for the mean)
    std::span<Float4> outRecon = {});   // Optional [W*H]: reconstructed image I_hat

// Pixel contexts of a whole frame (row-major, W*H). They depend only on the warp, the fraction and
// the configs, never on the network weights: a trainer computes them once per sample and reuses them.
void extractFrameBlendContexts(const WarpResult& warp,
                               float tOrDt,
                               GenerationMode mode,
                               const WarpConfig& warpCfg,
                               const NfiLossConfig& lossCfg,
                               std::span<PixelBlendContext> outContexts,
                               std::span<float> outFeatures = {}); // Optional [W*H*kNfiFeatureDim]

// Same loss and gradient as computeNfiOutputGradCpu, from precomputed contexts.
[[nodiscard]] NfiLossResult computeNfiOutputGradFromContextsCpu(
    std::span<const PixelBlendContext> contexts, // [W*H] from extractFrameBlendContexts
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,
    std::span<const Float4> gtColor,
    const NfiLossConfig& lossCfg,
    std::span<float> outGrad = {},
    std::span<Float4> outRecon = {});

// Finite-difference gradient check verifying computeNfiOutputGradCpu (g / N) against central
// differences of the mean loss.
struct GradCheckReport {
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint32_t checkedParams = 0;
    bool passed = false;
};

[[nodiscard]] GradCheckReport verifyOutputGradientsFiniteDiff(
    const WarpResult& warp,
    std::span<const float> logits,
    std::span<const Float4> gtColor,
    float tOrDt,
    GenerationMode mode,
    const WarpConfig& warpCfg,
    const NfiLossConfig& lossCfg,
    float eps = 1e-3f,
    double relTol = 2e-2);

} // namespace cynfi
