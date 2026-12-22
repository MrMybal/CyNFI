// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/format.hpp"
#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynfi/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cynfi {

enum class TrainBackend : uint8_t {
    Auto = 0, // GPU Vulkan if available, else CPU
    Cpu  = 1,
    Gpu  = 2
};

struct NfiTrainConfig {
    GenerationMode mode      = GenerationMode::Interpolation;
    NfiPreset      preset    = NfiPreset::Balanced;
    TrainBackend   backend   = TrainBackend::Auto;

    uint32_t trainWidth      = 192;
    uint32_t trainHeight     = 108;
    // Frame sizes to train on, as multiples of trainWidth x trainHeight: sequence s uses scale
    // s % size(), every held-out window is evaluated at each scale. The network looks at a few pixels
    // around the output pixel, so what it learns at one resolution does not transfer to a much higher
    // one: cover the resolutions the model will run at.
    std::vector<float> resolutionScales = {1.0f};
    uint32_t numSequences    = 6;     // Distinct animated time windows (I0, I1, GT)
    uint32_t numValidationSequences = 2; // Held-out windows (never trained on) used for the reported metrics
    uint32_t epochs          = 12;    // Passes over dataset
    float    learningRate    = 4e-3f;
    uint64_t seed            = 42ull;
    int32_t  gpuDeviceIndex  = -1;    // -1 = auto (prefer discrete GPU)
    bool     verbose         = true;

    NfiPipelineConfig pipeline{};
    NfiLossConfig     loss{};
};

struct NfiTrainSample {
    WarpResult          warp;
    std::vector<Float4> gtColor;
    std::vector<uint8_t> disoccMask;
    std::vector<uint8_t> shadowReflMask;
    float               fraction = 0.5f;
    GenerationMode      mode     = GenerationMode::Interpolation;
};

struct NfiTrainReport {
    TrainBackend   usedBackend    = TrainBackend::Cpu;
    std::string    deviceName     = "CPU";
    double         initialLoss    = 0.0;
    double         finalLoss      = 0.0;
    QualityMetrics analyticalEval{};
    QualityMetrics neuralEval{};
    QualityMetrics disoccAnalytical{};
    QualityMetrics disoccNeural{};
    QualityMetrics shadowAnalytical{};
    QualityMetrics shadowNeural{};
    QualityMetrics trainAnalyticalEval{}; // Same metrics on the training windows (overfitting check)
    QualityMetrics trainNeuralEval{};
    uint32_t       validationSamples = 0; // 0 => the eval fields above fall back to the training set
    double         elapsedSec     = 0.0;
};

// Frame size of a resolution scale (rounded, at least 1x1).
struct NfiTrainFrameSize {
    uint32_t width  = 0;
    uint32_t height = 0;
};
[[nodiscard]] NfiTrainFrameSize scaledTrainFrameSize(const NfiTrainConfig& cfg, float scale) noexcept;

// Build a synthetic 3D training dataset covering X2/X3/X4 fractions (0.25, 0.33, 0.5, 0.67, 0.75)
[[nodiscard]] std::vector<NfiTrainSample> buildSyntheticTrainDataset(const NfiTrainConfig& cfg);

// Held-out validation windows: numValidationSequences windows that start after every training
// window has ended (no GT frame is shared with the training set).
[[nodiscard]] std::vector<NfiTrainSample> buildSyntheticValidationDataset(const NfiTrainConfig& cfg);

// End-to-end C++20 trainer (CPU, or Vulkan GPU through cynfi/train/trainer_gpu.hpp when CYNFI_HAS_VULKAN).
// Trains the requested mode (Interpolation or Extrapolation) and returns the trained CpuNetwork + metrics.
[[nodiscard]] Result<std::pair<cynnl::CpuNetwork, NfiTrainReport>> trainNfiModel(const NfiTrainConfig& cfg);

} // namespace cynfi
