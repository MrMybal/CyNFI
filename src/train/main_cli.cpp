// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/format.hpp"
#include "cynfi/train/trainer.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

void printUsage() {
    std::cout
        << "CyNFI Trainer CLI (100% C++20 + CyNNL 0.3)\n"
        << "Usage: cynfi-train [options]\n"
        << "  --backend auto|gpu|cpu      Training backend (default: auto)\n"
        << "  --mode    interp|extrap|both Generation mode(s) to train (default: both)\n"
        << "  --preset  tiny|balanced|ultra MLP preset (default: balanced)\n"
        << "  --epochs  <N>               Training epochs (default: 20)\n"
        << "  --seqs    <N>               Number of 3D sequences (default: 6)\n"
        << "  --val-seqs <N>              Held-out validation sequences, 0 = none (default: 2)\n"
        << "  --width   <W>               Training frame width (default: 256)\n"
        << "  --height  <H>               Training frame height (default: 144)\n"
        << "  --scales  <a,b,...>         Resolution scales, sequence s uses scale s % n (default: 1)\n"
        << "  --lr      <F>               Adam learning rate (default: 0.004)\n"
        << "  --device  <I>               Vulkan GPU index (default: -1 auto)\n"
        << "  --out     <path.cynfi>      Output .cynfi file (default: cynfi_model.cynfi)\n";
}

// Whole-string integer in [lo, hi] (no exception, no silent truncation of "12abc" or "-1").
template <typename T>
std::optional<T> parseInt(const std::string& v, T lo, T hi) {
    T out{};
    const auto* end = v.data() + v.size();
    const auto [p, ec] = std::from_chars(v.data(), end, out);
    if (ec != std::errc{} || p != end || out < lo || out > hi) return std::nullopt;
    return out;
}

std::optional<float> parsePositiveFloat(const std::string& v) {
    float out = 0.0f;
    const auto* end = v.data() + v.size();
    const auto [p, ec] = std::from_chars(v.data(), end, out);
    if (ec != std::errc{} || p != end || !std::isfinite(out) || !(out > 0.0f)) return std::nullopt;
    return out;
}

// Comma separated list of positive numbers ("1,2,4").
std::optional<std::vector<float>> parseScales(const std::string& v) {
    std::vector<float> out;
    size_t begin = 0;
    while (true) {
        const size_t comma = v.find(',', begin);
        const auto s = parsePositiveFloat(v.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin));
        if (!s) return std::nullopt;
        out.push_back(*s);
        if (comma == std::string::npos) return out;
        begin = comma + 1u;
    }
}

} // namespace

int main(int argc, char** argv) {
    cynfi::NfiTrainConfig cfg{};
    cfg.trainWidth = 256;
    cfg.trainHeight = 144;
    cfg.epochs = 20;
    bool trainBoth = true;
    std::filesystem::path outPath = "cynfi_model.cynfi";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            printUsage();
            return 0;
        } else if (arg == "--backend") {
            const auto v = needVal("--backend");
            if (v == "auto") cfg.backend = cynfi::TrainBackend::Auto;
            else if (v == "cpu") cfg.backend = cynfi::TrainBackend::Cpu;
            else if (v == "gpu") cfg.backend = cynfi::TrainBackend::Gpu;
            else { std::cerr << "Unknown backend: " << v << "\n"; return 1; }
        } else if (arg == "--mode") {
            const auto v = needVal("--mode");
            if (v == "interp") { cfg.mode = cynfi::GenerationMode::Interpolation; trainBoth = false; }
            else if (v == "extrap") { cfg.mode = cynfi::GenerationMode::Extrapolation; trainBoth = false; }
            else if (v == "both") { trainBoth = true; }
            else { std::cerr << "Unknown mode: " << v << "\n"; return 1; }
        } else if (arg == "--preset") {
            const auto v = needVal("--preset");
            if (v == "tiny") cfg.preset = cynfi::NfiPreset::Tiny;
            else if (v == "balanced") cfg.preset = cynfi::NfiPreset::Balanced;
            else if (v == "ultra") cfg.preset = cynfi::NfiPreset::Ultra;
            else { std::cerr << "Unknown preset: " << v << "\n"; return 1; }
        } else if (arg == "--epochs" || arg == "--seqs" || arg == "--width" || arg == "--height") {
            const std::string v = needVal(arg.c_str());
            // Frames up to 8192x8192; at least one epoch / sequence.
            const uint32_t hi = (arg == "--width" || arg == "--height") ? 8192u : 1000000u;
            const auto n = parseInt<uint32_t>(v, 1u, hi);
            if (!n) {
                std::cerr << "Invalid value for " << arg << ": '" << v << "' (integer in [1, " << hi << "])\n";
                return 1;
            }
            if (arg == "--epochs") cfg.epochs = *n;
            else if (arg == "--seqs") cfg.numSequences = *n;
            else if (arg == "--width") cfg.trainWidth = *n;
            else cfg.trainHeight = *n;
        } else if (arg == "--val-seqs") {
            const std::string v = needVal("--val-seqs");
            const auto n = parseInt<uint32_t>(v, 0u, 1000000u);
            if (!n) {
                std::cerr << "Invalid value for --val-seqs: '" << v << "' (integer in [0, 1000000])\n";
                return 1;
            }
            cfg.numValidationSequences = *n;
        } else if (arg == "--scales") {
            const std::string v = needVal("--scales");
            auto scales = parseScales(v);
            if (!scales) {
                std::cerr << "Invalid value for --scales: '" << v << "' (comma separated numbers > 0, e.g. 1,2,4)\n";
                return 1;
            }
            cfg.resolutionScales = std::move(*scales);
        } else if (arg == "--lr") {
            const std::string v = needVal("--lr");
            const auto lr = parsePositiveFloat(v);
            if (!lr) {
                std::cerr << "Invalid value for --lr: '" << v << "' (finite, > 0)\n";
                return 1;
            }
            cfg.learningRate = *lr;
        } else if (arg == "--device") {
            const std::string v = needVal("--device");
            const auto d = parseInt<int32_t>(v, -1, 255);
            if (!d) {
                std::cerr << "Invalid value for --device: '" << v << "' (-1 = auto, or a GPU index)\n";
                return 1;
            }
            cfg.gpuDeviceIndex = *d;
        } else if (arg == "--out") {
            outPath = needVal("--out");
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 1;
        }
    }

    cfg.pipeline.preset = cfg.preset;
    cynfi::NfiModelPackage pkg{};
    pkg.config = cfg.pipeline;

    auto runMode = [&](cynfi::GenerationMode m) -> int {
        cfg.mode = m;
        std::cout << "=== Training CyNFI (" << cynfi::modeName(m)
                  << ", preset=" << cynfi::presetName(cfg.preset)
                  << ", ";
        for (size_t i = 0; i < cfg.resolutionScales.size(); ++i) {
            const auto size = cynfi::scaledTrainFrameSize(cfg, cfg.resolutionScales[i]);
            std::cout << (i ? " + " : "") << size.width << "x" << size.height;
        }
        std::cout << ", epochs=" << cfg.epochs << ") ===\n";
        auto res = cynfi::trainNfiModel(cfg);
        if (!res.ok()) {
            std::cerr << "Training failed: " << res.status().message << "\n";
            return 1;
        }
        auto& [net, rep] = res.value();
        std::cout << std::fixed << std::setprecision(3)
                  << "  Backend:    " << rep.deviceName << " (" << rep.elapsedSec << " s)\n"
                  << "  Loss:       " << rep.initialLoss << " -> " << rep.finalLoss << "\n"
                  << "  Train set:  Analytical " << rep.trainAnalyticalEval.psnr << " dB  vs  CyNFI Neural "
                  << rep.trainNeuralEval.psnr << " dB\n"
                  << (rep.validationSamples > 0 ? "  Held-out (" + std::to_string(rep.validationSamples) + " samples):\n"
                                                : std::string("  (no held-out set: metrics below are on the training set)\n"))
                  << "  Global:     Analytical " << rep.analyticalEval.psnr << " dB (SSIM " << rep.analyticalEval.ssim
                  << ")  vs  CyNFI Neural " << rep.neuralEval.psnr << " dB (SSIM " << rep.neuralEval.ssim << ")\n"
                  << "  Disocc:     Analytical " << rep.disoccAnalytical.psnr << " dB  vs  CyNFI Neural "
                  << rep.disoccNeural.psnr << " dB\n"
                  << "  Shadow/Ref: Analytical " << rep.shadowAnalytical.psnr << " dB  vs  CyNFI Neural "
                  << rep.shadowNeural.psnr << " dB\n";

        if (m == cynfi::GenerationMode::Interpolation) {
            pkg.interpNetwork = std::move(net);
        } else {
            pkg.extrapNetwork = std::move(net);
        }
        return 0;
    };

    if (trainBoth) {
        if (runMode(cynfi::GenerationMode::Interpolation) != 0) return 1;
        if (runMode(cynfi::GenerationMode::Extrapolation) != 0) return 1;
    } else {
        if (runMode(cfg.mode) != 0) return 1;
    }

    auto st = cynfi::saveCynfiFile(pkg, outPath);
    if (!st.ok()) {
        std::cerr << "Failed saving " << outPath << ": " << st.message << "\n";
        return 1;
    }
    std::cout << "Saved .cynfi model to " << outPath << "\n";
    return 0;
}
