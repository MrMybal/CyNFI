// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/session.hpp"
#include "cynfi/train/trainer.hpp"

#include <doctest/doctest.h>

#include <limits>
#include <vector>

TEST_CASE("Training datasets mix the requested resolutions") {
    cynfi::NfiTrainConfig cfg{};
    cfg.trainWidth = 48;
    cfg.trainHeight = 27;
    cfg.numSequences = 3;
    cfg.numValidationSequences = 1;
    cfg.resolutionScales = {1.0f, 2.0f};
    cfg.verbose = false;

    const auto train = cynfi::buildSyntheticTrainDataset(cfg);
    REQUIRE(train.size() == 15u); // 3 windows x 5 fractions, scales 1, 2, 1
    for (size_t i = 0; i < train.size(); ++i) {
        const uint32_t s = (i / 5u) % 2u == 0u ? 1u : 2u;
        CHECK(train[i].warp.width == 48u * s);
        CHECK(train[i].warp.height == 27u * s);
        CHECK(train[i].gtColor.size() == static_cast<size_t>(48u * s) * (27u * s));
        CHECK(train[i].warp.exposureScale > 0.0f);
    }
    // The held-out window is evaluated at both scales.
    const auto val = cynfi::buildSyntheticValidationDataset(cfg);
    REQUIRE(val.size() == 10u);
    CHECK(val.front().warp.width == 48u);
    CHECK(val.back().warp.width == 96u);

    SUBCASE("CPU training accepts samples of different sizes") {
        cfg.backend = cynfi::TrainBackend::Cpu;
        cfg.preset = cynfi::NfiPreset::Tiny;
        cfg.epochs = 3;
        auto res = cynfi::trainNfiModel(cfg);
        REQUIRE(res.ok());
        CHECK(res.value().second.finalLoss < res.value().second.initialLoss);
        CHECK(res.value().second.validationSamples == 10u);
    }
    SUBCASE("invalid scales are refused") {
        cfg.backend = cynfi::TrainBackend::Cpu;
        for (const auto& bad : {std::vector<float>{}, std::vector<float>{1.0f, 0.0f}, std::vector<float>{-1.0f},
                                std::vector<float>{std::numeric_limits<float>::quiet_NaN()}, std::vector<float>{1.0e6f}}) {
            cfg.resolutionScales = bad;
            CHECK_FALSE(cynfi::trainNfiModel(cfg).ok());
            CHECK(cynfi::buildSyntheticTrainDataset(cfg).empty());
        }
    }
}

TEST_CASE("CPU End-to-End Training converges on Interpolation and Extrapolation") {
    cynfi::NfiTrainConfig cfg{};
    cfg.backend = cynfi::TrainBackend::Cpu;
    cfg.preset = cynfi::NfiPreset::Tiny;
    cfg.trainWidth = 64;
    cfg.trainHeight = 36;
    cfg.numSequences = 2;
    cfg.epochs = 8;
    cfg.learningRate = 8e-3f;
    cfg.verbose = false;

    SUBCASE("Interpolation CPU training convergence") {
        cfg.mode = cynfi::GenerationMode::Interpolation;
        auto res = cynfi::trainNfiModel(cfg);
        REQUIRE(res.ok());
        const auto& [net, rep] = res.value();
        INFO("Interp CPU train: loss " << rep.initialLoss << " -> " << rep.finalLoss
             << " | Analytical=" << rep.analyticalEval.psnr << " dB | Neural=" << rep.neuralEval.psnr << " dB");
        CHECK(rep.finalLoss < rep.initialLoss);
        CHECK(rep.neuralEval.psnr > 26.0);
    }

    SUBCASE("Extrapolation CPU training convergence") {
        cfg.mode = cynfi::GenerationMode::Extrapolation;
        auto res = cynfi::trainNfiModel(cfg);
        REQUIRE(res.ok());
        const auto& [net, rep] = res.value();
        INFO("Extrap CPU train: loss " << rep.initialLoss << " -> " << rep.finalLoss
             << " | Analytical=" << rep.analyticalEval.psnr << " dB | Neural=" << rep.neuralEval.psnr << " dB");
        CHECK(rep.finalLoss < rep.initialLoss);
        CHECK(rep.neuralEval.psnr > 24.0);
    }
}
