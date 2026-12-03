// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/session.hpp"
#include "cynfi/train/trainer.hpp"

#include <doctest/doctest.h>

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
