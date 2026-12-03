// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/optical_flow.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynfi/core/warp.hpp"

#include <doctest/doctest.h>

TEST_CASE("Finite-Difference Gradient Check on computeNfiOutputGradCpu (Interpolation + Extrapolation)") {
    // Small 12x8 synthetic warp patch containing both valid, disoccluded, and hole pixels!
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 12;
    sc.height = 8;
    sc.includeHud = false;

    const auto f0 = cynfi::renderSyntheticScene3D(0.4f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.4f, sc);
    const auto gtInterp = cynfi::renderSyntheticScene3D(0.9f, sc);
    const auto gtExtrap = cynfi::renderSyntheticScene3D(1.9f, sc);

    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;
    in.depth0 = f0.depth;
    in.depth1 = f1.depth;
    in.mv0To1 = f0.mvToNext;
    in.mv1To0 = f1.mvToPrev;

    cynfi::LumaPyramid p0{}, p1{};
    cynfi::buildLumaPyramidCpu(in.color0, sc.width, sc.height, p0);
    cynfi::buildLumaPyramidCpu(in.color1, sc.width, sc.height, p1);

    cynfi::HybridFlowResult flow{};
    cynfi::OpticalFlowConfig flowCfg{};
    cynfi::computeHybridOpticalFlowCpu(in, p0, p1, flowCfg, flow);

    cynfi::WarpConfig warpCfg{};
    cynfi::NfiLossConfig lossCfg{};
    lossCfg.charbonnierEps = 1e-2f; // Smooth curvature for crisp central finite-diff verification
    lossCfg.spatialGradWeight = 0.25f;

    cynnl::Rng rng(12345);
    std::vector<float> logits(static_cast<size_t>(sc.width) * sc.height * cynfi::kNfiOutputDim);
    for (float& z : logits) {
        z = rng.nextUniform(-1.5f, 1.5f);
    }

    SUBCASE("Interpolation mode") {
        cynfi::WarpResult warp{};
        cynfi::bidirWarpZCpu(in, flow, 0.5f, warpCfg, warp);
        // Inject an explicit hole pixel to also verify hole branch derivatives
        warp.aux[3 * sc.width + 5].valid0 = 0.0f;
        warp.aux[3 * sc.width + 5].valid1 = 0.0f;

        const auto rep = cynfi::verifyOutputGradientsFiniteDiff(
            warp, logits, gtInterp.color, 0.5f, cynfi::GenerationMode::Interpolation,
            warpCfg, lossCfg, 5e-4f, 1.5e-2);
        INFO("Interp grad check: maxAbs=" << rep.maxAbsError << " maxRel=" << rep.maxRelError);
        CHECK(rep.checkedParams == logits.size());
        CHECK(rep.passed);
    }

    SUBCASE("Extrapolation mode") {
        cynfi::WarpResult warp{};
        cynfi::extrapWarpZCpu(in, flow, 0.5f, warpCfg, warp);

        const auto rep = cynfi::verifyOutputGradientsFiniteDiff(
            warp, logits, gtExtrap.color, 0.5f, cynfi::GenerationMode::Extrapolation,
            warpCfg, lossCfg, 5e-4f, 1.5e-2);
        INFO("Extrap grad check: maxAbs=" << rep.maxAbsError << " maxRel=" << rep.maxRelError);
        CHECK(rep.checkedParams == logits.size());
        CHECK(rep.passed);
    }
}
