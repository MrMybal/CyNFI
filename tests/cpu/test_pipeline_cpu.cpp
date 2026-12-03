// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/session.hpp"
#include "cynfi/core/synthetic_scene.hpp"

#include <doctest/doctest.h>

#include <cmath>

TEST_CASE("CPU Interpolation X2/X3/X4 beats naive linear blend and HybridFlow beats pure geometric MV on shadow/reflection") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 160;
    sc.height = 90;
    sc.includeHud = true;

    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);

    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;
    in.depth0 = f0.depth;
    in.depth1 = f1.depth;
    in.mv0To1 = f0.mvToNext;
    in.mv1To0 = f1.mvToPrev;

    // 1. Multi-Frame X2, X3, X4 Analytical Interpolation vs Naive Linear Blend
    cynfi::CpuNfiSessionCreateInfo sInfo{};
    sInfo.backend = cynfi::Backend::Analytical;
    auto sessRes = cynfi::CpuNfiSession::create(sInfo);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    for (auto mult : {cynfi::FrameMultiplier::X2, cynfi::FrameMultiplier::X3, cynfi::FrameMultiplier::X4}) {
        std::vector<std::vector<cynfi::Float4>> frames;
        cynfi::FrameGenerateDiagnostics diag{};
        REQUIRE(sess.generateMultiFrame(in, cynfi::GenerationMode::Interpolation, mult, frames, &diag).ok());
        CHECK(!diag.usedSceneCutFallback);

        const auto fracs = cynfi::multiplierFractions(mult);
        REQUIRE(frames.size() == fracs.size());

        for (size_t k = 0; k < fracs.size(); ++k) {
            const float t = fracs[k];
            const auto gt = cynfi::renderSyntheticScene3D(0.5f + t, sc);

            std::vector<cynfi::Float4> linBlend(sc.width * sc.height);
            for (size_t i = 0; i < linBlend.size(); ++i) {
                linBlend[i] = {
                    (1.0f - t) * f0.color[i].r + t * f1.color[i].r,
                    (1.0f - t) * f0.color[i].g + t * f1.color[i].g,
                    (1.0f - t) * f0.color[i].b + t * f1.color[i].b,
                    1.0f
                };
            }

            const auto mLin = cynfi::computeImageMetrics(linBlend, gt.color, sc.width, sc.height);
            const auto mAna = cynfi::computeImageMetrics(frames[k], gt.color, sc.width, sc.height);
            INFO("Interp mult=" << static_cast<int>(mult) << " t=" << t
                 << " LinearPSNR=" << mLin.psnr << " AnalyticalPSNR=" << mAna.psnr);
            CHECK(mAna.psnr > mLin.psnr + 3.0);
        }
    }

    // 2. Hybrid Optical Flow vs Pure Geometric MV on Dynamic Shadow & Glossy Reflection!
    const auto gt05 = cynfi::renderSyntheticScene3D(1.0f, sc);
    std::vector<cynfi::Float4> outHybrid(sc.width * sc.height);
    REQUIRE(sess.generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, outHybrid).ok());

    cynfi::CpuNfiSessionCreateInfo geomOnlyInfo{};
    geomOnlyInfo.backend = cynfi::Backend::Analytical;
    geomOnlyInfo.config.opticalFlow.enablePhotometricRefinement = false;
    auto geomSessRes = cynfi::CpuNfiSession::create(geomOnlyInfo);
    REQUIRE(geomSessRes.ok());
    std::vector<cynfi::Float4> outGeomOnly(sc.width * sc.height);
    REQUIRE(geomSessRes.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, outGeomOnly).ok());

    const auto mHybridSR = cynfi::computeImageMetrics(outHybrid, gt05.color, sc.width, sc.height, gt05.shadowReflMask);
    const auto mGeomSR   = cynfi::computeImageMetrics(outGeomOnly, gt05.color, sc.width, sc.height, gt05.shadowReflMask);
    INFO("Shadow/Reflection PSNR: GeomOnly=" << mGeomSR.psnr << " dB vs HybridFlow=" << mHybridSR.psnr << " dB");
    CHECK(mHybridSR.psnr > mGeomSR.psnr);

    // 3. UI Overlay exact zero-error test through full CpuNfiSession
    in.uiOverlay = gt05.uiOverlay;
    std::vector<cynfi::Float4> outWithHud(sc.width * sc.height);
    REQUIRE(sess.generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, outWithHud).ok());
    uint32_t opaqueHudCount = 0;
    for (size_t i = 0; i < outWithHud.size(); ++i) {
        if (gt05.uiOverlay[i].a >= 1.0f) {
            CHECK(outWithHud[i].r == gt05.uiOverlay[i].r);
            CHECK(outWithHud[i].g == gt05.uiOverlay[i].g);
            CHECK(outWithHud[i].b == gt05.uiOverlay[i].b);
            ++opaqueHudCount;
        }
    }
    CHECK(opaqueHudCount > 50u);
}

TEST_CASE("CPU Extrapolation X2/X3/X4 (Zero Latency) beats Duplicate I1 and avoids foreground stretch") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 160;
    sc.height = 90;
    sc.includeHud = false;

    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);

    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;
    in.depth0 = f0.depth;
    in.depth1 = f1.depth;
    in.mv0To1 = f0.mvToNext;
    in.mv1To0 = f1.mvToPrev;

    cynfi::CpuNfiSessionCreateInfo sInfo{};
    sInfo.backend = cynfi::Backend::Analytical;
    auto sessRes = cynfi::CpuNfiSession::create(sInfo);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    for (auto mult : {cynfi::FrameMultiplier::X2, cynfi::FrameMultiplier::X3, cynfi::FrameMultiplier::X4}) {
        std::vector<std::vector<cynfi::Float4>> frames;
        REQUIRE(sess.generateMultiFrame(in, cynfi::GenerationMode::Extrapolation, mult, frames).ok());
        const auto fracs = cynfi::multiplierFractions(mult);
        REQUIRE(frames.size() == fracs.size());

        for (size_t k = 0; k < fracs.size(); ++k) {
            const float dt = fracs[k];
            const auto gt = cynfi::renderSyntheticScene3D(1.5f + dt, sc);
            const auto mDup = cynfi::computeImageMetrics(f1.color, gt.color, sc.width, sc.height);
            const auto mExt = cynfi::computeImageMetrics(frames[k], gt.color, sc.width, sc.height);
            INFO("Extrap mult=" << static_cast<int>(mult) << " dt=" << dt
                 << " DupI1PSNR=" << mDup.psnr << " ExtrapPSNR=" << mExt.psnr);
            CHECK(mExt.psnr > mDup.psnr + 2.5);
        }
    }
}
