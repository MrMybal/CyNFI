// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Exposure normalisation (scene cuts, optical flow, network inputs) and the
// refineEngineMotionVectors option.

#include "cynfi/core/format.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/session.hpp"
#include "cynfi/core/synthetic_scene.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kW = 160, kH = 90;

cynfi::SyntheticFrameData frameAt(float t, bool alt = false) {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = kW;
    sc.height = kH;
    sc.includeHud = false;
    sc.sceneCutAlt = alt;
    return cynfi::renderSyntheticScene3D(t, sc);
}

std::vector<cynfi::Float4> scaled(std::vector<cynfi::Float4> img, float k) {
    for (auto& c : img) {
        c.r *= k;
        c.g *= k;
        c.b *= k;
    }
    return img;
}

float exposureOf(const std::vector<cynfi::Float4>& a, const std::vector<cynfi::Float4>& b) {
    cynfi::LumaPyramid p0{}, p1{};
    cynfi::buildLumaPyramidCpu(a, kW, kH, p0);
    cynfi::buildLumaPyramidCpu(b, kW, kH, p1);
    return cynfi::computeExposureScale(p0, p1);
}

cynfi::CpuFrameInputs inputsOf(const cynfi::SyntheticFrameData& f0, const cynfi::SyntheticFrameData& f1) {
    cynfi::CpuFrameInputs in{};
    in.width = kW;
    in.height = kH;
    in.color0 = f0.color;
    in.color1 = f1.color;
    in.depth0 = f0.depth;
    in.depth1 = f1.depth;
    in.mv0To1 = f0.mvToNext;
    in.mv1To0 = f1.mvToPrev;
    return in;
}

bool sameFlow(const std::vector<cynfi::Float2>& a, const std::vector<cynfi::Float2>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(cynfi::Float2)) == 0;
}

} // namespace

TEST_CASE("Exposure scale follows the exposure and resists black areas and highlights") {
    const auto f0 = frameAt(0.5f);
    const auto f1 = frameAt(1.5f);
    const float e0 = exposureOf(f0.color, f1.color);
    CHECK(e0 == doctest::Approx(1.0f).epsilon(0.25)); // the reference level is the training scene's
    for (float k : {0.001f, 0.05f, 6.0f, 1000.0f}) {
        CHECK(exposureOf(scaled(f0.color, k), scaled(f1.color, k)) * k == doctest::Approx(e0).epsilon(1e-3));
    }

    auto withPatch = [&](uint32_t y0, uint32_t y1, uint32_t x1, float v) {
        auto a = f0.color, b = f1.color;
        for (auto* img : {&a, &b}) {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = 0; x < x1; ++x) (*img)[y * kW + x] = {v, v, v, 1.0f};
            }
        }
        return exposureOf(a, b);
    };
    const float letterbox = withPatch(0u, kH / 4u, kW, 0.0f) / e0;
    CHECK(letterbox > 0.5f);
    CHECK(letterbox < 2.0f);
    const float highlight = withPatch(16u, 32u, 16u, 100.0f) / e0; // under 2 % of the frame
    CHECK(highlight > 0.5f);
    CHECK(highlight < 1.05f);

    const std::vector<cynfi::Float4> black(static_cast<size_t>(kW) * kH);
    CHECK(exposureOf(black, black) == 1.0f);
    auto bad = black;
    bad[0].r = std::nanf("");
    CHECK(std::isfinite(exposureOf(bad, black)));
}

TEST_CASE("Scene cuts are detected at any exposure") {
    for (float t : {0.5f, 1.7f, 2.9f}) {
        const auto f0 = frameAt(t);
        const auto next = frameAt(t + 1.0f);
        const auto cut = frameAt(t + 1.0f, true);
        for (float k : {0.02f, 0.1f, 1.0f, 6.0f, 50.0f}) {
            CAPTURE(t);
            CAPTURE(k);
            cynfi::LumaPyramid p0{}, pNext{}, pCut{};
            cynfi::buildLumaPyramidCpu(scaled(f0.color, k), kW, kH, p0);
            cynfi::buildLumaPyramidCpu(scaled(next.color, k), kW, kH, pNext);
            cynfi::buildLumaPyramidCpu(scaled(cut.color, k), kW, kH, pCut);
            CHECK_FALSE(cynfi::detectSceneCutCpu(p0, pNext, f0.mvToNext, next.mvToPrev, {}).isSceneCut);
            CHECK(cynfi::detectSceneCutCpu(p0, pCut, f0.mvToNext, cut.mvToPrev, {}).isSceneCut);
        }
    }
}

TEST_CASE("A small very bright source neither fakes nor hides a scene cut") {
    constexpr uint32_t W = 1920, H = 1080;
    constexpr size_t N = static_cast<size_t>(W) * H;
    const auto pyramid = [](float shift, bool otherScene, float sunLuma, float sunRadius, float exposure) {
        std::vector<cynfi::Float4> img(N);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const float u = static_cast<float>(x) - shift, v = static_cast<float>(y);
                float l = otherScene ? (((x / 240u + y / 180u) & 1u) != 0u ? 0.9f : 0.1f)
                                     : 0.35f + 0.10f * std::sin(u * 0.05f) + 0.08f * std::sin(v * 0.07f + u * 0.011f);
                if ((u - 900.0f) * (u - 900.0f) + (v - 300.0f) * (v - 300.0f) < sunRadius * sunRadius) l = sunLuma;
                l *= exposure;
                img[static_cast<size_t>(y) * W + x] = {l, l, l, 1.0f};
            }
        }
        cynfi::LumaPyramid p{};
        cynfi::buildLumaPyramidCpu(img, W, H, p);
        return p;
    };

    struct Sun { float luma, radius, pan, exposure; };
    for (const Sun s : {Sun{1000.0f, 20.0f, 7.0f, 1.0f}, Sun{20000.0f, 5.0f, 4.0f, 1.0f}, Sun{50000.0f, 5.0f, 4.0f, 1.0f},
                        Sun{5000.0f, 8.0f, 4.0f, 1.0f}, Sun{50000.0f, 5.0f, 4.0f, 0.01f}}) {
        CAPTURE(s.luma);
        CAPTURE(s.radius);
        CAPTURE(s.exposure);
        const auto p0 = pyramid(0.0f, false, s.luma, s.radius, s.exposure);
        const std::vector<cynfi::Float2> mv01(N, {s.pan, 0.0f}), mv10(N, {-s.pan, 0.0f});
        // Exact motion vectors: a pan, not a cut. The sun covers under 0.1 % of the frame.
        const auto pan = cynfi::detectSceneCutCpu(p0, pyramid(s.pan, false, s.luma, s.radius, s.exposure), mv01, mv10, {});
        CAPTURE(pan.warpedLumaSad * pan.exposureScale);
        CHECK_FALSE(pan.isSceneCut);
        CHECK(pan.warpedLumaSad * pan.exposureScale < 0.05f); // well under the 0.14 threshold
        // The same sun in two unrelated scenes: still a cut.
        CHECK(cynfi::detectSceneCutCpu(p0, pyramid(s.pan, true, s.luma, s.radius, s.exposure), mv01, mv10, {}).isSceneCut);
    }
}

TEST_CASE("The generated frame scales with the exposure of the inputs") {
    const auto f0 = frameAt(0.5f);
    const auto f1 = frameAt(1.5f);
    auto network = [] {
        auto net = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 5));
        REQUIRE(net.ok());
        return std::move(net.value());
    };

    auto generate = [&](float k, cynfi::GenerationMode mode) {
        cynfi::CpuNfiSessionCreateInfo info{};
        info.backend = cynfi::Backend::CpuFp32;
        auto sess = cynfi::CpuNfiSession::create(info);
        REQUIRE(sess.ok());
        REQUIRE(sess.value().setInterpNetwork(network()).ok());
        REQUIRE(sess.value().setExtrapNetwork(network()).ok());
        const auto c0 = scaled(f0.color, k), c1 = scaled(f1.color, k);
        auto in = inputsOf(f0, f1);
        in.color0 = c0;
        in.color1 = c1;
        std::vector<cynfi::Float4> out(c0.size());
        REQUIRE(sess.value().generateFrame(in, {mode, 0.5f}, out).ok());
        CHECK(sess.value().lastWarp().exposureScale == sess.value().lastFlow().exposureScale);
        return scaled(out, 1.0f / k);
    };
    for (auto mode : {cynfi::GenerationMode::Interpolation, cynfi::GenerationMode::Extrapolation}) {
        const auto ref = generate(1.0f, mode);
        for (float k : {0.02f, 8.0f}) {
            const auto out = generate(k, mode);
            double mean = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) mean += static_cast<double>(std::fabs(out[i].g - ref[i].g));
            mean /= static_cast<double>(ref.size());
            CAPTURE(k);
            CHECK(mean < 1e-4); // rounding only: a different flow or blend would be orders of magnitude above
        }
    }
}

TEST_CASE("refineEngineMotionVectors = false keeps the engine vectors when both directions exist") {
    const auto f0 = frameAt(0.5f);
    const auto f1 = frameAt(1.5f);
    const auto full = inputsOf(f0, f1);
    std::vector<cynfi::Float4> out(f0.color.size());

    auto flowWith = [&](const cynfi::CpuFrameInputs& in, bool refine) {
        cynfi::CpuNfiSessionCreateInfo info{};
        info.backend = cynfi::Backend::Analytical;
        info.config.opticalFlow.refineEngineMotionVectors = refine;
        auto sess = cynfi::CpuNfiSession::create(info);
        REQUIRE(sess.ok());
        REQUIRE(sess.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, out).ok());
        return sess.value().lastFlow();
    };

    const auto kept = flowWith(full, false);
    CHECK(sameFlow(kept.flow0To1, f0.mvToNext));
    CHECK(sameFlow(kept.flow1To0, f1.mvToPrev));
    CHECK(std::all_of(kept.photoWeight0.begin(), kept.photoWeight0.end(), [](float w) { return w == 0.0f; }));
    CHECK_FALSE(sameFlow(flowWith(full, true).flow0To1, f0.mvToNext)); // the default does refine

    // One direction missing: the photometric flow is needed anyway, the option changes nothing.
    auto partial = full;
    partial.mv1To0 = {};
    const auto a = flowWith(partial, false);
    const auto b = flowWith(partial, true);
    CHECK(sameFlow(a.flow0To1, b.flow0To1));
    CHECK(sameFlow(a.flow1To0, b.flow1To0));
}

TEST_CASE("refineEngineMotionVectors is stored without changing default files") {
    for (bool photo : {true, false}) {
        for (bool refine : {true, false}) {
            cynfi::NfiModelPackage pkg{};
            pkg.config.opticalFlow.enablePhotometricRefinement = photo;
            pkg.config.opticalFlow.refineEngineMotionVectors = refine;
            auto bytes = cynfi::serializeCynfiModel(pkg);
            REQUIRE(bytes.ok());

            cynfi::CynfiSectionEntry conf{};
            std::memcpy(&conf, bytes.value().data() + sizeof(cynfi::CynfiFileHeader), sizeof(conf));
            uint32_t word = 0;
            std::memcpy(&word, bytes.value().data() + conf.offset + 28u, sizeof(word));
            CHECK(word == ((photo ? 1u : 0u) | (refine ? 0u : 2u))); // default value: same bytes as 0.2.0

            auto back = cynfi::deserializeCynfiModel(bytes.value());
            REQUIRE(back.ok());
            CHECK(back.value().config.opticalFlow.enablePhotometricRefinement == photo);
            CHECK(back.value().config.opticalFlow.refineEngineMotionVectors == refine);
        }
    }
}
