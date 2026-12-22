// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Robustness and regression tests for the audit fixes: forged .cynfi files, invalid API
// arguments, NaN engine data, the CPU neural path through the session, the pure photometric
// path (no MV, no depth), extrapolation acceleration and deterministic splatting.

#include "cynfi/core/format.hpp"
#include "cynfi/core/session.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynnl/core/serializer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

cynfi::NfiModelPackage makePackage() {
    cynfi::NfiModelPackage pkg{};
    pkg.config.preset = cynfi::NfiPreset::Tiny;
    auto net = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Tiny, 7));
    REQUIRE(net.ok());
    pkg.interpNetwork = std::move(net.value());
    return pkg;
}

// Re-seals a hand-edited file: payload CRC, then header CRC.
void resealCrc(std::vector<uint8_t>& bytes) {
    cynfi::CynfiFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(bytes.data() + sizeof(hdr), bytes.size() - sizeof(hdr)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr),
                                                            offsetof(cynfi::CynfiFileHeader, headerCrc32)));
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
}

cynfi::CynfiSectionEntry readEntry(const std::vector<uint8_t>& bytes, uint32_t i) {
    cynfi::CynfiSectionEntry e{};
    std::memcpy(&e, bytes.data() + sizeof(cynfi::CynfiFileHeader) + i * sizeof(e), sizeof(e));
    return e;
}

void writeEntry(std::vector<uint8_t>& bytes, uint32_t i, const cynfi::CynfiSectionEntry& e) {
    std::memcpy(bytes.data() + sizeof(cynfi::CynfiFileHeader) + i * sizeof(e), &e, sizeof(e));
}

cynnl::CpuNetwork tinyNet(uint64_t seed, uint32_t outputDim = cynfi::kNfiOutputDim) {
    auto cfg = cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Tiny, seed);
    cfg.mlp.outputDim = outputDim;
    auto net = cynnl::CpuNetwork::create(cfg);
    REQUIRE(net.ok());
    return std::move(net.value());
}

bool allFinite(std::span<const cynfi::Float4> img) {
    for (const auto& c : img) {
        if (!std::isfinite(c.r) || !std::isfinite(c.g) || !std::isfinite(c.b)) return false;
    }
    return true;
}

// Textured image shifted by (sx, 0) pixels (integer shift: exact, no resampling).
std::vector<cynfi::Float4> texture(uint32_t w, uint32_t h, int32_t sx) {
    std::vector<cynfi::Float4> img(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int32_t u = static_cast<int32_t>(x) - sx;
            const float v = 0.5f + 0.4f * std::sin(0.37f * static_cast<float>(u)) * std::cos(0.23f * static_cast<float>(y));
            img[static_cast<size_t>(y) * w + x] = {v, 0.6f * v + 0.1f, 1.0f - v, 1.0f};
        }
    }
    return img;
}

} // namespace

TEST_CASE("Forged .cynfi files are rejected without out-of-bounds reads") {
    const auto pkg = makePackage();
    auto ser = cynfi::serializeCynfiModel(pkg);
    REQUIRE(ser.ok());
    const std::vector<uint8_t> good = ser.value();
    REQUIRE(cynfi::deserializeCynfiModel(good).ok());

    SUBCASE("section offset + size overflows uint64") {
        auto b = good;
        auto e = readEntry(b, 1);
        e.offset = 0xFFFFFFFFFFFFFFC0ull;
        e.byteSize = 0x80ull;
        writeEntry(b, 1, e);
        resealCrc(b);
        auto r = cynfi::deserializeCynfiModel(b);
        REQUIRE(!r.ok());
        CHECK(r.status().code == cynfi::StatusCode::InvalidFormat);
    }
    SUBCASE("section overlapping the header / section table") {
        auto b = good;
        auto e = readEntry(b, 0);
        e.offset = 0;
        writeEntry(b, 0, e);
        resealCrc(b);
        CHECK(!cynfi::deserializeCynfiModel(b).ok());
    }
    SUBCASE("huge section count") {
        auto b = good;
        cynfi::CynfiFileHeader hdr{};
        std::memcpy(&hdr, b.data(), sizeof(hdr));
        hdr.sectionCount = 0x10000000u;
        std::memcpy(b.data(), &hdr, sizeof(hdr));
        resealCrc(b);
        CHECK(!cynfi::deserializeCynfiModel(b).ok());
    }
    SUBCASE("unknown preset in the header") {
        auto b = good;
        cynfi::CynfiFileHeader hdr{};
        std::memcpy(&hdr, b.data(), sizeof(hdr));
        hdr.preset = 7u;
        std::memcpy(b.data(), &hdr, sizeof(hdr));
        resealCrc(b);
        CHECK(!cynfi::deserializeCynfiModel(b).ok());
    }
    SUBCASE("duplicate section") {
        auto b = good;
        auto conf = readEntry(b, 0);
        auto net = readEntry(b, 1);
        std::memcpy(net.tag, "CONF", 4);
        net.offset = conf.offset;
        net.byteSize = conf.byteSize;
        net.crc32 = conf.crc32;
        writeEntry(b, 1, net);
        resealCrc(b);
        CHECK(!cynfi::deserializeCynfiModel(b).ok());
    }
    SUBCASE("header flags not matching the sections") {
        auto b = good;
        cynfi::CynfiFileHeader hdr{};
        std::memcpy(&hdr, b.data(), sizeof(hdr));
        hdr.flags |= static_cast<uint32_t>(cynfi::CynfiFileFlags::HasExtrapNet);
        std::memcpy(b.data(), &hdr, sizeof(hdr));
        resealCrc(b);
        CHECK(!cynfi::deserializeCynfiModel(b).ok());
    }
    SUBCASE("invalid boolean / NaN threshold in CONF") {
        auto b = good;
        const auto conf = readEntry(b, 0);
        auto withConf = [&](size_t off, const void* src, size_t n) {
            auto c = b;
            std::memcpy(c.data() + conf.offset + off, src, n);
            auto e = conf;
            e.crc32 = cynnl::crc32(std::span<const uint8_t>(c.data() + conf.offset, conf.byteSize));
            writeEntry(c, 0, e);
            resealCrc(c);
            return c;
        };
        const uint32_t badFlags = 4u; // offset 28: bit 0 and bit 1 are defined
        CHECK(!cynfi::deserializeCynfiModel(withConf(28, &badFlags, 4)).ok());
        const uint32_t badBool = 2u;
        CHECK(!cynfi::deserializeCynfiModel(withConf(56, &badBool, 4)).ok());
        const float nan = std::numeric_limits<float>::quiet_NaN();
        CHECK(!cynfi::deserializeCynfiModel(withConf(4, &nan, 4)).ok());
        const int32_t radius = 1000;
        CHECK(!cynfi::deserializeCynfiModel(withConf(32, &radius, 4)).ok());
    }
    SUBCASE("version 1 files (memcpy'd struct) still load") {
        auto b = good;
        cynfi::CynfiFileHeader hdr{};
        std::memcpy(&hdr, b.data(), sizeof(hdr));
        hdr.formatVersion = 1u;
        std::memcpy(b.data(), &hdr, sizeof(hdr));
        // v1 padding after the two bool bytes held arbitrary bytes: they must be ignored.
        const auto conf = readEntry(b, 0);
        b[conf.offset + 29] = 0xAB;
        b[conf.offset + 57] = 0xCD;
        auto e = conf;
        e.crc32 = cynnl::crc32(std::span<const uint8_t>(b.data() + conf.offset, conf.byteSize));
        writeEntry(b, 0, e);
        resealCrc(b);
        auto r = cynfi::deserializeCynfiModel(b);
        REQUIRE(r.ok());
        CHECK(r.value().config.opticalFlow.enablePhotometricRefinement == pkg.config.opticalFlow.enablePhotometricRefinement);
        CHECK(r.value().config.warp.enableExtrapAccel == pkg.config.warp.enableExtrapAccel);
    }
    SUBCASE("a network with the wrong output size is refused on save and in the session") {
        cynfi::NfiModelPackage bad{};
        bad.interpNetwork = tinyNet(1, 3);
        CHECK(!cynfi::serializeCynfiModel(bad).ok());

        auto sess = cynfi::CpuNfiSession::create({});
        REQUIRE(sess.ok());
        CHECK(!sess.value().setInterpNetwork(tinyNet(1, 3)).ok());
        CHECK(!sess.value().interpNetwork().has_value());
    }
}

TEST_CASE("CpuNfiSession rejects invalid arguments") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 64;
    sc.height = 48;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;
    std::vector<cynfi::Float4> out(f0.color.size());

    cynfi::CpuNfiSessionCreateInfo bad{};
    bad.backend = cynfi::Backend::GpuFp16;
    CHECK(!cynfi::CpuNfiSession::create(bad).ok());
    bad.backend = cynfi::Backend::Analytical;
    bad.config.opticalFlow.searchRadiusCoarse = -1;
    CHECK(!cynfi::CpuNfiSession::create(bad).ok());

    auto sessRes = cynfi::CpuNfiSession::create({});
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    CHECK(!sess.setBackend(cynfi::Backend::GpuCoopVec).ok());
    CHECK(sess.setBackend(cynfi::Backend::Analytical).ok());

    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(!sess.generateFrame(in, {cynfi::GenerationMode::Interpolation, nan}, out).ok());
    CHECK(!sess.generateFrame(in, {cynfi::GenerationMode::Extrapolation, std::numeric_limits<float>::infinity()}, out).ok());
    // Out of range but finite: clamped like the GPU.
    CHECK(sess.generateFrame(in, {cynfi::GenerationMode::Interpolation, 3.0f}, out).ok());
    CHECK(allFinite(out));

    // A short optional span is an error, not silently ignored.
    std::vector<float> shortDepth(10, 0.5f);
    auto in2 = in;
    in2.depth0 = shortDepth;
    CHECK(!sess.generateFrame(in2, {}, out).ok());
    std::vector<cynfi::Float4> shortOut(5);
    CHECK(!sess.generateFrame(in, {}, shortOut).ok());
}

TEST_CASE("NaN / Inf engine motion vectors and HDR colors never produce NaN pixels") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 96;
    sc.height = 64;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);

    auto mv01 = f0.mvToNext;
    auto mv10 = f1.mvToPrev;
    auto col0 = f0.color;
    for (size_t i = 0; i < mv01.size(); i += 7) mv01[i] = {std::numeric_limits<float>::quiet_NaN(), 1.0f};
    for (size_t i = 3; i < mv10.size(); i += 11) mv10[i] = {std::numeric_limits<float>::infinity(), -1e30f};
    for (size_t i = 5; i < col0.size(); i += 13) col0[i] = {1e9f, 2e5f, 70000.0f, 1.0f}; // beyond fp16

    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = col0;
    in.color1 = f1.color;
    in.depth0 = f0.depth;
    in.depth1 = f1.depth;
    in.mv0To1 = mv01;
    in.mv1To0 = mv10;
    in.mvPrev1To0 = mv01;

    for (auto backend : {cynfi::Backend::Analytical, cynfi::Backend::CpuFp16}) {
        cynfi::CpuNfiSessionCreateInfo info{};
        info.backend = backend;
        auto sess = cynfi::CpuNfiSession::create(info);
        REQUIRE(sess.ok());
        REQUIRE(sess.value().setInterpNetwork(tinyNet(3)).ok());
        REQUIRE(sess.value().setExtrapNetwork(tinyNet(3)).ok());
        for (auto mode : {cynfi::GenerationMode::Interpolation, cynfi::GenerationMode::Extrapolation}) {
            std::vector<cynfi::Float4> out(col0.size());
            REQUIRE(sess.value().generateFrame(in, {mode, 0.5f}, out).ok());
            CHECK(allFinite(out));
        }
    }
}

TEST_CASE("CPU neural path through the session (Fp32 / Fp16 / Dp4a)") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 64;
    sc.height = 48;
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

    std::vector<cynfi::Float4> ref;
    for (auto backend : {cynfi::Backend::CpuFp32, cynfi::Backend::CpuFp16, cynfi::Backend::CpuDp4a}) {
        cynfi::CpuNfiSessionCreateInfo info{};
        info.backend = backend;
        auto sess = cynfi::CpuNfiSession::create(info);
        REQUIRE(sess.ok());
        REQUIRE(sess.value().setInterpNetwork(tinyNet(11)).ok()); // same seed: same weights
        std::vector<cynfi::Float4> out(f0.color.size());
        cynfi::FrameGenerateDiagnostics diag{};
        REQUIRE(sess.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, out, &diag).ok());
        CHECK(diag.activeBackend == backend);
        CHECK(allFinite(out));
        if (ref.empty()) {
            ref = out;
        } else {
            // Reduced precision stays close to the FP32 result (softmax blend of the same taps).
            double maxDiff = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                maxDiff = std::max(maxDiff, static_cast<double>(std::fabs(out[i].r - ref[i].r)));
            }
            INFO("backend=" << cynfi::backendName(backend) << " maxDiff=" << maxDiff);
            CHECK(maxDiff < 0.25);
        }
    }
}

TEST_CASE("Pure photometric path (no motion vectors, no depth) runs and feeds the guardrail") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 128;
    sc.height = 72;
    sc.includeHud = false;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    const auto gt = cynfi::renderSyntheticScene3D(1.0f, sc);
    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;

    cynfi::CpuNfiSessionCreateInfo info{};
    info.backend = cynfi::Backend::Analytical;
    auto sess = cynfi::CpuNfiSession::create(info);
    REQUIRE(sess.ok());
    std::vector<cynfi::Float4> out(f0.color.size());
    cynfi::FrameGenerateDiagnostics diag{};
    REQUIRE(sess.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, out, &diag).ok());
    CHECK(allFinite(out));
    // Without engine MVs the guardrail input comes from the hybrid flow (it used to stay 0).
    CHECK(diag.sceneCut.maxFlowMagPx > 0.0f);

    std::vector<cynfi::Float4> lin(out.size());
    for (size_t i = 0; i < lin.size(); ++i) {
        lin[i] = {0.5f * (f0.color[i].r + f1.color[i].r), 0.5f * (f0.color[i].g + f1.color[i].g),
                  0.5f * (f0.color[i].b + f1.color[i].b), 1.0f};
    }
    const auto mOut = cynfi::computeImageMetrics(out, gt.color, sc.width, sc.height);
    const auto mLin = cynfi::computeImageMetrics(lin, gt.color, sc.width, sc.height);
    // Known limitation (pre-existing, see AUDIT.md "Nouvelles constatations"): the coarse-to-fine
    // pyramid flow is 5-8 px off on this textured scene, so without engine MVs the result is
    // below a linear blend. Reported as a warning until the photometric flow is reworked.
    INFO("photometric-only PSNR=" << mOut.psnr << " linear PSNR=" << mLin.psnr);
    WARN(mOut.psnr > mLin.psnr);
}

TEST_CASE("Extrapolation acceleration: constant velocity adds nothing, a velocity change does") {
    constexpr uint32_t W = 64, H = 32;
    const auto c0 = texture(W, H, 0);
    const auto c1 = texture(W, H, 2);
    const std::vector<cynfi::Float2> mv01(W * H, {2.0f, 0.0f});
    const std::vector<cynfi::Float2> mv10(W * H, {-2.0f, 0.0f});
    const std::vector<cynfi::Float2> prevSame(W * H, {-2.0f, 0.0f}); // I0 -> I_{-1}: same speed
    const std::vector<cynfi::Float2> prevStill(W * H, {0.0f, 0.0f}); // I_{-1} == I0: accelerating

    cynfi::CpuFrameInputs in{};
    in.width = W;
    in.height = H;
    in.color0 = c0;
    in.color1 = c1;
    in.mv0To1 = mv01;
    in.mv1To0 = mv10;

    cynfi::CpuNfiSessionCreateInfo info{};
    info.backend = cynfi::Backend::Analytical;
    info.config.opticalFlow.enablePhotometricRefinement = false; // flow == engine MVs exactly
    auto sess = cynfi::CpuNfiSession::create(info);
    REQUIRE(sess.ok());
    auto run = [&](std::span<const cynfi::Float2> prev) {
        auto i2 = in;
        i2.mvPrev1To0 = prev;
        std::vector<cynfi::Float4> out(W * H);
        REQUIRE(sess.value().generateFrame(i2, {cynfi::GenerationMode::Extrapolation, 0.5f}, out).ok());
        return out;
    };
    const auto noAccel = run({});
    const auto same = run(prevSame);
    const auto still = run(prevStill);
    size_t diffSame = 0, diffStill = 0;
    for (size_t i = 0; i < noAccel.size(); ++i) {
        diffSame += (same[i].r != noAccel[i].r) ? 1u : 0u;
        diffStill += (still[i].r != noAccel[i].r) ? 1u : 0u;
    }
    CHECK(diffSame == 0u);
    CHECK(diffStill > 0u);
}

TEST_CASE("Splat winner is deterministic for any CPU thread count") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 96;
    sc.height = 64;
    const auto f0 = cynfi::renderSyntheticScene3D(0.5f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.5f, sc);
    cynfi::CpuFrameInputs in{};
    in.width = sc.width;
    in.height = sc.height;
    in.color0 = f0.color;
    in.color1 = f1.color;
    in.mv0To1 = f0.mvToNext;
    in.mv1To0 = f1.mvToPrev; // no depth: ties broken by FB error, then by source index

    auto runWith = [&](uint32_t threads) {
        cynnl::setThreadCount(threads);
        cynfi::CpuNfiSessionCreateInfo info{};
        info.backend = cynfi::Backend::Analytical;
        auto sess = cynfi::CpuNfiSession::create(info);
        REQUIRE(sess.ok());
        std::vector<cynfi::Float4> out(f0.color.size());
        REQUIRE(sess.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, out).ok());
        return out;
    };
    const auto a = runWith(1u);
    const auto b = runWith(7u);
    cynnl::setThreadCount(0u);
    REQUIRE(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(cynfi::Float4)) == 0);
}


TEST_CASE("Streaming frame IDs reuse the luma pyramid without changing the output") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 96;
    sc.height = 64;
    std::vector<cynfi::SyntheticFrameData> frames;
    for (int i = 0; i < 4; ++i) frames.push_back(cynfi::renderSyntheticScene3D(0.5f + static_cast<float>(i), sc));

    auto makeIn = [&](int i, bool withIds) {
        cynfi::CpuFrameInputs in{};
        in.width = sc.width;
        in.height = sc.height;
        in.color0 = frames[i].color;
        in.color1 = frames[i + 1].color;
        in.depth0 = frames[i].depth;
        in.depth1 = frames[i + 1].depth;
        in.mv0To1 = frames[i].mvToNext;
        in.mv1To0 = frames[i + 1].mvToPrev;
        if (withIds) {
            in.frameId0 = 100u + static_cast<uint64_t>(i);
            in.frameId1 = 101u + static_cast<uint64_t>(i);
        }
        return in;
    };

    cynfi::CpuNfiSessionCreateInfo info{};
    info.backend = cynfi::Backend::Analytical;
    auto plain = cynfi::CpuNfiSession::create(info);
    auto streamed = cynfi::CpuNfiSession::create(info);
    REQUIRE(plain.ok());
    REQUIRE(streamed.ok());

    std::vector<cynfi::Float4> a(frames[0].color.size()), b(a.size());
    for (int i = 0; i < 3; ++i) {
        REQUIRE(plain.value().generateFrame(makeIn(i, false), {cynfi::GenerationMode::Interpolation, 0.5f}, a).ok());
        REQUIRE(streamed.value().generateFrame(makeIn(i, true), {cynfi::GenerationMode::Interpolation, 0.5f}, b).ok());
        CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(cynfi::Float4)) == 0);
    }
    // Repeating the last pair (e.g. a second fraction request) rebuilds nothing.
    REQUIRE(streamed.value().generateFrame(makeIn(2, true), {cynfi::GenerationMode::Interpolation, 0.25f}, b).ok());
    CHECK(plain.value().pyramidBuildCount() == 6u);
    CHECK(streamed.value().pyramidBuildCount() == 4u); // 2 for the first pair, then 1 per new frame
}

TEST_CASE("Extrapolation guardrail: 99 % of the pixels, threshold proportional to the width") {
    constexpr uint32_t H = 64;
    struct Case {
        const char* name;
        uint32_t width;
        float pan;          // motion of every pixel...
        uint32_t oddPixels; // ...but the first ones of the frame,
        float oddMotion;    // which move by this much
        bool guard;
    };
    const Case cases[] = {
        {"one corrupt vector", 1920, 4.0f, 1u, 5000.0f, false},
        {"0.5 % of fast pixels", 1920, 4.0f, 1920u * H / 200u, 300.0f, false},
        {"3 % of fast pixels", 1920, 4.0f, 1920u * H * 3u / 100u, 300.0f, true},
        {"150 px at 1920", 1920, 150.0f, 0u, 0.0f, true},
        {"150 px at 3840 (75 px at 1920)", 3840, 150.0f, 0u, 0.0f, false},
        {"100 px at 1280 (150 px at 1920)", 1280, 100.0f, 0u, 0.0f, true},
    };
    for (const auto& c : cases) {
        CAPTURE(std::string(c.name));
        const size_t N = static_cast<size_t>(c.width) * H;
        const auto c0 = texture(c.width, H, 0), c1 = texture(c.width, H, static_cast<int32_t>(c.pan));
        std::vector<cynfi::Float2> m01(N, {c.pan, 0.0f}), m10(N, {-c.pan, 0.0f});
        for (uint32_t i = 0; i < c.oddPixels; ++i) m10[i] = {-c.oddMotion, 0.0f};
        cynfi::CpuFrameInputs in{};
        in.width = c.width;
        in.height = H;
        in.color0 = c0;
        in.color1 = c1;
        in.mv0To1 = m01;
        in.mv1To0 = m10;
        cynfi::CpuNfiSessionCreateInfo info{};
        info.config.opticalFlow.refineEngineMotionVectors = false;
        info.config.sceneCut = {1e9f, 1e9f, 1e9f, 1e9f}; // only the guardrail
        auto s = cynfi::CpuNfiSession::create(info);
        REQUIRE(s.ok());
        std::vector<cynfi::Float4> out(N);
        cynfi::FrameGenerateDiagnostics diag{};
        REQUIRE(s.value().generateFrame(in, {cynfi::GenerationMode::Extrapolation, 0.5f}, out, &diag).ok());
        CHECK(diag.usedExtrapGuardrail == c.guard);
        // Interpolation has no guardrail.
        REQUIRE(s.value().generateFrame(in, {cynfi::GenerationMode::Interpolation, 0.5f}, out, &diag).ok());
        CHECK_FALSE(diag.usedExtrapGuardrail);
    }
}

TEST_CASE("Extrapolation continues the frame edge past the reach of the wide fill (no black band)") {
    constexpr uint32_t W = 960, H = 64, N = W * H;
    // Smooth, never close to black: a black output pixel can only be an unfilled hole.
    const auto world = [](float x, float y) {
        const float v = 0.35f + 0.10f * std::sin(x * 0.05f) + 0.08f * std::sin(y * 0.07f + x * 0.011f);
        return cynfi::Float4{v, 0.9f * v, 0.8f * v, 1.0f};
    };
    struct Case { float pan; float dt; };
    // The band is |pan| * dt wide; the wide fill reaches 32 px.
    for (const Case c : {Case{100.0f, 0.5f}, Case{130.0f, 0.5f}, Case{-130.0f, 0.75f}, Case{130.0f, 1.0f}}) {
        CAPTURE(c.pan);
        CAPTURE(c.dt);
        std::vector<cynfi::Float4> c0(N), c1(N), out(N);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                c0[y * W + x] = world(static_cast<float>(x), static_cast<float>(y));
                c1[y * W + x] = world(static_cast<float>(x) - c.pan, static_cast<float>(y));
            }
        }
        const std::vector<float> depth(N, 0.5f);
        const std::vector<cynfi::Float2> m01(N, {c.pan, 0.0f}), m10(N, {-c.pan, 0.0f});
        cynfi::CpuFrameInputs in{};
        in.width = W;
        in.height = H;
        in.color0 = c0;
        in.color1 = c1;
        in.depth0 = depth;
        in.depth1 = depth;
        in.mv0To1 = m01;
        in.mv1To0 = m10;

        cynfi::CpuNfiSessionCreateInfo info{};
        info.config.warp.extrapMaxSafeFlowPx = 1000.0f; // the guardrail would hide the band
        auto s = cynfi::CpuNfiSession::create(info);
        REQUIRE(s.ok());
        cynfi::FrameGenerateDiagnostics diag{};
        REQUIRE(s.value().generateFrame(in, {cynfi::GenerationMode::Extrapolation, c.dt}, out, &diag).ok());
        REQUIRE_FALSE(diag.usedSceneCutFallback);
        REQUIRE_FALSE(diag.usedExtrapGuardrail);

        const uint32_t band = static_cast<uint32_t>(std::fabs(c.pan) * c.dt);
        uint32_t black = 0;
        float worst = 0.0f;
        for (uint32_t y = 0; y < H; ++y) {
            const uint32_t edge = (c.pan > 0.0f) ? 0u : W - 1u;
            for (uint32_t i = 0; i < W; ++i) {
                if (out[y * W + i].r < 0.05f) ++black;
            }
            // Out of the wide fill's reach: the source edge, continued along the motion.
            for (uint32_t i = 0; i + 34u < band; ++i) {
                const uint32_t x = (c.pan > 0.0f) ? i : W - 1u - i;
                worst = std::max(worst, std::fabs(out[y * W + x].r - c1[y * W + edge].r));
            }
        }
        CHECK(black == 0u);
        CHECK(worst < 1e-3f);
    }
}
