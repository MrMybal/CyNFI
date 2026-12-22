// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/format.hpp"
#include "cynfi/core/neural_blend.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/synthetic_scene.hpp"
#include "cynfi/core/ui_composite.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

TEST_CASE("Format .cynfi serialization round-trip and CRC32 corruption checks") {
    cynfi::NfiModelPackage pkg{};
    pkg.config.preset = cynfi::NfiPreset::Balanced;
    pkg.config.sceneCut.meanLumaDiffThresh = 0.19f;
    pkg.config.opticalFlow.photoMargin = 0.03f;

    auto iNet = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 101));
    auto eNet = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(cynfi::NfiPreset::Balanced, 202));
    REQUIRE(iNet.ok());
    REQUIRE(eNet.ok());
    pkg.interpNetwork = std::move(iNet.value());
    pkg.extrapNetwork = std::move(eNet.value());

    auto bytesRes = cynfi::serializeCynfiModel(pkg);
    REQUIRE(bytesRes.ok());
    auto bytes = std::move(bytesRes.value());
    REQUIRE(bytes.size() > sizeof(cynfi::CynfiFileHeader));

    // Clean round-trip
    auto decRes = cynfi::deserializeCynfiModel(bytes);
    REQUIRE(decRes.ok());
    const auto& dec = decRes.value();
    CHECK(dec.config.preset == cynfi::NfiPreset::Balanced);
    CHECK(dec.config.sceneCut.meanLumaDiffThresh == doctest::Approx(0.19f));
    CHECK(dec.config.opticalFlow.photoMargin == doctest::Approx(0.03f));
    REQUIRE(dec.interpNetwork.has_value());
    REQUIRE(dec.extrapNetwork.has_value());
    CHECK(dec.interpNetwork->mlpMasterParams().size() == pkg.interpNetwork->mlpMasterParams().size());
    CHECK(dec.extrapNetwork->mlpMasterParams().size() == pkg.extrapNetwork->mlpMasterParams().size());

    // Header CRC32 corruption must fail
    auto corruptHdr = bytes;
    corruptHdr[12] ^= 0x5Au;
    auto badHdr = cynfi::deserializeCynfiModel(corruptHdr);
    CHECK(!badHdr.ok());
    CHECK(badHdr.status().code == cynfi::StatusCode::ChecksumMismatch);

    // Payload CRC32 corruption must fail
    auto corruptPay = bytes;
    corruptPay[bytes.size() - 17] ^= 0xFFu;
    auto badPay = cynfi::deserializeCynfiModel(corruptPay);
    CHECK(!badPay.ok());
    CHECK(badPay.status().code == cynfi::StatusCode::ChecksumMismatch);

    // File save / load round-trip
    const auto tmpPath = std::filesystem::temp_directory_path() / "cynfi_test_roundtrip.cynfi";
    REQUIRE(cynfi::saveCynfiFile(pkg, tmpPath).ok());
    auto fileRes = cynfi::loadCynfiFile(tmpPath);
    REQUIRE(fileRes.ok());
    CHECK(fileRes.value().interpNetwork.has_value());
    CHECK(fileRes.value().extrapNetwork.has_value());
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
}

TEST_CASE("Saving replaces a file at once: the previous one is never rewritten, no truncated file is a success") {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "cynfi_test_save";
    std::error_code ec;
    fs::remove_all(dir, ec);
    REQUIRE(fs::create_directories(dir));
    const fs::path file = dir / "model.cynfi";

    const auto package = [](cynfi::NfiPreset preset, float photoMargin) {
        cynfi::NfiModelPackage pkg{};
        pkg.config.preset = preset;
        pkg.config.opticalFlow.photoMargin = photoMargin;
        auto net = cynnl::CpuNetwork::create(cynfi::makeNfiNetworkConfig(preset, 3));
        REQUIRE(net.ok());
        pkg.interpNetwork = std::move(net.value());
        return pkg;
    };
    const auto oldPkg = package(cynfi::NfiPreset::Tiny, 0.03f), newPkg = package(cynfi::NfiPreset::Balanced, 0.06f);
    const auto marginOf = [](const fs::path& p) {
        auto r = cynfi::loadCynfiFile(p);
        return r.ok() ? r.value().config.opticalFlow.photoMargin : -1.0f; // -1: not a complete model
    };

    SUBCASE("the previous file is not written to") {
        // A second name of the previous file: writing in place would change it.
        const fs::path oldFile = dir / "previous.cynfi";
        REQUIRE(cynfi::saveCynfiFile(oldPkg, file).ok());
        fs::create_hard_link(file, oldFile);
        REQUIRE(cynfi::saveCynfiFile(newPkg, file).ok());
        CHECK(marginOf(file) == doctest::Approx(0.06f));
        CHECK(marginOf(oldFile) == doctest::Approx(0.03f));

        const std::vector<cynfi::Float4> black(16 * 16, {0.0f, 0.0f, 0.0f, 1.0f}), white(16 * 16, {1.0f, 1.0f, 1.0f, 1.0f});
        const fs::path image = dir / "image.ppm", oldImage = dir / "previous.ppm";
        const auto lastByte = [](const fs::path& p) {
            std::ifstream ifs(p, std::ios::binary | std::ios::ate);
            CHECK(ifs.tellg() == std::streamoff{13 + 16 * 16 * 3});
            ifs.seekg(-1, std::ios::end);
            return ifs.get();
        };
        REQUIRE(cynfi::writePpm(image, black, 16, 16).ok());
        fs::create_hard_link(image, oldImage);
        REQUIRE(cynfi::writePpm(image, white, 16, 16).ok());
        CHECK(lastByte(image) == 255);
        CHECK(lastByte(oldImage) == 0);
    }
    SUBCASE("a failed save returns an error and keeps the previous file") {
        // A directory cannot be replaced by a file.
        const fs::path target = dir / "directory.cynfi";
        REQUIRE(fs::create_directories(target / "content"));
        CHECK(cynfi::saveCynfiFile(newPkg, target).code == cynfi::StatusCode::IoError);
        CHECK(fs::is_directory(target / "content"));
        CHECK(cynfi::saveCynfiFile(newPkg, dir / "missing" / "model.cynfi").code == cynfi::StatusCode::IoError);
    }
#ifdef _WIN32
    SUBCASE("the end of the file cannot be written") {
        // Another program holds a lock on the last bytes of the new file: like a full disk, only the
        // last write fails.
        REQUIRE(cynfi::saveCynfiFile(oldPkg, file).ok());
        auto bytes = cynfi::serializeCynfiModel(newPkg);
        REQUIRE(bytes.ok());
        const DWORD tail = static_cast<DWORD>((bytes.value().size() - 1u) / 4096u * 4096u);
        const HANDLE h = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                     FILE_ATTRIBUTE_NORMAL, nullptr);
        REQUIRE(h != INVALID_HANDLE_VALUE);
        REQUIRE(LockFile(h, tail, 0, 1u << 20, 0) != 0);
        const auto st = cynfi::saveCynfiFile(newPkg, file);
        CloseHandle(h);
        INFO("save: " << (st.ok() ? std::string("ok") : st.message));
        CHECK(marginOf(file) == doctest::Approx(st.ok() ? 0.06f : 0.03f));
    }
#endif
    uint32_t temporaries = 0;
    for (const auto& e : fs::directory_iterator(dir)) temporaries += (e.path().extension() == ".tmp") ? 1u : 0u;
    CHECK(temporaries == 0u);
    fs::remove_all(dir, ec);
}

TEST_CASE("Softmax 3x3 refinement kernel strict energy conservation and gamut bounds") {
    cynfi::PixelBlendContext ctx{};
    ctx.c0Safe = {0.2f, 0.4f, 0.8f};
    ctx.c1Safe = {0.7f, 0.3f, 0.1f};
    for (uint32_t j = 0; j < 9u; ++j) {
        ctx.tapColors[j] = {0.1f + 0.08f * j, 0.2f + 0.05f * j, 0.15f + 0.07f * j};
        ctx.tapMaskBias[j] = (j == 0u || j == 8u) ? -8.0f : 0.0f;
    }

    cynnl::Rng rng(777);
    for (int trial = 0; trial < 64; ++trial) {
        std::array<float, cynfi::kNfiOutputDim> logits{};
        for (float& v : logits) {
            v = rng.nextUniform(-6.0f, 6.0f);
        }
        float vis = -1.0f;
        std::array<float, 9> w{};
        const cynfi::Float3 out = cynfi::reconstructFromLogits(ctx, logits, &vis, &w);

        CHECK(vis >= 0.0f);
        CHECK(vis <= 1.0f);

        float sumW = 0.0f;
        for (float wi : w) {
            CHECK(wi >= 0.0f);
            CHECK(wi <= 1.0f);
            sumW += wi;
        }
        CHECK(sumW == doctest::Approx(1.0f).epsilon(1e-5));

        // Convex combination: output cannot exceed [min, max] of inputs
        CHECK(out.x >= 0.0f);
        CHECK(out.x <= 1.0f);
        CHECK(out.y >= 0.0f);
        CHECK(out.y <= 1.0f);
        CHECK(out.z >= 0.0f);
        CHECK(out.z <= 1.0f);
    }
}

TEST_CASE("UI overlay composite preserves opaque HUD pixels with exact zero error") {
    const uint32_t W = 64, H = 64;
    std::vector<cynfi::Float4> frame(W * H, {0.25f, 0.50f, 0.75f, 1.0f});
    std::vector<cynfi::Float4> ui(W * H, {0.0f, 0.0f, 0.0f, 0.0f});

    // Opaque crosshair pixel
    ui[10 * W + 10] = {0.1f, 1.0f, 0.25f, 1.0f};
    // Semi-transparent HUD pixel
    ui[20 * W + 20] = {0.8f, 0.2f, 0.1f, 0.5f};

    auto straight = frame;
    cynfi::compositeUiCpu(straight, ui, W, H, false);
    CHECK(straight[10 * W + 10].r == 0.1f);
    CHECK(straight[10 * W + 10].g == 1.0f);
    CHECK(straight[10 * W + 10].b == 0.25f);
    CHECK(straight[20 * W + 20].r == doctest::Approx(0.8f * 0.5f + 0.25f * 0.5f));
    CHECK(straight[5 * W + 5].r == 0.25f);

    // Premultiplied alpha
    auto premul = frame;
    ui[20 * W + 20] = {0.4f, 0.1f, 0.05f, 0.5f};
    cynfi::compositeUiCpu(premul, ui, W, H, true);
    CHECK(premul[10 * W + 10].g == 1.0f);
    CHECK(premul[20 * W + 20].r == doctest::Approx(0.4f + 0.25f * 0.5f));
}

TEST_CASE("SceneCutDetector triggers on hard camera cut and stays quiet on smooth motion") {
    cynfi::SyntheticSceneConfig sc{};
    sc.width = 128;
    sc.height = 72;
    sc.includeHud = false;

    const auto f0 = cynfi::renderSyntheticScene3D(0.0f, sc);
    const auto f1 = cynfi::renderSyntheticScene3D(1.0f, sc);

    cynfi::LumaPyramid p0{}, p1{};
    cynfi::buildLumaPyramidCpu(f0.color, sc.width, sc.height, p0);
    cynfi::buildLumaPyramidCpu(f1.color, sc.width, sc.height, p1);

    cynfi::SceneCutConfig cutCfg{};
    const auto smoothStats = cynfi::detectSceneCutCpu(p0, p1, f0.mvToNext, f1.mvToPrev, cutCfg);
    CHECK(!smoothStats.isSceneCut);

    // Hard scene cut frame
    sc.sceneCutAlt = true;
    const auto fCut = cynfi::renderSyntheticScene3D(1.0f, sc);
    cynfi::LumaPyramid pCut{};
    cynfi::buildLumaPyramidCpu(fCut.color, sc.width, sc.height, pCut);
    const auto cutStats = cynfi::detectSceneCutCpu(p0, pCut, f0.mvToNext, fCut.mvToPrev, cutCfg);
    CHECK(cutStats.isSceneCut);
}
