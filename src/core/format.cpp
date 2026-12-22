// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/format.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace cynfi {

namespace {

constexpr char kCynfiMagic[8] = {'C', 'Y', 'N', 'F', 'I', '\0', '\r', '\n'};

// CONF section layout (60 bytes, little-endian, field by field so it does not depend on the
// compiler's struct padding or bool representation):
//   u32 preset | f32 x6 SceneCutConfig | u32 photometric flags | i32 searchRadiusCoarse
//   | f32 photoMargin, smoothnessWeight, maxFlowPx | f32 depthOcclusionEps, extrapMaxSafeFlowPx
//   | u32 enableExtrapAccel
// Photometric flags: bit 0 = enablePhotometricRefinement, bit 1 = !refineEngineMotionVectors. Bit 1 is
// only set for a non-default value: such a file is refused by readers older than the flag, every other
// file is unchanged.
// Version 1 files memcpy'd an MSVC struct of the same size: the two bools are single bytes followed
// by 3 padding bytes (offsets 28 and 56), so v1 reads only the low byte of those words.
constexpr size_t kConfSectionBytes = 60u;
constexpr size_t kConfBoolOffsetPhoto = 28u;
constexpr size_t kConfBoolOffsetAccel = 56u;
constexpr uint32_t kConfPhotoFlagKeepEngineMv = 2u;

template <typename T>
void appendBytes(std::vector<uint8_t>& dst, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* ptr = reinterpret_cast<const uint8_t*>(&val);
    dst.insert(dst.end(), ptr, ptr + sizeof(T));
}

std::vector<uint8_t> encodeConfSection(const NfiPipelineConfig& cfg) {
    std::vector<uint8_t> out;
    out.reserve(kConfSectionBytes);
    appendBytes(out, static_cast<uint32_t>(cfg.preset));
    appendBytes(out, cfg.sceneCut.meanLumaDiffThresh);
    appendBytes(out, cfg.sceneCut.warpedLumaSadThresh);
    appendBytes(out, cfg.sceneCut.rawLumaSadThresh);
    appendBytes(out, cfg.sceneCut.mvDivergenceThresh);
    appendBytes(out, cfg.sceneCut.mvConsistencyEpsPx);
    appendBytes(out, cfg.sceneCut.maxSafeMvPx);
    appendBytes(out, (cfg.opticalFlow.enablePhotometricRefinement ? 1u : 0u) |
                     (cfg.opticalFlow.refineEngineMotionVectors ? 0u : kConfPhotoFlagKeepEngineMv));
    appendBytes(out, cfg.opticalFlow.searchRadiusCoarse);
    appendBytes(out, cfg.opticalFlow.photoMargin);
    appendBytes(out, cfg.opticalFlow.smoothnessWeight);
    appendBytes(out, cfg.opticalFlow.maxFlowPx);
    appendBytes(out, cfg.warp.depthOcclusionEps);
    appendBytes(out, cfg.warp.extrapMaxSafeFlowPx);
    appendBytes(out, static_cast<uint32_t>(cfg.warp.enableExtrapAccel ? 1u : 0u));
    return out;
}

template <typename T>
T readAt(std::span<const uint8_t> bytes, size_t offset) noexcept {
    T v{};
    std::memcpy(&v, bytes.data() + offset, sizeof(T));
    return v;
}

Status decodeBool(std::span<const uint8_t> conf, size_t offset, uint32_t version, bool& out) {
    // v1: one bool byte (0/1) + 3 padding bytes of unspecified content. v2: a u32 that must be 0/1.
    const uint32_t v = (version == 1u) ? static_cast<uint32_t>(conf[offset]) : readAt<uint32_t>(conf, offset);
    if (v > 1u) {
        return Status::error(StatusCode::InvalidFormat, "CONF section holds an invalid boolean value");
    }
    out = (v != 0u);
    return Status::success();
}

Status decodeConfSection(std::span<const uint8_t> conf, uint32_t version, NfiPipelineConfig& cfg) {
    if (conf.size() != kConfSectionBytes) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CONF section size");
    }
    const uint32_t preset = readAt<uint32_t>(conf, 0);
    if (!isValidPreset(preset)) {
        return Status::error(StatusCode::InvalidFormat, "CONF section holds an unknown preset");
    }
    cfg.preset = static_cast<NfiPreset>(preset);
    cfg.sceneCut.meanLumaDiffThresh  = readAt<float>(conf, 4);
    cfg.sceneCut.warpedLumaSadThresh = readAt<float>(conf, 8);
    cfg.sceneCut.rawLumaSadThresh    = readAt<float>(conf, 12);
    cfg.sceneCut.mvDivergenceThresh  = readAt<float>(conf, 16);
    cfg.sceneCut.mvConsistencyEpsPx  = readAt<float>(conf, 20);
    cfg.sceneCut.maxSafeMvPx         = readAt<float>(conf, 24);
    // v1: one bool byte (0/1) + 3 padding bytes of unspecified content. v2: the photometric flags.
    const uint32_t photoFlags = (version == 1u) ? static_cast<uint32_t>(conf[kConfBoolOffsetPhoto])
                                                : readAt<uint32_t>(conf, kConfBoolOffsetPhoto);
    if (photoFlags > (version == 1u ? 1u : (1u | kConfPhotoFlagKeepEngineMv))) {
        return Status::error(StatusCode::InvalidFormat, "CONF section holds invalid photometric flags");
    }
    cfg.opticalFlow.enablePhotometricRefinement = (photoFlags & 1u) != 0u;
    cfg.opticalFlow.refineEngineMotionVectors   = (photoFlags & kConfPhotoFlagKeepEngineMv) == 0u;
    cfg.opticalFlow.searchRadiusCoarse = readAt<int32_t>(conf, 32);
    cfg.opticalFlow.photoMargin        = readAt<float>(conf, 36);
    cfg.opticalFlow.smoothnessWeight   = readAt<float>(conf, 40);
    cfg.opticalFlow.maxFlowPx          = readAt<float>(conf, 44);
    cfg.warp.depthOcclusionEps         = readAt<float>(conf, 48);
    cfg.warp.extrapMaxSafeFlowPx       = readAt<float>(conf, 52);
    if (Status st = decodeBool(conf, kConfBoolOffsetAccel, version, cfg.warp.enableExtrapAccel); !st.ok()) {
        return st;
    }
    if (Status st = validatePipelineConfig(cfg); !st.ok()) {
        return Status::error(StatusCode::InvalidFormat, "CONF section: " + st.message);
    }
    return Status::success();
}

Status validatePackageNetwork(const std::optional<cynnl::CpuNetwork>& net, const char* what) {
    if (!net.has_value()) return Status::success();
    if (Status st = validateNfiNetworkConfig(net->config()); !st.ok()) {
        return Status::error(st.code, std::string(what) + ": " + st.message);
    }
    return Status::success();
}

void padToAlignment(std::vector<uint8_t>& buf, uint64_t align) {
    const uint64_t aligned = cynnl::alignUp64(buf.size(), align);
    if (aligned > buf.size()) {
        buf.resize(static_cast<size_t>(aligned), 0u);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// .cynfi Binary Serialization & Deserialization (CRC32-checked, zero Vulkan)
// ---------------------------------------------------------------------------
Result<std::vector<uint8_t>> serializeCynfiModel(const NfiModelPackage& pkg) {
    struct SectionData {
        char tag[4];
        std::vector<uint8_t> bytes;
    };

    std::vector<SectionData> sections;
    sections.reserve(3);

    if (Status st = validatePipelineConfig(pkg.config); !st.ok()) return st;
    if (Status st = validatePackageNetwork(pkg.interpNetwork, "Interp network"); !st.ok()) return st;
    if (Status st = validatePackageNetwork(pkg.extrapNetwork, "Extrap network"); !st.ok()) return st;

    // 1. CONF section
    sections.push_back({{'C', 'O', 'N', 'F'}, encodeConfSection(pkg.config)});

    uint32_t flags = 0u;
    if (pkg.interpNetwork.has_value()) {
        auto netBytes = cynnl::serializeNetwork(*pkg.interpNetwork, cynnl::SaveFlags::Default);
        if (!netBytes.ok()) {
            return Status::error(netBytes.status().code,
                                 "Failed to serialize Interp CyNNL network: " + netBytes.status().message);
        }
        flags |= static_cast<uint32_t>(CynfiFileFlags::HasInterpNet);
        sections.push_back({{'N', 'I', 'N', 'T'}, std::move(netBytes.value())});
    }
    if (pkg.extrapNetwork.has_value()) {
        auto netBytes = cynnl::serializeNetwork(*pkg.extrapNetwork, cynnl::SaveFlags::Default);
        if (!netBytes.ok()) {
            return Status::error(netBytes.status().code,
                                 "Failed to serialize Extrap CyNNL network: " + netBytes.status().message);
        }
        flags |= static_cast<uint32_t>(CynfiFileFlags::HasExtrapNet);
        sections.push_back({{'N', 'E', 'X', 'T'}, std::move(netBytes.value())});
    }

    const uint64_t tableOffset = sizeof(CynfiFileHeader);
    const uint64_t tableBytes = sections.size() * sizeof(CynfiSectionEntry);
    uint64_t curOffset = cynnl::alignUp64(tableOffset + tableBytes, kCynfiSectionAlignment);

    std::vector<CynfiSectionEntry> entries(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = 0u;
        entries[i].offset = curOffset;
        entries[i].byteSize = sections[i].bytes.size();
        entries[i].crc32 = cynnl::crc32(sections[i].bytes);
        entries[i].reserved = 0u;
        curOffset = cynnl::alignUp64(curOffset + sections[i].bytes.size(), kCynfiSectionAlignment);
    }

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(curOffset));
    out.resize(sizeof(CynfiFileHeader), 0u);

    for (const auto& e : entries) {
        appendBytes(out, e);
    }
    padToAlignment(out, kCynfiSectionAlignment);

    for (size_t i = 0; i < sections.size(); ++i) {
        out.insert(out.end(), sections[i].bytes.begin(), sections[i].bytes.end());
        padToAlignment(out, kCynfiSectionAlignment);
    }

    CynfiFileHeader hdr{};
    std::memcpy(hdr.magic, kCynfiMagic, 8);
    hdr.formatVersion = kCynfiFormatVersion;
    hdr.flags = flags;
    hdr.preset = static_cast<uint32_t>(pkg.config.preset);
    hdr.featureDim = kNfiFeatureDim;
    hdr.outputDim = kNfiOutputDim;
    hdr.sectionCount = static_cast<uint32_t>(sections.size());
    hdr.headerSize = sizeof(CynfiFileHeader);
    hdr.totalFileSize = out.size();
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + sizeof(CynfiFileHeader),
                                                             out.size() - sizeof(CynfiFileHeader)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr),
                                                            offsetof(CynfiFileHeader, headerCrc32)));

    std::memcpy(out.data(), &hdr, sizeof(CynfiFileHeader));
    return out;
}

Result<NfiModelPackage> deserializeCynfiModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynfiFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Buffer smaller than CynfiFileHeader");
    }

    CynfiFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynfiFileHeader));

    if (std::memcmp(hdr.magic, kCynfiMagic, 8) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cynfi magic header");
    }
    if (hdr.formatVersion != kCynfiFormatVersion && hdr.formatVersion != 1u) {
        return Status::error(StatusCode::Unsupported, "Unsupported .cynfi format version");
    }
    if (hdr.headerSize != sizeof(CynfiFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cynfi header size");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "Truncated or mismatched .cynfi totalFileSize");
    }

    const uint32_t expectedHdrCrc = cynnl::crc32(
        std::span<const uint8_t>(bytes.data(), offsetof(CynfiFileHeader, headerCrc32)));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynfi header CRC32 mismatch");
    }

    const uint32_t expectedPayloadCrc = cynnl::crc32(
        bytes.subspan(sizeof(CynfiFileHeader)));
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynfi payload CRC32 mismatch");
    }

    if (hdr.featureDim != kNfiFeatureDim || hdr.outputDim != kNfiOutputDim) {
        return Status::error(StatusCode::Unsupported, "Incompatible .cynfi feature/output dimensions");
    }
    if (!isValidPreset(hdr.preset)) {
        return Status::error(StatusCode::InvalidFormat, "Unknown preset in .cynfi header");
    }
    constexpr uint32_t kKnownFlags = static_cast<uint32_t>(CynfiFileFlags::HasInterpNet) |
                                     static_cast<uint32_t>(CynfiFileFlags::HasExtrapNet);
    if ((hdr.flags & ~kKnownFlags) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "Unknown .cynfi header flags");
    }
    // At most CONF + NINT + NEXT (a forged huge count is rejected before any arithmetic on it).
    if (hdr.sectionCount == 0u || hdr.sectionCount > 3u) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cynfi section count");
    }

    const size_t size = bytes.size();
    const uint64_t tableEnd = sizeof(CynfiFileHeader) +
                              static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynfiSectionEntry);
    if (tableEnd > size) {
        return Status::error(StatusCode::InvalidFormat, "Section table exceeds file bounds");
    }

    NfiModelPackage pkg{};
    bool foundConf = false;
    bool foundInterp = false;
    bool foundExtrap = false;
    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        CynfiSectionEntry entry{};
        std::memcpy(&entry,
                    bytes.data() + sizeof(CynfiFileHeader) + static_cast<size_t>(i) * sizeof(CynfiSectionEntry),
                    sizeof(CynfiSectionEntry));

        // Overflow-safe bounds: the payload lies after the section table and inside the file.
        if (entry.offset < tableEnd || entry.offset > size || entry.byteSize > size - entry.offset) {
            return Status::error(StatusCode::InvalidFormat, "Section payload out of bounds");
        }
        const auto secSpan = bytes.subspan(static_cast<size_t>(entry.offset),
                                           static_cast<size_t>(entry.byteSize));
        if (cynnl::crc32(secSpan) != entry.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "Section CRC32 mismatch");
        }

        if (std::memcmp(entry.tag, "CONF", 4) == 0) {
            if (foundConf) return Status::error(StatusCode::InvalidFormat, "Duplicate CONF section");
            if (Status st = decodeConfSection(secSpan, hdr.formatVersion, pkg.config); !st.ok()) return st;
            foundConf = true;
        } else if (std::memcmp(entry.tag, "NINT", 4) == 0 || std::memcmp(entry.tag, "NEXT", 4) == 0) {
            const bool isInterp = std::memcmp(entry.tag, "NINT", 4) == 0;
            bool& found = isInterp ? foundInterp : foundExtrap;
            if (found) return Status::error(StatusCode::InvalidFormat, "Duplicate network section");
            auto netRes = cynnl::deserializeNetwork(secSpan);
            if (!netRes.ok()) {
                return Status::error(netRes.status().code,
                                     std::string("Failed to deserialize ") + (isInterp ? "NINT" : "NEXT") +
                                         " network: " + netRes.status().message);
            }
            (isInterp ? pkg.interpNetwork : pkg.extrapNetwork) = std::move(netRes.value());
            found = true;
        } else {
            return Status::error(StatusCode::InvalidFormat, "Unknown .cynfi section tag");
        }
    }

    if (!foundConf) {
        return Status::error(StatusCode::InvalidFormat, "Missing required CONF section");
    }
    if (static_cast<uint32_t>(pkg.config.preset) != hdr.preset) {
        return Status::error(StatusCode::InvalidFormat, "Header preset does not match the CONF section");
    }
    if (foundInterp != hasCynfiFlag(hdr.flags, CynfiFileFlags::HasInterpNet) ||
        foundExtrap != hasCynfiFlag(hdr.flags, CynfiFileFlags::HasExtrapNet)) {
        return Status::error(StatusCode::InvalidFormat, "Header flags do not match the network sections");
    }
    if (Status st = validatePackageNetwork(pkg.interpNetwork, "Interp network"); !st.ok()) return st;
    if (Status st = validatePackageNetwork(pkg.extrapNetwork, "Extrap network"); !st.ok()) return st;

    return pkg;
}

namespace {

// `path` as UTF-8, for messages: path::string() throws on names the system code page cannot represent.
std::string pathText(const std::filesystem::path& path) {
    try {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    } catch (...) {
        return "<unprintable path>";
    }
}

// Writes a temporary file of its own beside `path`, closes and checks it, then renames it over `path`.
// On failure the previous file is untouched and the temporary one is removed.
// Same as cynnl::writeFileAtomically, which only exists from CyNNL 0.4.2 (CyNFI accepts every 0.4.x).
Status saveFileAtomically(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    static std::atomic<uint32_t> counter{0u}; // separates the saves of this process, the random part the processes
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".%08x-%x.tmp", static_cast<unsigned>(std::random_device{}()),
                  static_cast<unsigned>(counter.fetch_add(1u, std::memory_order_relaxed)));
    std::filesystem::path tmp = path;
    tmp += suffix;

    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Unable to open file for writing: " + pathText(tmp));
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    ofs.close(); // writes the last block: check after it, not before
    std::error_code ec;
    if (ofs.fail()) {
        std::filesystem::remove(tmp, ec);
        return Status::error(StatusCode::IoError, "Failed to write file: " + pathText(path));
    }
    std::filesystem::rename(tmp, path, ec);
#ifdef _WIN32
    // Windows refuses to replace a file that an antivirus, an indexer or a reader holds: try again for
    // about half a second.
    for (uint32_t delayMs = 1u; ec && delayMs <= 256u; delayMs *= 2u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
        std::filesystem::rename(tmp, path, ec);
    }
#endif
    if (ec) {
        const std::string reason = ec.message();
        std::filesystem::remove(tmp, ec);
        return Status::error(StatusCode::IoError, "Unable to replace file: " + pathText(path) + " (" + reason + ")");
    }
    return Status::success();
}

} // namespace

Status saveCynfiFile(const NfiModelPackage& pkg, const std::filesystem::path& path) {
    auto res = serializeCynfiModel(pkg);
    if (!res.ok()) {
        return res.status();
    }
    return saveFileAtomically(path, res.value());
}

Result<NfiModelPackage> loadCynfiFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Unable to open .cynfi file: " + path.string());
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return Status::error(StatusCode::InvalidFormat, "Empty .cynfi file: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return Status::error(StatusCode::IoError, "Failed reading .cynfi file: " + path.string());
    }
    return deserializeCynfiModel(buf);
}

// ---------------------------------------------------------------------------
// Image Quality Metrics (PSNR & SSIM) and PPM Export
// ---------------------------------------------------------------------------
QualityMetrics computeImageMetrics(std::span<const Float4> pred,
                                   std::span<const Float4> gt,
                                   uint32_t width,
                                   uint32_t height,
                                   std::span<const uint8_t> regionMask) {
    QualityMetrics m{};
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0 || pred.size() < n || gt.size() < n) {
        return m;
    }

    const bool useMask = (regionMask.size() >= n);
    double sumSq = 0.0;
    uint32_t count = 0;

    for (size_t i = 0; i < n; ++i) {
        if (useMask && regionMask[i] == 0u) {
            continue;
        }
        const double dr = static_cast<double>(std::clamp(pred[i].r, 0.0f, 1.0f)) -
                          static_cast<double>(std::clamp(gt[i].r, 0.0f, 1.0f));
        const double dg = static_cast<double>(std::clamp(pred[i].g, 0.0f, 1.0f)) -
                          static_cast<double>(std::clamp(gt[i].g, 0.0f, 1.0f));
        const double db = static_cast<double>(std::clamp(pred[i].b, 0.0f, 1.0f)) -
                          static_cast<double>(std::clamp(gt[i].b, 0.0f, 1.0f));
        sumSq += (dr * dr + dg * dg + db * db) / 3.0;
        ++count;
    }

    m.pixelCount = count;
    if (count == 0) {
        return m;
    }

    m.mse = sumSq / static_cast<double>(count);
    m.psnr = (m.mse <= 1e-12) ? 100.0 : (10.0 * std::log10(1.0 / m.mse));

    // Local 8x8 block SSIM over luminance (clamped luma computed once per pixel: the overlapping
    // windows read every pixel ~8 times)
    std::vector<float> lumaX(n), lumaY(n);
    for (size_t i = 0; i < n; ++i) {
        lumaX[i] = std::clamp(rgbToLuma(pred[i]), 0.0f, 1.0f);
        lumaY[i] = std::clamp(rgbToLuma(gt[i]), 0.0f, 1.0f);
    }
    constexpr double C1 = 0.01 * 0.01;
    constexpr double C2 = 0.03 * 0.03;
    double ssimSum = 0.0;
    uint32_t blocks = 0;
    const uint32_t step = (width >= 16 && height >= 16) ? 4u : 1u;
    const uint32_t win  = std::min<uint32_t>(8u, std::min(width, height));

    for (uint32_t y0 = 0; y0 + win <= height; y0 += step) {
        for (uint32_t x0 = 0; x0 + win <= width; x0 += step) {
            double muX = 0.0, muY = 0.0;
            uint32_t bCount = 0;
            for (uint32_t dy = 0; dy < win; ++dy) {
                for (uint32_t dx = 0; dx < win; ++dx) {
                    const size_t idx = static_cast<size_t>(y0 + dy) * width + (x0 + dx);
                    if (useMask && regionMask[idx] == 0u) continue;
                    muX += lumaX[idx];
                    muY += lumaY[idx];
                    ++bCount;
                }
            }
            if (bCount < 4) continue;
            muX /= bCount;
            muY /= bCount;

            double varX = 0.0, varY = 0.0, covXY = 0.0;
            for (uint32_t dy = 0; dy < win; ++dy) {
                for (uint32_t dx = 0; dx < win; ++dx) {
                    const size_t idx = static_cast<size_t>(y0 + dy) * width + (x0 + dx);
                    if (useMask && regionMask[idx] == 0u) continue;
                    const double lx = lumaX[idx] - muX;
                    const double ly = lumaY[idx] - muY;
                    varX += lx * lx;
                    varY += ly * ly;
                    covXY += lx * ly;
                }
            }
            varX /= bCount;
            varY /= bCount;
            covXY /= bCount;

            const double num = (2.0 * muX * muY + C1) * (2.0 * covXY + C2);
            const double den = (muX * muX + muY * muY + C1) * (varX + varY + C2);
            ssimSum += num / std::max(den, 1e-12);
            ++blocks;
        }
    }

    m.ssim = (blocks > 0) ? (ssimSum / static_cast<double>(blocks)) : 1.0;
    return m;
}

Status writePpm(const std::filesystem::path& path,
                std::span<const Float4> rgba,
                uint32_t width,
                uint32_t height) {
    if (rgba.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "RGBA span too small for PPM export");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    std::vector<uint8_t> file(header.size() + static_cast<size_t>(width) * height * 3u);
    std::copy(header.begin(), header.end(), file.begin());
    uint8_t* rgb = file.data() + header.size();
    auto toSrgbByte = [](float x) -> uint8_t {
        const float c = std::clamp(x, 0.0f, 1.0f);
        const float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
    };
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        rgb[i * 3u + 0u] = toSrgbByte(rgba[i].r);
        rgb[i * 3u + 1u] = toSrgbByte(rgba[i].g);
        rgb[i * 3u + 2u] = toSrgbByte(rgba[i].b);
    }
    return saveFileAtomically(path, file);
}

} // namespace cynfi
