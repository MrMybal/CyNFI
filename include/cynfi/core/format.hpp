// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynfi/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace cynfi {

inline constexpr uint32_t kCynfiFormatVersion    = 2u; // v2: CONF written field by field (v1 still readable)
inline constexpr uint64_t kCynfiSectionAlignment = 64ull;

enum class CynfiFileFlags : uint32_t {
    None            = 0u,
    HasInterpNet    = 1u << 0,
    HasExtrapNet    = 1u << 1
};

[[nodiscard]] constexpr CynfiFileFlags operator|(CynfiFileFlags a, CynfiFileFlags b) noexcept {
    return static_cast<CynfiFileFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr bool hasCynfiFlag(uint32_t flags, CynfiFileFlags bit) noexcept {
    return (flags & static_cast<uint32_t>(bit)) != 0u;
}

struct CynfiFileHeader {
    char     magic[8];        // "CYNFI\0\r\n"
    uint32_t formatVersion;   // 2 (1 accepted on load)
    uint32_t flags;           // CynfiFileFlags bitmask
    uint32_t preset;          // NfiPreset
    uint32_t featureDim;      // 32
    uint32_t outputDim;       // 10
    uint32_t sectionCount;    // 1..3
    uint32_t headerSize;      // 64
    uint32_t reserved0;       // Explicit padding for 8-byte alignment
    uint64_t totalFileSize;
    uint32_t payloadCrc32;    // CRC32 over bytes [headerSize .. totalFileSize)
    uint32_t headerCrc32;     // CRC32 over bytes [0 .. offsetof(headerCrc32))
    uint8_t  reserved[8];
};
static_assert(sizeof(CynfiFileHeader) == 64, "CynfiFileHeader must be 64 bytes");

struct CynfiSectionEntry {
    char     tag[4];          // "CONF", "NINT", "NEXT"
    uint32_t flags;
    uint64_t offset;          // 64-byte aligned offset from file start
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynfiSectionEntry) == 32, "CynfiSectionEntry must be 32 bytes");

struct NfiModelPackage {
    NfiPipelineConfig config{};
    std::optional<cynnl::CpuNetwork> interpNetwork;
    std::optional<cynnl::CpuNetwork> extrapNetwork;
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeCynfiModel(const NfiModelPackage& pkg);
[[nodiscard]] Result<NfiModelPackage>      deserializeCynfiModel(std::span<const uint8_t> bytes);

// Replaces `path` at once: on failure the previous file is left as it was.
[[nodiscard]] Status                  saveCynfiFile(const NfiModelPackage& pkg,
                                                    const std::filesystem::path& path);
[[nodiscard]] Result<NfiModelPackage> loadCynfiFile(const std::filesystem::path& path);

} // namespace cynfi
