// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

// Where cynfi_vk's compute programs come from.
//
// CyNFI compiles every program to SPIR-V at build time (slangc, src/vk/programs.inc) and never
// compiles a shader at run time. By default the SPIR-V is embedded in the library. A host that
// compiles the programs itself (an engine with its own shader build), or that ships them as files,
// gives them to CyNFI through the same interface CyNNL uses, cynnl::vk::IShaderBinarySource, set in
// VkNfiSessionCreateInfo::shaderSource:
//
//     cynfi::vk::NfiSpirvLibrary spirv;
//     if (auto n = spirv.loadDirectory("Shaders/CyNFI", /*requireAll=*/true); !n.ok()) { ... }
//     cynfi::vk::VkNfiSessionCreateInfo info{};
//     info.shaderSource = &spirv;         // must outlive the session
//
// CyNNL's own programs come from ExternalVkContext::shaderSource (cynnl::vk::SpirvLibrary): the two
// lists are separate, and a name of one list is unknown to the other's library.
//
// A program the source does not have falls back to the embedded one. Built without embedded SPIR-V
// (CYNFI_EMBED_SPIRV=OFF), a missing Required program makes VkNfiSession::create fail, a missing
// Training program fails create when enableTraining is set, and a missing Optional one (DP4a,
// CoopMat and CoopVec blends) disables that path.

#pragma once

#include "cynfi/core/types.hpp"

#include "cynnl/vk/shader_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynfi::vk {

using IShaderBinarySource = cynnl::vk::IShaderBinarySource;

enum class NfiProgramUse : uint8_t {
    Required = 0, // every session
    Training = 1, // sessions created with enableTraining
    Optional = 2, // one blend path (DP4a, CoopMat, CoopVec); missing = path disabled
};

// One compute program (one line of src/vk/programs.inc). Strings are static.
struct NfiSpirvProgramInfo {
    const char*   name;         // <name>.spv, key of IShaderBinarySource::spirv()
    const char*   source;       // file in shaders/kernels/
    const char*   entryPoint;   // compute entry point
    const char*   profile;      // slangc -profile
    const char*   capabilities; // slangc -capability, space separated ("" = none)
    const char*   defines;      // slangc -D, space separated ("" = none)
    NfiProgramUse use;
};

// Every program cynfi_vk may load, in the order of programs.inc.
[[nodiscard]] std::span<const NfiSpirvProgramInfo> nfiSpirvPrograms() noexcept;
[[nodiscard]] const NfiSpirvProgramInfo* findNfiSpirvProgram(std::string_view name) noexcept;

// True when this build of cynfi_vk embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedNfiSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedNfiSpirv(std::string_view name) noexcept;

// An IShaderBinarySource that owns copies of CyNFI's programs (memory or files). Its storage goes
// through CyNNL's host allocator (cynnl::setHostAllocator).
class NfiSpirvLibrary final : public IShaderBinarySource {
public:
    NfiSpirvLibrary();
    ~NfiSpirvLibrary() override;
    NfiSpirvLibrary(NfiSpirvLibrary&&) noexcept;
    NfiSpirvLibrary& operator=(NfiSpirvLibrary&&) noexcept;
    NfiSpirvLibrary(const NfiSpirvLibrary&) = delete;
    NfiSpirvLibrary& operator=(const NfiSpirvLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of nfiSpirvPrograms().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of nfiSpirvPrograms(); returns how many were
    // read. requireAll: a missing file is an error (nothing is kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynfi::vk
