cmake_minimum_required(VERSION 3.24)

project(CyNFI
    VERSION 0.2.0
    DESCRIPTION "Cy Neural Frame Interpolation - Real-time Frame Interpolation & Zero-Latency Extrapolation (C++20 + Slang + Vulkan 1.3 + CyNNL 0.4)"
    LANGUAGES C CXX
)

set(_cynfi_is_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cynfi_is_top_level ON)
endif()

option(CYNFI_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynfi_vk)"                 ON)
option(CYNFI_BUILD_TESTS      "Build unit and parity tests"                                 ${_cynfi_is_top_level})
option(CYNFI_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"                   ${_cynfi_is_top_level})
option(CYNFI_BUILD_CLI        "Build cynfi-train CLI tool"                                  ${_cynfi_is_top_level})
option(CYNFI_EMBED_SPIRV      "Embed the SPIR-V of CyNFI's compute programs in cynfi_vk (OFF: the host gives them)" ON)
option(CYNFI_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyNFI targets (/WX, -Werror)" OFF)

# Cyngine build conditions (docs/BuildManifest.md). The engine compiles CyNFI's sources itself;
# these options reproduce its compiler options and its four build tiers in a standalone build.
option(CYNFI_CYNGINE_STRICT "Compile CyNFI (and CyNNL) with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYNFI_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYNFI_CYNGINE_STRICT)")
set_property(CACHE CYNFI_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CYNFI_CYNGINE_TIER STREQUAL "")
    if(NOT CYNFI_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYNFI_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYNFI_CYNGINE_TIER}')")
    endif()
    if(NOT _cynfi_is_top_level)
        message(FATAL_ERROR "CYNFI_CYNGINE_TIER is for a standalone CyNFI build only")
    endif()
    set(CYNFI_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says (CyNNL's
    # targets included: they are configured below and get the same tier).
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "")
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CYNFI_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CYNFI_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CYNFI_WARNINGS_AS_ERRORS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# ---------------------------------------------------------------------------
# CyNNL 0.4.x: add_subdirectory(CYNNL_DIR) by default, or find_package(CyNNL 0.4)
# when CYNFI_USE_INSTALLED_CYNNL=ON (installed package: cynnl::core / cynnl::vk).
# ---------------------------------------------------------------------------
option(CYNFI_USE_INSTALLED_CYNNL "Use an installed CyNNL 0.4 package (find_package) instead of CYNNL_DIR" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL"
    CACHE PATH "Path to the CyNNL 0.4 source directory (used when CYNFI_USE_INSTALLED_CYNNL=OFF)")
get_filename_component(_cynnl_abs_dir "${CYNNL_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

set(_cynfi_cynnl_subproject OFF)
if(NOT TARGET cynnl::core)
    if(CYNFI_USE_INSTALLED_CYNNL)
        find_package(CyNNL 0.4 CONFIG REQUIRED)
        if(CyNNL_VERSION VERSION_GREATER_EQUAL 0.5)
            message(FATAL_ERROR "CyNFI requires CyNNL 0.4.x (found ${CyNNL_VERSION})")
        endif()
    else()
        if(NOT EXISTS "${_cynnl_abs_dir}/CMakeLists.txt")
            message(FATAL_ERROR "CyNFI requires CyNNL 0.4. Set -DCYNNL_DIR=/path/to/CyNNL (got '${_cynnl_abs_dir}') "
                                "or -DCYNFI_USE_INSTALLED_CYNNL=ON with CMAKE_PREFIX_PATH.")
        endif()
        file(STRINGS "${_cynnl_abs_dir}/CMakeLists.txt" _cynnl_version_line REGEX "^[ \t]*VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
        if(NOT _cynnl_version_line MATCHES "VERSION (0\\.4\\.[0-9]+)")
            message(FATAL_ERROR "CyNFI requires CyNNL 0.4.x (found: ${_cynnl_version_line})")
        endif()

        set(CYNNL_ENABLE_VULKAN ${CYNFI_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        if(CYNFI_CYNGINE_STRICT)
            set(CYNNL_CYNGINE_STRICT ON CACHE BOOL "" FORCE)
        endif()
        # CyNNL's programs follow CyNFI's choice unless CYNNL_EMBED_SPIRV is set explicitly.
        if(NOT DEFINED CACHE{CYNNL_EMBED_SPIRV})
            set(CYNNL_EMBED_SPIRV ${CYNFI_EMBED_SPIRV} CACHE BOOL "Embed the SPIR-V of CyNNL's compute programs in cynnl_vk")
        endif()
        add_subdirectory("${_cynnl_abs_dir}" "${CMAKE_CURRENT_BINARY_DIR}/cynnl")
        set(_cynfi_cynnl_subproject ON)
    endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Third-party code (third_party/README.md): doctest for the tests. Nothing is downloaded.
# ---------------------------------------------------------------------------
if(CYNFI_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNFI_DOCTEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH
        "Directory containing doctest/doctest.h (default: CyNFI's third_party)")
    if(NOT EXISTS "${CYNFI_DOCTEST_DIR}/doctest/doctest.h")
        message(FATAL_ERROR "CyNFI: ${CYNFI_DOCTEST_DIR}/doctest/doctest.h not found (CYNFI_DOCTEST_DIR)")
    endif()
    add_library(cynfi_doctest INTERFACE)
    target_include_directories(cynfi_doctest SYSTEM INTERFACE "${CYNFI_DOCTEST_DIR}")
    add_library(doctest::doctest ALIAS cynfi_doctest)
endif()

# ---------------------------------------------------------------------------
# Compiler options
# ---------------------------------------------------------------------------
# Tier of a Cyngine build (CYNFI_CYNGINE_TIER): optimisation, NDEBUG and the engine's definitions.
function(cynfi_apply_cyngine_tier target_name)
    if(CYNFI_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYNFI_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target_name} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYNFI_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYNFI_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYNFI_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target_name} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()

# Options of a Cyngine build that are not warnings (C runtime, floating point, debug info).
function(cynfi_apply_cyngine_strict target_name)
    if(NOT CYNFI_CYNGINE_STRICT)
        return()
    endif()
    if(MSVC)
        # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
        target_compile_options(${target_name} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
        target_compile_definitions(${target_name} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
        set_target_properties(${target_name} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_link_options(${target_name} PRIVATE /DEBUG)
    else()
        target_compile_options(${target_name} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
        target_link_options(${target_name} PRIVATE -fuse-ld=lld)
        # Cyngine links libstdc++ statically into the executable.
        get_target_property(_type ${target_name} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${target_name} PRIVATE -static-libstdc++ -static-libgcc)
        endif()
    endif()
    cynfi_apply_cyngine_tier(${target_name})
endfunction()

function(cynfi_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    set_target_properties(${target_name} PROPERTIES CXX_EXTENSIONS OFF)
    cynfi_apply_cyngine_strict(${target_name})
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNFI_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PUBLIC NOMINMAX PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        # -Wno-missing-field-initializers: the Vulkan idiom `VkFooInfo info{VK_STRUCTURE_TYPE_FOO_INFO};`
        # deliberately value-initializes the remaining members.
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNFI_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# CyNNL refuses CYNNL_CYNGINE_TIER when it is not the top-level project: a tier build of CyNFI applies
# the tier to the CyNNL targets it configured itself, so that both libraries are built the same way.
if(_cynfi_cynnl_subproject AND NOT CYNFI_CYNGINE_TIER STREQUAL "")
    foreach(_t IN ITEMS cynnl_core cynnl_vk cynnl_vk_headless cynnl_volk)
        if(TARGET ${_t})
            get_target_property(_type ${_t} TYPE)
            if(NOT _type STREQUAL "INTERFACE_LIBRARY")
                cynfi_apply_cyngine_tier(${_t})
            endif()
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Target: cynfi_core (ALIAS cynfi::core) - Pure C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynfi_core STATIC
    src/core/format.cpp
    src/core/scene_cut.cpp
    src/core/optical_flow.cpp
    src/core/warp.cpp
    src/core/neural_blend.cpp
    src/core/ui_composite.cpp
    src/core/session.cpp
    src/core/synthetic_scene.cpp
)
add_library(cynfi::core ALIAS cynfi_core)

target_include_directories(cynfi_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynfi_core PUBLIC cynnl::core)
set_target_properties(cynfi_core PROPERTIES
    CYNFI_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)
cynfi_configure_target(cynfi_core)

# ---------------------------------------------------------------------------
# Targets: cynfi_vk (ALIAS cynfi::vk) - Vulkan 1.3 + Slang + CyNNL 0.4 inline evaluators,
#          cynfi_vk_tools (ALIAS cynfi::vk_tools) - standalone device and synchronous helpers
# ---------------------------------------------------------------------------
if(CYNFI_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    if(NOT TARGET cynnl::vk)
        message(FATAL_ERROR "CYNFI_ENABLE_VULKAN=ON requires the cynnl::vk target of CyNNL 0.4")
    endif()
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynfi_train (ALIAS cynfi::train) + CLI cynfi-train. Offline trainer (a tool): with Vulkan
# it owns its own device through cynfi::vk_tools.
# ---------------------------------------------------------------------------
add_library(cynfi_train STATIC
    src/train/trainer.cpp
)
add_library(cynfi::train ALIAS cynfi_train)
target_include_directories(cynfi_train
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynfi_train PUBLIC cynfi::core)
if(CYNFI_ENABLE_VULKAN AND TARGET cynfi::vk_tools)
    target_sources(cynfi_train PRIVATE src/train/trainer_gpu.cpp)
    target_link_libraries(cynfi_train PUBLIC cynfi::vk_tools)
    target_compile_definitions(cynfi_train PUBLIC CYNFI_HAS_VULKAN=1)
endif()
cynfi_configure_target(cynfi_train)

if(CYNFI_BUILD_CLI)
    add_executable(cynfi-train src/train/main_cli.cpp)
    target_link_libraries(cynfi-train PRIVATE cynfi::train)
    cynfi_configure_target(cynfi-train)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNFI_BUILD_TESTS)
    enable_testing()

    add_executable(cynfi-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_exposure_and_config.cpp
        tests/cpu/test_format_and_ui.cpp
        tests/cpu/test_grad_check.cpp
        tests/cpu/test_pipeline_cpu.cpp
        tests/cpu/test_robustness_cpu.cpp
        tests/cpu/test_train_cpu.cpp
    )
    target_link_libraries(cynfi-tests-cpu PRIVATE cynfi::train doctest::doctest)
    cynfi_configure_target(cynfi-tests-cpu)
    add_test(NAME cynfi-tests-cpu COMMAND cynfi-tests-cpu)

    if(CYNFI_ENABLE_VULKAN AND TARGET cynfi::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNFI_BUILD_BENCHMARKS AND CYNFI_ENABLE_VULKAN AND TARGET cynfi::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
