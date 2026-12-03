cmake_minimum_required(VERSION 3.24)

project(CyNFI
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Frame Interpolation - Real-time Frame Interpolation & Zero-Latency Extrapolation (C++20 + Slang + Vulkan 1.3 + CyNNL 0.3)"
    LANGUAGES C CXX
)

set(_cynfi_is_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cynfi_is_top_level ON)
endif()

option(CYNFI_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynfi_vk)" ON)
option(CYNFI_BUILD_TESTS      "Build unit and parity tests"                 ${_cynfi_is_top_level})
option(CYNFI_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ${_cynfi_is_top_level})
option(CYNFI_BUILD_CLI        "Build cynfi-train CLI tool"                  ${_cynfi_is_top_level})

# ---------------------------------------------------------------------------
# CyNNL 0.3.x: add_subdirectory(CYNNL_DIR) by default, or find_package(CyNNL 0.3)
# when CYNFI_USE_INSTALLED_CYNNL=ON (installed package: cynnl::core / cynnl::vk).
# ---------------------------------------------------------------------------
option(CYNFI_USE_INSTALLED_CYNNL "Use an installed CyNNL 0.3 package (find_package) instead of CYNNL_DIR" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL"
    CACHE PATH "Path to the CyNNL 0.3 source directory (used when CYNFI_USE_INSTALLED_CYNNL=OFF)")
get_filename_component(_cynnl_abs_dir "${CYNNL_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT TARGET cynnl::core)
    if(CYNFI_USE_INSTALLED_CYNNL)
        find_package(CyNNL 0.3 CONFIG REQUIRED)
    else()
        if(NOT EXISTS "${_cynnl_abs_dir}/CMakeLists.txt")
            message(FATAL_ERROR "CyNFI requires CyNNL 0.3. Set -DCYNNL_DIR=/path/to/CyNNL (got '${_cynnl_abs_dir}') "
                                "or -DCYNFI_USE_INSTALLED_CYNNL=ON with CMAKE_PREFIX_PATH.")
        endif()
        file(STRINGS "${_cynnl_abs_dir}/CMakeLists.txt" _cynnl_version_line REGEX "^[ \t]*VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
        if(NOT _cynnl_version_line MATCHES "VERSION (0\\.3\\.[0-9]+)")
            message(FATAL_ERROR "CyNFI requires CyNNL 0.3.x (found: ${_cynnl_version_line})")
        endif()

        set(CYNNL_ENABLE_VULKAN ${CYNFI_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${_cynnl_abs_dir}" "${CMAKE_CURRENT_BINARY_DIR}/cynnl")
    endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchDeps)

function(cynfi_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    set_target_properties(${target_name} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)
        target_compile_definitions(${target_name} PUBLIC NOMINMAX PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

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
# Target: cynfi_vk (ALIAS cynfi::vk) - Vulkan 1.3 + Slang + CyNNL 0.3 inline evaluators
# ---------------------------------------------------------------------------
if(CYNFI_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    if(NOT TARGET cynnl::vk)
        message(FATAL_ERROR "CYNFI_ENABLE_VULKAN=ON requires the cynnl::vk target of CyNNL 0.3")
    endif()
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynfi_train (ALIAS cynfi::train) + CLI cynfi-train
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
if(CYNFI_ENABLE_VULKAN AND TARGET cynfi::vk)
    target_link_libraries(cynfi_train PUBLIC cynfi::vk)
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
