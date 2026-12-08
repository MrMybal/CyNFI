add_executable(cynfi-tests-vulkan
    main_vk_tests.cpp
)
target_link_libraries(cynfi-tests-vulkan PRIVATE cynfi::train cynfi::vk cynfi::vk_tools doctest::doctest)
# The host-contract test loads CyNFI's programs from the files the build wrote.
target_compile_definitions(cynfi-tests-vulkan PRIVATE "CYNFI_TEST_NFI_SPIRV_DIR=\"${CYNFI_SPIRV_OUTPUT_DIR}\"")
add_dependencies(cynfi-tests-vulkan cynfi_spirv)
# CyNNL 0.4 headless host (validation layers + CYNNL_VK_* environment variables). Only available
# with add_subdirectory(CyNNL): CyNNL does not install/export cynnl::vk_headless.
if(TARGET cynnl::vk_headless)
    target_link_libraries(cynfi-tests-vulkan PRIVATE cynnl::vk_headless)
    target_compile_definitions(cynfi-tests-vulkan PRIVATE CYNFI_TESTS_HAVE_HEADLESS_HOST=1)
else()
    message(STATUS "CyNFI: cynnl::vk_headless not available, Vulkan tests use StandaloneVkDevice (no validation layers)")
endif()
cynfi_configure_target(cynfi-tests-vulkan)
add_test(NAME cynfi-tests-vulkan COMMAND cynfi-tests-vulkan)

# Demand 5 of Cyngine's handoff: the public module compiles when a shader of another project imports
# it with Cyveyl's options (scalar layout, spirv_1_6), next to CyNNL's module. Build-time check only.
cynnl_add_slang_shader(
    NAME cyveyl_import_probe
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/tests/cyveyl_import_probe.slang"
    ENTRY hostCynfiProbe
    STAGE compute
    PROFILE spirv_1_6
    EXTRA_ARGS -fvk-use-scalar-layout
    NAMESPACE cynfi::tests
    INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/shaders/public"
    OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/probe"
    DEPENDS "${PROJECT_SOURCE_DIR}/shaders/public/cynfi.slang"
)
add_custom_target(cynfi_cyveyl_import_probe ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/probe/cyveyl_import_probe.spv")
