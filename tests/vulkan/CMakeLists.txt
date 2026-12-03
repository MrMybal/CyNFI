add_executable(cynfi-tests-vulkan
    main_vk_tests.cpp
)
target_link_libraries(cynfi-tests-vulkan PRIVATE cynfi::train cynfi::vk doctest::doctest)
# CyNNL 0.3 headless host (validation layers + CYNNL_VK_* environment variables). Only available
# with add_subdirectory(CyNNL): CyNNL 0.3.0 does not install/export cynnl::vk_headless.
if(TARGET cynnl::vk_headless)
    target_link_libraries(cynfi-tests-vulkan PRIVATE cynnl::vk_headless)
    target_compile_definitions(cynfi-tests-vulkan PRIVATE CYNFI_TESTS_HAVE_HEADLESS_HOST=1)
else()
    message(STATUS "CyNFI: cynnl::vk_headless not available, Vulkan tests use StandaloneVkDevice (no validation layers)")
endif()
cynfi_configure_target(cynfi-tests-vulkan)
add_test(NAME cynfi-tests-vulkan COMMAND cynfi-tests-vulkan)
