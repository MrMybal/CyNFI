add_executable(cynfi-bench
    main_bench.cpp
)
target_link_libraries(cynfi-bench PRIVATE cynfi::train cynfi::vk cynfi::vk_tools)
cynfi_configure_target(cynfi-bench)
