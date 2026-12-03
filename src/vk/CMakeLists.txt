# CyNFI Vulkan runtime: Slang kernels compiled with CyNNL 0.3's cynnl_add_slang_shader()
# (slangc resolved by CyNNL, depfile-tracked imports, CyNNL public modules on the include path).

add_library(cynfi_vk STATIC
    session_vk.cpp
    device_helper.cpp
)
add_library(cynfi::vk ALIAS cynfi_vk)

set(CYNFI_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")

if(NOT CYNNL_PUBLIC_SLANG_DEPS)
    get_property(CYNNL_PUBLIC_SLANG_DEPS GLOBAL PROPERTY CYNNL_PUBLIC_SLANG_DEPS)
endif()

set(CYNFI_SLANG_DEPS
    "${PROJECT_SOURCE_DIR}/shaders/public/cynfi.slang"
    ${CYNNL_PUBLIC_SLANG_DEPS}
)

# cynfi_shader(<name> <source> <entry> [PROFILE p] [CAPABILITIES c...])
function(cynfi_shader name source entry)
    cmake_parse_arguments(ARG "" "PROFILE" "CAPABILITIES" ${ARGN})
    if(NOT ARG_PROFILE)
        set(ARG_PROFILE spirv_1_5)
    endif()
    cynnl_add_slang_shader(
        NAME ${name}
        SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/${source}"
        ENTRY ${entry}
        STAGE compute
        PROFILE ${ARG_PROFILE}
        CAPABILITIES ${ARG_CAPABILITIES}
        NAMESPACE cynfi::shaders
        INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/shaders/public" "${PROJECT_SOURCE_DIR}/shaders/kernels"
        OUTPUT_DIR "${CYNFI_SHADER_GEN_DIR}"
        DEPENDS ${CYNFI_SLANG_DEPS}
        TARGET cynfi_vk
    )
endfunction()

# Stage 1: Luma pyramid + SceneCutDetector
cynfi_shader(luma_down4       luma_pyramid.slang mainLumaDown4)
cynfi_shader(luma_down2       luma_pyramid.slang mainLumaDown2)
cynfi_shader(scene_cut_stats  luma_pyramid.slang mainSceneCutStats)

# Stage 2: Hybrid Optical Flow
cynfi_shader(flow_refine_level hybrid_flow.slang mainRefineFlowLevel)
cynfi_shader(flow_hybrid_fuse  hybrid_flow.slang mainHybridFlowFuse)
cynfi_shader(flow_fb_gate      hybrid_flow.slang mainFlowFbGate)
cynfi_shader(flow_fb_err       hybrid_flow.slang mainFlowFbErr)

# Stage 3: Deterministic Closest-Z Splat & Bilinear Gather Warp
cynfi_shader(warp_clear       warp_z.slang mainWarpClear)
cynfi_shader(warp_splat_key   warp_z.slang mainWarpSplatKey)
cynfi_shader(warp_splat_index warp_z.slang mainWarpSplatIndex)
cynfi_shader(warp_resolve_win warp_z.slang mainWarpResolveWin)
cynfi_shader(warp_gather      warp_z.slang mainWarpGather)

# Stage 4: NeuralBlendAndInpaint. FP16 / DP4a / CoopVec use CyNNL 0.3's inline inference contract
# (cynnlEvalInline*); CoopMat stays a CyNFI subgroup kernel (CyNNL has no inline CoopMat evaluator).
cynfi_shader(blend_analytical     neural_blend_inline.slang  mainBlendAnalytical)
cynfi_shader(blend_inline_fp16    neural_blend_inline.slang  mainBlendInlineFp16)
cynfi_shader(blend_inline_dp4a    neural_blend_dp4a.slang    mainBlendInlineDp4a
             PROFILE spirv_1_6 CAPABILITIES sm_6_4)
cynfi_shader(blend_inline_coopmat neural_blend_coopmat.slang mainBlendInlineCoopMat
             PROFILE spirv_1_6 CAPABILITIES spvCooperativeMatrixKHR)
cynfi_shader(blend_inline_coopvec neural_blend_coopvec.slang mainBlendInlineCoopVec
             PROFILE spirv_1_6 CAPABILITIES spvCooperativeVectorNV)

# Stage 5: UI / HUD Composite
cynfi_shader(ui_composite ui_composite.slang mainCompositeUi)

# GPU training kernels (features, reconstruction, dL/dlogits for VkNetwork::recordTrainBackward)
cynfi_shader(train_extract_features nfi_train_kernels.slang mainExtractTrainFeatures)
cynfi_shader(train_reconstruct      nfi_train_kernels.slang mainReconstructFromLogits)
cynfi_shader(train_output_grad      nfi_train_kernels.slang mainComputeNfiOutputGrad)

target_include_directories(cynfi_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cynfi_vk
    PUBLIC
        cynfi::core
        cynnl::vk
)

set_target_properties(cynfi_vk PROPERTIES
    CYNFI_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)
cynfi_configure_target(cynfi_vk)
