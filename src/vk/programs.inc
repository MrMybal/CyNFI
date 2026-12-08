// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT
//
// Every compute program cynfi_vk loads: the one list. src/vk/CMakeLists.txt reads it to compile the
// SPIR-V at build time, and cynfi::vk::nfiSpirvPrograms() (cynfi/vk/shader_source.hpp) exposes it at
// run time. docs/BuildManifest.md explains how a host compiles them itself.
//
// CYNFI_PROGRAM(name, source, entry point, profile, capabilities, defines, use)
//   name          SPIR-V file <name>.spv and the key of IShaderBinarySource::spirv()
//   source        file in shaders/kernels/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
//   use           Required (VkNfiSession::create fails without it), Training (required when
//                 enableTraining), Optional (a missing program disables that blend path)
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public. Keep one entry per line (CMake
// parses this file).

// Stage 1: luma pyramid + scene-cut detector
CYNFI_PROGRAM(luma_down4, "luma_pyramid.slang", "mainLumaDown4", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(luma_down2, "luma_pyramid.slang", "mainLumaDown2", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(scene_cut_stats, "luma_pyramid.slang", "mainSceneCutStats", "spirv_1_5", "", "", Required)
// Stage 2: hybrid optical flow
CYNFI_PROGRAM(flow_refine_level, "hybrid_flow.slang", "mainRefineFlowLevel", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(flow_hybrid_fuse, "hybrid_flow.slang", "mainHybridFlowFuse", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(flow_fb_gate, "hybrid_flow.slang", "mainFlowFbGate", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(flow_fb_err, "hybrid_flow.slang", "mainFlowFbErr", "spirv_1_5", "", "", Required)
// Stage 3: deterministic closest-Z splat and bilinear gather
CYNFI_PROGRAM(warp_clear, "warp_z.slang", "mainWarpClear", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(warp_splat_key, "warp_z.slang", "mainWarpSplatKey", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(warp_splat_index, "warp_z.slang", "mainWarpSplatIndex", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(warp_resolve_win, "warp_z.slang", "mainWarpResolveWin", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(warp_gather, "warp_z.slang", "mainWarpGather", "spirv_1_5", "", "", Required)
// Stage 4: neural blend and inpaint (FP16 / DP4a / CoopVec through CyNNL's inline evaluators)
CYNFI_PROGRAM(blend_analytical, "neural_blend_inline.slang", "mainBlendAnalytical", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(blend_inline_fp16, "neural_blend_inline.slang", "mainBlendInlineFp16", "spirv_1_5", "", "", Required)
CYNFI_PROGRAM(blend_inline_dp4a, "neural_blend_dp4a.slang", "mainBlendInlineDp4a", "spirv_1_6", "sm_6_4", "", Optional)
CYNFI_PROGRAM(blend_inline_coopmat, "neural_blend_coopmat.slang", "mainBlendInlineCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "", Optional)
CYNFI_PROGRAM(blend_inline_coopvec, "neural_blend_coopvec.slang", "mainBlendInlineCoopVec", "spirv_1_6", "spvCooperativeVectorNV", "", Optional)
// Stage 5: UI / HUD composite
CYNFI_PROGRAM(ui_composite, "ui_composite.slang", "mainCompositeUi", "spirv_1_5", "", "", Required)
// GPU training (features, reconstruction, dL/dlogits for VkNetwork::recordTrainBackward)
CYNFI_PROGRAM(train_extract_features, "nfi_train_kernels.slang", "mainExtractTrainFeatures", "spirv_1_5", "", "", Training)
CYNFI_PROGRAM(train_reconstruct, "nfi_train_kernels.slang", "mainReconstructFromLogits", "spirv_1_5", "", "", Training)
CYNFI_PROGRAM(train_output_grad, "nfi_train_kernels.slang", "mainComputeNfiOutputGrad", "spirv_1_5", "", "", Training)
