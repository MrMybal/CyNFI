---
id: vulkan
title: Vulkan integration
description: Record synthesis into host-owned command buffers.
section: Integration
order: 4
revision: 4
parent: pipeline
---

## Ownership and buffers {#ownership}

Include `<cynfi/vk/session.hpp>` and link `cynfi::vk`. Create a `cynfi::vk::VkNfiSession` with `create(ctx, info)`. The session keeps a shared CyNNL `VkContext` but never owns the host device or queue. Keep those objects valid until GPU work has completed and the session is destroyed.

`VkFrameInputs` uses non-owning storage-buffer slices for the [same layouts as the CPU](doc:pipeline#inputs). Supply `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`, sufficient size, and offsets aligned to `minStorageBufferOffsetAlignment`. The host owns allocations, resource lifetime, command-buffer submission and external synchronization. Timestamp readbacks and model transfers may need additional transfer usage.

## Recording {#recording}

1. Create a session with the frame dimensions, pipeline config and requested backend.
2. For neural reconstruction, get the staging size from `prepareModelPackage(pkg)`, write it into host-visible memory you own, and record `recordUploadModelPackage(cmd, pkg, staging)`. The session never submits, waits or maps memory; `cynfi::vk_tools` offers synchronous `*Sync` helpers for tools and tests.
3. Record `recordPrepareFlow(cmd, inputs)` once per pair.
4. Record `recordSynthesizeFrame(cmd, inputs, request, outColor)` for each desired fraction, checking every returned status.
5. Submit and wait using the host's normal synchronization before reusing or freeing resources.

`recordGenerateFrame()` combines preparation and synthesis for one output. `recordGenerateMultiFrame()` does the same for ×2/×3/×4, with one output slice per generated frame. On an error, a command buffer may contain earlier passes: discard it rather than submitting partial work.

In a stream, give each image a stable nonzero ID in `VkFrameInputs::frameId0` / `frameId1`: when the old I1 becomes the next I0, its luminance pyramid is kept instead of being built again. IDs follow the recording order. If you discard a command buffer that recorded successfully, or submit one several times, pass 0 for both IDs in the next call.

When `maxFramesInFlight > 0`, call `beginFrame(slot)` only after the previous GPU work using that slot completes. This recycles descriptor pools when push descriptors are unavailable. A zero value retains implicit recycling and is appropriate only with few frames in flight.

## Backends and timing {#backends}

`Auto`, `Analytical`, `GpuFp16`, `GpuDp4a`, `GpuCoopMat` and `GpuCoopVec` are GPU-session choices. Support varies by device. FP16/DP4a/CoopVec use CyNNL's inline inference bindings; CoopMat uses a CyNFI cooperative-matrix kernel. Check creation/setBackend status and `activeBackend()` rather than assuming a requested path was selected. CoopVec requires a network with an identity encoding, which every preset has; the driver takes a few seconds to compile it the first time, so keep a pipeline cache between runs.

`VkStageTimestampSlots` reserves eight timestamps: flow, warp, blend and UI each use two slots. Read results after the work completes. Scene-cut statistics are read with `recordSceneCutStatsReadback(cmd, dst)` then `decodeSceneCutStats()` once the work has completed. `lastWarp0Buffer()` and `lastWarp1Buffer()` are diagnostics whose fourth channel is not alpha: it holds the analytical visibility and the visible depth (-1 for a hole). Their memory holds intermediates during the next `record*` call: read them after `recordSynthesizeFrame` and before it.

Run the Vulkan test executable with `--validation` on your target GPU. A successful shader build does not verify driver behavior or application synchronization.
