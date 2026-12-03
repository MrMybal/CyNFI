---
id: cpu
title: CPU integration
description: Create a session, generate frames and reuse streaming data.
section: Integration
order: 3
revision: 1
parent: pipeline
---

## First analytical frame {#example}

Include `<cynfi/core/session.hpp>` and link `cynfi::core`. This complete program generates 2304 pixels from a constant-color pair. The analytical backend needs no trained network.

```cpp
#include <cynfi/core/session.hpp>
#include <iostream>
#include <utility>
#include <vector>

int main() {
    cynfi::CpuNfiSessionCreateInfo info;
    info.backend = cynfi::Backend::Analytical;
    auto result = cynfi::CpuNfiSession::create(info);
    if (!result.ok()) {
        std::cerr << result.status().message << '\n';
        return 1;
    }
    auto session = std::move(result).value();
    constexpr unsigned width = 64, height = 36;
    std::vector<cynfi::Float4> first(width * height, {0.2f, 0.4f, 0.6f, 1.0f});
    auto second = first;
    std::vector<cynfi::Float4> output(width * height);
    cynfi::CpuFrameInputs inputs;
    inputs.width = width;
    inputs.height = height;
    inputs.color0 = first;
    inputs.color1 = second;
    cynfi::FrameGenerateRequest request;
    request.mode = cynfi::GenerationMode::Interpolation;
    request.fraction = 0.5f;
    cynfi::FrameGenerateDiagnostics diagnostics;
    auto status = session.generateFrame(inputs, request, output, &diagnostics);
    if (!status.ok()) {
        std::cerr << status.message << '\n';
        return 1;
    }
    std::cout << output.size() << " pixels generated\n";
}
```

Check every `Result` or `Status` before reading its value. Error text is in `status.message` or `result.status().message`.

## Public session operations {#api}

| Operation | Usage |
| --- | --- |
| `CpuNfiSession::create(info)` | Create from `CpuNfiSessionCreateInfo` and pipeline configuration |
| `createFromModel(pkg, backend, useEmaWeights)` | Create using a loaded model package |
| `setInterpNetwork(net)`, `setExtrapNetwork(net)` | Install compatible CyNNL networks by value |
| `setBackend(backend)` | Select Auto, Analytical, CpuFp32, CpuFp16 or CpuDp4a; GPU choices are rejected |
| `generateFrame(inputs, request, output, diagnostics)` | Write one frame into a caller-owned output span |
| `generateMultiFrame(inputs, mode, multiplier, outputs, diagnostics)` | Fill a vector of generated frames, preparing flow once |

`Auto` chooses the CPU FP32 neural path when the needed network exists; missing networks use analytical reconstruction. Inspect `FrameGenerateDiagnostics::activeBackend`, `usedSceneCutFallback` and `usedExtrapGuardrail` to understand actual processing.

## Streaming and lifetime {#streaming}

Input spans are non-owning: keep their arrays alive throughout the call. A session owns scratch buffers and networks; use separate sessions for concurrent processing. Set nonzero `frameId0/1` to stable IDs for image content. When the old I1 becomes the next I0, reuse its ID so the session can reuse its luminance pyramid. Never reuse an ID for modified pixels.

Use [the input contract](doc:pipeline#inputs) for motion, depth and HUD conventions and [model loading](doc:models#loading) to replace the analytical example with trained inference.
