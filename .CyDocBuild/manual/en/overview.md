---
id: overview
title: CyNFI
description: Choose interpolation, extrapolation and your integration path.
section: Guides
order: 0
revision: 2
---

## Start here {#start}

CyNFI 0.2.0 is a C++20 library for frame generation, built on CyNNL 0.4.x. It has a pure CPU path and an optional Vulkan 1.3/Slang path. The source distribution includes a synthetic scene, a trainer and a benchmark. It does not include a pretrained model or a graphical application.

1. [Build the library](doc:build#cpu-build).
2. [Generate your first CPU frame](doc:cpu#example) with the analytical backend.
3. [Prepare engine inputs](doc:pipeline#inputs) and integrate [Vulkan recording](doc:vulkan#recording) when needed.
4. [Train a model](doc:training#train) and [save or load it](doc:models#loading).

## Choose a mode {#modes}

| Mode | Required images | Meaning of fraction |
| --- | --- | --- |
| Interpolation | Earlier I0 and later I1 | `t` between 0 and 1 |
| Extrapolation | Two latest images I0 and I1 | `dt` after I1, clamped to 0 through 1.5 |

×2 produces one generated frame, ×3 two, and ×4 three. `multiplierFractions()` returns 0.5; 1/3 and 2/3; or 0.25, 0.5 and 0.75. The multi-frame APIs reuse flow preparation for one image pair.

Interpolation needs the later frame. Extrapolation avoids waiting for it, but compute time and prediction artifacts remain. Evaluate quality and latency with your actual content.

## Read the manual {#reading}

Use the tree to browse, search to find a function, and the language selector to switch between complete English and French editions. The same page IDs and section anchors work in both languages. The HTML reader works locally with its complete `DocData/` directory; it needs no web server. The library uses the MIT license; dependency notices accompany the export.
