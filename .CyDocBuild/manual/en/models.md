---
id: models
title: Model packages
description: Load, save and validate the versioned .cynfi format.
section: Reference
order: 6
revision: 3
parent: overview
---

## Load and save {#loading}

Include `<cynfi/core/format.hpp>`. `loadCynfiFile(path)` returns `Result<NfiModelPackage>`; check it before moving the package to `CpuNfiSession::createFromModel()`. `saveCynfiFile(pkg, path)` returns `Status` and replaces the file at once: on failure the previous file is left as it was. In-memory equivalents are `deserializeCynfiModel(bytes)` and `serializeCynfiModel(pkg)`.

`NfiModelPackage` contains `config` and optional interpolation/extrapolation `cynnl::CpuNetwork` instances. The network contract is 32 inputs, 10 outputs, identity encoding and one network; validation also checks topology compatibility. Use `makeNfiNetworkConfig(preset)` rather than constructing an unrelated network. Neural backend selection does not supply trained weights.

For Vulkan, create the session with the desired configuration and size a staging range with `prepareModelPackage()` and record the transfer with `recordUploadModelPackage()` (tools may use `uploadModelPackageSync()` from `cynfi::vk_tools`). Keep the model configuration and session configuration consistent.

## Binary layout {#format}

The writer emits format v2; the reader also accepts v1. Fields are little-endian. The header occupies 64 bytes and identifies version, flags, preset, dimensions, section count, total size and header/payload CRC32 checksums. Section table entries occupy 32 bytes; section payloads are aligned to 64 bytes.

| Section | Contents |
| --- | --- |
| `CONF` | Pipeline configuration, 60 bytes serialized field by field; booleans stored as u32 0/1 |
| `NINT` | Optional serialized CyNNL interpolation network |
| `NEXT` | Optional serialized CyNNL extrapolation network |

V1 stores the configuration as a raw structure; the compatibility reader uses the low byte of each boolean. Do not write host structures directly when producing v2 files.

## Validation and failures {#validation}

The loader checks section bounds, CRC32, duplicate/unknown tags, flags and preset consistency, configuration ranges and network compatibility. One to three sections are accepted; a valid configuration is required even for an analytical-only package. The writer applies the same configuration/network constraints.

Handle failed results as errors; do not continue with a partially parsed package. CRC32 detects corruption and is not an authenticity signature. Exchange models only through trusted channels and retain the original file when diagnosing failures.
