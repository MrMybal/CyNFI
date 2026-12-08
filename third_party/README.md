# Third-party code

Everything CyNFI builds or includes from outside CyNFI and CyNNL is here, with its licence, so that
a build never downloads anything (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works out of the box).

| Directory | Project | Version | Licence | Used by |
|---|---|---|---|---|
| `doctest/` | [doctest](https://github.com/doctest/doctest) (`doctest.h`) | 2.4.11 | MIT (`LICENSE.txt`) | tests only, included as `<doctest/doctest.h>` (system include) |

Vulkan-Headers 1.4.350 and volk 1.4.350 come from CyNNL (`CyNNL/third_party`, the copies Cyveyl
ships). A parent project that already defines a `doctest::doctest` target keeps its own;
`CYNFI_DOCTEST_DIR` points to another copy (a directory holding `doctest/doctest.h`).

To update: replace the files, keep the licence, change the version here and in
`docs/BuildManifest.md`.
