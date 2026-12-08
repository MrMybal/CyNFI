# Manifeste de construction de CyNFI

[English](BuildManifest.md)

Ce qu'un moteur qui compile lui-même les sources de CyNFI doit savoir (c'est le cas de Cyngine,
qui ne lit pas le CMake de CyNFI). Tenu à jour à chaque version ; celui-ci décrit **CyNFI 0.2.0**,
avec **CyNNL 0.4.x**.

## Bibliothèques et sources

| Bibliothèque | Sources | Dépend de | Pour le moteur ? |
|---|---|---|---|
| `cynfi_core` | `src/core/format.cpp`, `scene_cut.cpp`, `optical_flow.cpp`, `warp.cpp`, `neural_blend.cpp`, `ui_composite.cpp`, `session.cpp`, `synthetic_scene.cpp` | `cynnl_core` | oui |
| `cynfi_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_source.cpp` | `cynfi_core`, `cynnl_vk` | oui |
| `cynfi_vk_tools` | `src/vk/tools/device_helper.cpp`, `src/vk/tools/sync_helpers.cpp` | `cynfi_vk` | **non** : crée son `VkInstance` / `VkDevice` (`StandaloneVkDevice`), soumet et attend |
| `cynfi_train` | `src/train/trainer.cpp` ; avec Vulkan, `src/train/trainer_gpu.cpp` | `cynfi_core` ; avec Vulkan `cynfi_vk_tools` | **non** : entraînement hors ligne |
| `cynfi-train` (exécutable) | `src/train/main_cli.cpp` | `cynfi_train` | non |

Dossier d'inclusion : `include/`. Les en-têtes d'outils sont sous `include/cynfi/vk/tools/` et
`include/cynfi/train/` : le moteur ne les copie pas. Aucun fichier n'est produit par CMake pour le
code C++ (pas d'en-tête de version généré).

`src/vk/programs.inc` est inclus par `src/vk/shader_source.cpp` (dossier d'inclusion `src/vk/`).

Tests : `tests/cpu/*.cpp` (`cynfi-tests-cpu`, 16 cas, sans GPU, liés à `cynfi_train`) et
`tests/vulkan/main_vk_tests.cpp` (`cynfi-tests-vulkan`, 4 cas, liés à `cynfi_vk_tools` et, quand il
existe, à `cynnl_vk_headless`). Mesures : `bench/` (facultatif).

## 1. Fichiers compilés avec des options à eux

Aucun. Pas de noyau SIMD, pas de source C, rien d'exclu selon la plateforme.

## 2. Définitions

| Définition | Où | Valeur |
|---|---|---|
| `CYNFI_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` seulement | `0` (défaut si absente) : l'hôte donne les SPIR-V (`NfiSpirvLibrary`, `VkNfiSessionCreateInfo::shaderSource`). `1` : le CMake de CyNFI embarque chaque programme (en-têtes `<nom>_spv.hpp` et `cynfi_builtin_spirv.hpp` générés, inutiles au moteur) |
| `CYNFI_HAS_VULKAN` | `cynfi_train` et ses utilisateurs | `1` quand l'entraîneur a son chemin GPU ; absente sinon |
| `CYNFI_TOOLS_NFI_SPIRV_DIR`, `CYNFI_TOOLS_CYNNL_SPIRV_DIR` | `src/vk/tools/device_helper.cpp` | dossiers des `.spv` de la construction (outils seulement) |
| `NOMINMAX` | Windows, publique | toujours |
| `_CRT_SECURE_NO_WARNINGS` | Windows, sources de CyNFI | toujours (privée) |
| `CYNGINE_BUILD_<PALIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | posées par le moteur | CyNFI n'en lit aucune ; `assert` suit `NDEBUG` |

CyNFI n'a pas de macro de trace : `CYINSIGHTLIB_ENABLED` ne change rien. Aucun `#pragma warning`,
aucun en-tête tiers inclus par le code de la bibliothèque (Vulkan et volk arrivent par CyNNL).

## 3. Programmes de shader

Compilés à la construction par `slangc` 2026.23.1 ; rien n'est compilé à l'exécution. La liste est
dans `src/vk/programs.inc` (`cynfi::vk::nfiSpirvPrograms()` la donne à l'exécution, avec l'usage de
chaque programme). Chaque programme :

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <point d'entrée>
       -profile <profil> [-capability <c>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <nom>.spv
```

Les noyaux importent les modules publics de CyNNL (`cynnl`, `cynnl_inline_eval`,
`cynnl_inline_eval_coopvec`, `cynnl_coopvec`) : il faut le dossier `shaders/public` de CyNNL 0.4
dans les `-I`.

Le moteur pose les fichiers dans `Shaders/CyNFI/` et les donne à chaque session :

```cpp
cynfi::vk::NfiSpirvLibrary spirv;                 // vit plus longtemps que la session
spirv.loadDirectory("Shaders/CyNFI", /*requireAll=*/true);
cynfi::vk::VkNfiSessionCreateInfo info{};
info.shaderSource = &spirv;                       // cynnl::vk::IShaderBinarySource
```

Depuis la mémoire : `NfiSpirvLibrary::add(nom, mots)` / `addBytes`. Tout objet qui implémente
`cynnl::vk::IShaderBinarySource` convient. Les programmes de CyNNL restent ceux de
`ExternalVkContext::shaderSource` (`cynnl::vk::SpirvLibrary`, `Shaders/CyNNL/`) : les deux listes
sont séparées.

| SPIR-V | Source (`shaders/kernels/`) | Point d'entrée | Profil | Options | Usage |
|---|---|---|---|---|---|
| `luma_down4.spv` | `luma_pyramid.slang` | `mainLumaDown4` | `spirv_1_5` | — | requis |
| `luma_down2.spv` | `luma_pyramid.slang` | `mainLumaDown2` | `spirv_1_5` | — | requis |
| `scene_cut_stats.spv` | `luma_pyramid.slang` | `mainSceneCutStats` | `spirv_1_5` | — | requis |
| `flow_refine_level.spv` | `hybrid_flow.slang` | `mainRefineFlowLevel` | `spirv_1_5` | — | requis |
| `flow_hybrid_fuse.spv` | `hybrid_flow.slang` | `mainHybridFlowFuse` | `spirv_1_5` | — | requis |
| `flow_fb_gate.spv` | `hybrid_flow.slang` | `mainFlowFbGate` | `spirv_1_5` | — | requis |
| `flow_fb_err.spv` | `hybrid_flow.slang` | `mainFlowFbErr` | `spirv_1_5` | — | requis |
| `warp_clear.spv` | `warp_z.slang` | `mainWarpClear` | `spirv_1_5` | — | requis |
| `warp_splat_key.spv` | `warp_z.slang` | `mainWarpSplatKey` | `spirv_1_5` | — | requis |
| `warp_splat_index.spv` | `warp_z.slang` | `mainWarpSplatIndex` | `spirv_1_5` | — | requis |
| `warp_resolve_win.spv` | `warp_z.slang` | `mainWarpResolveWin` | `spirv_1_5` | — | requis |
| `warp_gather.spv` | `warp_z.slang` | `mainWarpGather` | `spirv_1_5` | — | requis |
| `blend_analytical.spv` | `neural_blend_inline.slang` | `mainBlendAnalytical` | `spirv_1_5` | — | requis |
| `blend_inline_fp16.spv` | `neural_blend_inline.slang` | `mainBlendInlineFp16` | `spirv_1_5` | — | requis (chemin commun) |
| `blend_inline_dp4a.spv` | `neural_blend_dp4a.slang` | `mainBlendInlineDp4a` | `spirv_1_6` | `-capability sm_6_4` | facultatif |
| `blend_inline_coopmat.spv` | `neural_blend_coopmat.slang` | `mainBlendInlineCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` | facultatif |
| `blend_inline_coopvec.spv` | `neural_blend_coopvec.slang` | `mainBlendInlineCoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` | facultatif |
| `ui_composite.spv` | `ui_composite.slang` | `mainCompositeUi` | `spirv_1_5` | — | requis |
| `train_extract_features.spv` | `nfi_train_kernels.slang` | `mainExtractTrainFeatures` | `spirv_1_5` | — | entraînement |
| `train_reconstruct.spv` | `nfi_train_kernels.slang` | `mainReconstructFromLogits` | `spirv_1_5` | — | entraînement |
| `train_output_grad.spv` | `nfi_train_kernels.slang` | `mainComputeNfiOutputGrad` | `spirv_1_5` | — | entraînement |

Usage : sans SPIR-V embarqué, un programme **requis** absent fait échouer `VkNfiSession::create` ;
un programme **entraînement** absent la fait échouer quand `enableTraining` est posé ; un programme
**facultatif** absent coupe ce chemin de mélange (`activeBackend()` le dit). Le chemin CoopVec de
NVIDIA (`blend_inline_coopvec`) fait compiler longtemps le pilote la première fois : donner un cache
de pipelines (`ExternalVkContext::pipelineCache`) gardé d'une exécution à l'autre.

Slang signale `E39001` (liaisons explicites qui se chevauchent) pour les fichiers qui regroupent
plusieurs points d'entrée (`hybrid_flow.slang`, `warp_z.slang`, `luma_pyramid.slang`…) : chaque
point d'entrée n'utilise que ses propres liaisons, l'avertissement est sans effet ; ne pas passer
`-warnings-as-errors` sur ces fichiers.

### Module public (importé par les shaders de l'hôte)

`shaders/public/cynfi.slang` (`import cynfi;`) : extraction des caractéristiques, reconstruction,
composition de l'interface. Il ne déclare **aucune liaison** (chaque tampon est un paramètre de
fonction), n'importe rien, et tous ses noms commencent par `cynfi` / `Cynfi` / `CYNFI`. Ses
structures n'ont que des scalaires de 4 octets : même disposition en std430 et en disposition
scalaire. La construction des tests le vérifie : `tests/vulkan` compile
`shaders/tests/cyveyl_import_probe.slang`, qui importe `cynnl` et `cynfi` avec les options de
Cyveyl (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) et des liaisons de
l'hôte (jeu 3).

## 4. Bibliothèques du système

| Plateforme | Bibliothèques |
|---|---|
| Windows | aucune en plus de celles de CyNNL |
| Linux | aucune en plus de celles de CyNNL (`pthread`, `dl`) |

## 5. Dépendances

| Dépendance | Version | Cibles |
|---|---|---|
| CyNNL | **0.4.x** (vérifiée avec 0.4.0, commit `4b3812b`) | `cynnl_core` pour `cynfi_core` ; `cynnl_vk` pour `cynfi_vk` ; `cynnl_vk_headless` pour les tests Vulkan quand il existe |

Code tiers, dans `third_party/` avec sa licence (voir `third_party/README.md`) : doctest 2.4.11
(tests seulement). Vulkan-Headers et volk viennent de CyNNL (ceux de Cyveyl, 1.4.350,
`VK_NO_PROTOTYPES`). La configuration ne télécharge rien (`FETCHCONTENT_FULLY_DISCONNECTED=ON`).

## 6. Constructions regroupées (unity)

Voir la section « Vérifications » : `CMAKE_UNITY_BUILD=ON` est vérifié sur `cynfi_core` et
`cynfi_vk`.

## Conditions du moteur (ce que le code respecte)

- **Ni soumission ni attente** dans `cynfi_vk` : chaque appel enregistre dans la liste de commandes
  de l'hôte. Envoi, relecture et remise à zéro des réseaux : `prepareNetwork` puis
  `recordUploadNetwork` / `recordDownloadNetwork` + `applyDownloadNetwork` /
  `recordReinitializeNetwork`, avec des `StagingRange` que l'hôte possède ; statistiques de
  changement de scène : `recordSceneCutStatsReadback` + `decodeSceneCutStats`. Les formes
  synchrones sont dans `cynfi_vk_tools` (`cynfi/vk/tools/sync_helpers.hpp`).
- **Un seul contexte** : `VkNfiSession::create` prend le `cynnl::vk::VkContext` de l'hôte et n'en
  crée aucun. Les objets Vulkan passent tous par CyNNL, donc par
  `ExternalVkContext::allocationCallbacks`.
- **Fils** : aucun fil créé. Le chemin processeur parallélise par `cynnl::parallelFor`, qui passe
  par l'exécuteur de l'hôte (`cynnl::setParallelExecutor`).
- **Mémoire** : rien n'est gardé après la destruction de la dernière session (pas de singleton, pas
  de conteneur statique). L'objet `VkNfiSession` et `NfiSpirvLibrary` passent par
  `cynnl::setHostAllocator` ; mémoire GPU de la session : `allocatedDeviceMemoryBytes()`. Le chemin
  processeur de référence (`CpuNfiSession`) garde des `std::vector` publics, libérés avec lui.
- **Deux chemins** : choisis sur ce que le `VkContext` a activé (CoopVec, puis CoopMat, puis FP16) ;
  `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` forcent le chemin commun
  (FP16) pour tout le contexte, `setBackend(Backend::GpuFp16)` pour une session ; `activeBackend()`
  et `backendName()` le disent. Un fichier `.cynfi` se charge sur les deux.
- **Déterminisme** : `setWeightsFrozen(true)` (aucun pas d'entraînement n'est enregistré),
  `recordReinitializeNetwork(cmd, slot, staging, graine)`, `deterministicTraining` pour un
  entraînement reproductible.
- **Conventions** : écrites en tête de `include/cynfi/vk/session.hpp` (pixels, profondeur 0 près
  1 loin, mouvements en pixels dans les deux sens, aucune unité du monde).

## Vérifications

Construire avec la chaîne du moteur (Construction.md) et `-DCYNFI_CYNGINE_TIER=<Palier>`
(`Debug`, `Development`, `Test`, `Shipping`) : pose `CYNFI_CYNGINE_STRICT` (`/W4 /WX`,
`/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`, `_ITERATOR_DEBUG_LEVEL=0`, code
indépendant de la position ; `-Wall -Wextra -Wpedantic -Werror`, `-fuse-ld=lld`, libstdc++
statique sous Linux), applique le palier à CyNFI **et** aux cibles de CyNNL qu'il configure (CyNNL
refuse `CYNNL_CYNGINE_TIER` hors projet principal), et passe `CYNNL_CYNGINE_STRICT`.
`-DCYNFI_EMBED_SPIRV=OFF` construit sans SPIR-V embarqué (CyNNL suit, sauf
`CYNNL_EMBED_SPIRV` donné) ; les outils et les tests chargent alors les `.spv` des dossiers de la
construction (`$CYNFI_SPIRV_DIR` / `$CYNNL_SPIRV_DIR` pour d'autres dossiers).

Vérifié pour la 0.2.0 (Clang 23.1.7, slangc 2026.23.1, CMake 4.5.1, Ninja) :

| Plateforme | Paliers | Tests CPU | Tests Vulkan |
|---|---|---|---|
| Windows 10, chaîne du moteur | Debug, Development, Test, Shipping | 16/16 chacun | Development et Shipping : 4/4 sur NVIDIA RTX 3090 (CoopVec, plus le chemin commun forcé) et iGPU AMD (CoopMat), validation Khronos active |
| Windows, `CMAKE_UNITY_BUILD=ON` + `CYNFI_EMBED_SPIRV=OFF` | Development | 16/16 | 4/4 sur NVIDIA et AMD, validation active, SPIR-V chargé depuis les fichiers |
| Linux (WSL Ubuntu 24.04), chaîne du moteur | Debug, Development, Test, Shipping | 16/16 chacun | 4/4 chacun sur llvmpipe (chemin commun seulement) |

Lien Shipping sous Windows : avec ThinLTO et `/DEBUG` (ce qu'implique `/Zi` dans tous les
paliers), `lld-link` 23.1.7 n'a terminé le PDB d'aucun exécutable de CyNFI en 45 minutes, alors
que le même lien avec `/DEBUG:NONE` prend environ 2 secondes. D'autres projets construits avec la
même chaîne montrent le même comportement : c'est une question de chaîne d'outils, pas de CyNFI.
Les résultats Shipping ci-dessus viennent de liens en `/DEBUG:NONE` (objets inchangés). Les
bibliothèques ne sont pas concernées (pas d'étape de lien).
