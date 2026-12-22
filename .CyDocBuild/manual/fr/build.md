---
id: build
title: Compiler et intégrer
description: Configurer CPU ou Vulkan et choisir les cibles CMake.
section: Premiers pas
order: 1
sourceRevision: 3
parent: overview
---

## Prérequis {#requirements}

Utilisez CMake 3.24+, Ninja, un compilateur C++20 et CyNNL 0.4.x. Sous Windows, MSVC nécessite un terminal développeur Visual Studio x64. Sous Linux, utilisez une chaîne C++20. La configuration ne télécharge rien : doctest est dans `third_party/`, et CyNNL fournit les en-têtes Vulkan et volk et résout le slangc épinglé. Pour une compilation moteur, ajoutez `-DCYNFI_CYNGINE_TIER=<Debug|Development|Test|Shipping>` avec le fichier de chaîne d’outils du moteur (voir `docs/BuildManifest.fr.md`). Windows et Linux sont des cibles CI ; les autres plateformes nécessitent une validation distincte.

## Compilation CPU {#cpu-build}

Le dépôt CyNNL est actuellement privé. Obtenez l’accès aux sources ou utilisez un paquet CyNNL 0.4 installé comme indiqué plus bas. GitHub Actions utilise le secret de dépôt `CYNNL_TOKEN` pour accéder à cette dépendance.

CyNNL 0.3 et les versions antérieures sont incompatibles. Ces commandes nécessitent que le commit 0.4 épinglé soit accessible à distance. En attendant sa publication, utilisez un checkout local CyNNL 0.4 via `CYNNL_DIR` ou un paquet 0.4 installé. La CI distante dépend de cette publication.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 4b3812b8ad0faa3276dbea9f70422735d066866f
git clone https://github.com/MrMybal/CyNFI.git
cd CyNFI
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

`cpu-debug` sélectionne une configuration de débogage. La compilation CPU ne nécessite ni SDK Vulkan ni GPU. Sous Windows, ajoutez `.exe` aux chemins des exécutables.

## Compilation Vulkan {#gpu-build}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
./build/vk-release/tests/vulkan/cynfi-tests-vulkan --validation
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

L’exécution nécessite Vulkan 1.3 et les fonctions utilisées par le backend choisi. CyNNL résout les dépendances Slang et Vulkan. `--validation` nécessite également la couche de validation Khronos. La compilation CI sans GPU ne démontre pas la compatibilité matérielle à l’exécution.

## Intégration CMake {#targets}

```cmake
set(CYNFI_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNFI)
add_executable(my-app main.cpp)
target_link_libraries(my-app PRIVATE cynfi::core)
```

Définissez `CYNNL_DIR` vers les sources CyNNL 0.4, ou choisissez `CYNFI_USE_INSTALLED_CYNNL=ON` avec `CMAKE_PREFIX_PATH` pour un paquet installé. Si le parent définit déjà `cynnl::core`, CyNFI le réutilise.

| Cible | Rôle |
| --- | --- |
| `cynfi::core` | Sessions CPU, flot, reprojection et sérialisation des modèles |
| `cynfi::train` | Entraînement ; lie le cœur et l’implémentation GPU optionnelle |
| `cynfi::vk` | Session Vulkan optionnelle ; nécessite aussi `cynnl::vk` |
| `cynfi-train` | Entraîneur en ligne de commande |
| `cynfi-tests-cpu`, `cynfi-tests-vulkan` | Tests CPU et tests de parité GPU optionnels |
| `cynfi-bench` | Outil de mesure Vulkan optionnel |

La compilation à la racine active les tests, la CLI et les mesures par défaut ; comme sous-répertoire, ces options sont désactivées par défaut. `CYNFI_ENABLE_VULKAN` est activé dans les deux cas. Adaptez `CYNFI_BUILD_TESTS`, `CYNFI_BUILD_CLI` et `CYNFI_BUILD_BENCHMARKS` selon les besoins.
