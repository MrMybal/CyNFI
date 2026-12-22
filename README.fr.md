<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (ouvrir le HTML téléchargé)</a><br>
      <a href="https://github.com/MrMybal/CyNFI">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNFI</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.2.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><sub>C++20 · CPU / Vulkan 1.3 optionnel</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNFI — Cy Neural Frame Interpolation</h1>

CyNFI est une bibliothèque C++20 indépendante du moteur, destinée aux développeurs qui intègrent l’interpolation et l’extrapolation d’images dans un rendu. Elle associe vecteurs de mouvement du moteur, flot optique photométrique, reprojection guidée par la profondeur et petit réseau neuronal fondé sur [CyNNL 0.4](https://github.com/MrMybal/CyNNL).

> **0.2.0 · Distribution des sources**
>
> Compilez la bibliothèque et les outils d’entraînement depuis les sources. Aucun statut Alpha, Beta ou Stable n’a été établi. Consultez les [notes de version et limites](VERSION.fr.md).

[![Scène synthétique reconstruite par CyNFI à la fraction d’interpolation 0,5](assets/screenshots/interpolation.png)](assets/screenshots/interpolation.png)

## À propos de CyNFI

Fournissez à CyNFI deux images rendues et, facultativement, leurs profondeurs, vecteurs de mouvement et une surcouche HUD séparée. Générez une image à une fraction prise en charge, ou les images intermédiaires pour une sortie ×2, ×3 et ×4. L’interpolation utilise les deux images de référence ; l’extrapolation prédit après la plus récente sans attendre le rendu suivant. « Sans latence » désigne cette organisation : le calcul prend toujours du temps.

Commencez avec le backend CPU analytique, puis chargez des modèles `.cynfi` entraînés ou intégrez la session Vulkan à vos tampons de commandes. La scène synthétique et l’entraîneur fournis permettent des expérimentations locales sans Python, PyTorch ni CUDA.

## Fonctionnalités

- Détection des changements de scène, flot hybride géométrique/photométrique et contrôles de cohérence bidirectionnelle.
- Résultat indépendant de l’exposition et de l’unité des couleurs d’entrée.
- Projection déterministe privilégiant la profondeur la plus proche, collecte bilinéaire et correction des trous guidée par la profondeur.
- Visibilité neuronale et noyaux 3×3 normalisés, avec repli analytique.
- Préréglages `Tiny` (2×16), `Balanced` (2×32) et `Ultra` (3×64) ; 32 entrées et 10 sorties.
- Calcul CPU FP32, FP16 et DP4a ; calcul Vulkan optionnel FP16, DP4a, matrices coopératives et vecteurs coopératifs selon le matériel.
- Composition séparée du HUD à alpha droit ou prémultiplié, entraînement CPU/GPU multi-résolution et modèles versionnés.
- Manuel HTML anglais/français avec recherche, lisible depuis les fichiers locaux, généré avec **CyDoc 0.2.0**.

---

## Installation

Ce dépôt distribue les sources. Utilisez un compilateur C++20, CMake 3.24+, Ninja et CyNNL **0.4.x**. La compilation CPU ne nécessite ni SDK Vulkan ni GPU. Windows et Linux sont les cibles configurées pour la CI ; les autres plateformes demandent leur propre validation.

Le dépôt CyNNL est actuellement privé ; la compilation nécessite son accès ou un paquet CyNNL 0.4 installé. GitHub Actions nécessite un secret de dépôt `CYNNL_TOKEN` disposant d’un accès en lecture à cette dépendance.

CyNNL 0.3 et les versions antérieures sont incompatibles. Les commandes de récupération ci-dessous nécessitent que le commit 0.4 épinglé soit accessible à distance. En attendant sa publication, pointez `CYNNL_DIR` vers un checkout local CyNNL 0.4 ou utilisez un paquet 0.4 installé ; la CI distante reste dépendante de cette publication.

L’exécution GPU nécessite un périphérique Vulkan 1.3 et un pilote compatible. CyNNL fournit le compilateur Slang, les en-têtes Vulkan et volk lors de la configuration ; rien d’autre n’est téléchargé (doctest est dans `third_party/`). Les backends accélérés optionnels nécessitent les fonctions matérielles correspondantes.

Téléchargez ou clonez le dépôt complet pour lire le manuel : ouvrez `Documentation/Documentation.html` avec son dossier `DocData/` adjacent. Le lecteur de fichiers de GitHub affiche le code HTML au lieu d’exécuter ce manuel.

## Sources, compilation et bibliothèques nécessaires

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 4b3812b8ad0faa3276dbea9f70422735d066866f
git clone https://github.com/MrMybal/CyNFI.git
cd CyNFI
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Sous Windows, lancez ces commandes dans un terminal développeur Visual Studio x64. Pour reproduire une compilation du moteur (Clang 23.1.7, `/W4 /WX`, un des quatre paliers), ajoutez `-DCYNFI_CYNGINE_TIER=Development` avec le fichier de chaîne d’outils du moteur ; voir le [manifeste de compilation](docs/BuildManifest.fr.md).

<details>
<summary>Compilation Vulkan, entraînement et intégration</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
./build/vk-release/tests/vulkan/cynfi-tests-vulkan --validation
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

Sous Windows, les exécutables portent le suffixe `.exe`. La commande de validation nécessite la couche Khronos. Pour l’entraînement CPU, utilisez `./build/cpu-release/cynfi-train --backend cpu` avec les mêmes options de modèle.

Les projets consommateurs utilisent `add_subdirectory()` et lient `cynfi::core` ou `cynfi::vk` (exécution : enregistre dans vos listes de commandes, ne soumet ni n’attend jamais). `cynfi::vk_tools` (périphérique autonome, aides synchrones) et `cynfi::train` (entraînement hors ligne) sont réservés aux outils et aux tests. `-DCYNFI_EMBED_SPIRV=OFF` laisse le SPIR-V hors de la bibliothèque : fournissez-le par `VkNfiSessionCreateInfo::shaderSource` (`NfiSpirvLibrary::loadDirectory`). Un paquet CyNNL 0.4 installé peut être sélectionné avec `-DCYNFI_USE_INSTALLED_CYNNL=ON` et `CMAKE_PREFIX_PATH`. Consultez le [guide de compilation](Documentation/Documentation.html#/fr/build), l’[intégration CPU](Documentation/Documentation.html#/fr/cpu) et l’[intégration Vulkan](Documentation/Documentation.html#/fr/vulkan).

</details>

---

## Licence

CyNFI utilise la [licence MIT](LICENSE). Conservez les notices applicables lors de la distribution des dépendances ou du manuel généré.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4](https://github.com/MrMybal/CyNNL) | [MIT](.CyDocBuild/assets/licenses/CyNNL.txt) | Inférence et entraînement ; dépendance C++ obligatoire |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](.CyDocBuild/assets/licenses/doctest.txt) | Tests uniquement |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.350) | [MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.350/LICENSES) | En-têtes de compilation Vulkan optionnels |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](.CyDocBuild/assets/licenses/volk.txt) | Chargeur Vulkan optionnel à l’exécution |
| [Slang](https://github.com/shader-slang/slang) | [MIT / notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders fourni par CyNNL |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération de documentation et lecteur distribué |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation, coloration et regroupement du manuel ; aucune dépendance C++ à l’exécution |

Ce tableau indexe les principaux composants et ne remplace pas leurs notices de licence complètes.

## Références

- [Manuel français — ouvrir le HTML téléchargé](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNFI)
- [Suivi des problèmes](https://github.com/MrMybal/CyNFI/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL)
