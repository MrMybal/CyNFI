# CyNFI 0.2.0

Distribution des sources. Aucun statut Alpha, Beta ou Stable n’est établi, et aucun téléchargement d’application précompilée n’est fourni ici.

## Changements depuis la 0.2.0 (non publiés)

Rendu :

- Normalisation de l’exposition : les seuils de changement de scène, la mise en correspondance photométrique et les entrées du réseau ne dépendent plus de l’exposition ni de l’unité des couleurs. Les couleurs de sortie ne sont jamais remises à l’échelle. Voir [Exposition](Documentation/Documentation.html#/fr/pipeline#exposure).
- Entraînement multi-résolution : `NfiTrainConfig::resolutionScales`, `cynfi-train --scales 1,2,4`. Les envois au GPU restent courts pendant l’entraînement : les grandes images ne dépassent pas le délai GPU du système.
- `OpticalFlowConfig::refineEngineMotionVectors` (`true` par défaut, comportement inchangé) : `false` garde les vecteurs du moteur quand les deux sens sont fournis et évite la recherche photométrique.

Vitesse (RTX 3090, 1080p, `Balanced`, backend `Auto` : 7,0 ms par image générée avant, 2,1 ms maintenant) :

- Mélange CoopVec spécialisé par largeur cachée : compilation des pipelines plus courte et évaluation plus rapide.
- Résolution et collecte de la reprojection fusionnées en une passe, sans les tampons intermédiaires par pixel ; le mélange lit ses voisinages de visibilité et de profondeur dans les couleurs reprojetées.
- La recherche photométrique précharge sa fenêtre, sur CPU et GPU.
- Suite d’images Vulkan : `VkFrameInputs::frameId0` / `frameId1` (facultatifs, comme ceux de la session CPU) permettent à `recordPrepareFlow` de garder la pyramide de luminance de l’image précédente au lieu de la reconstruire (étape du flot en 1080p : 0,83 ms sans identifiants, 0,79 ms avec). `pyramidBuildCount()` donne le nombre de pyramides enregistrées.
- Mémoire d’une session Vulkan sans réseau : 106 octets par pixel au lieu de 130 (1080p : 220 Mo au lieu de 270 Mo). Le flot brut et les clés de reprojection utilisent la mémoire des couleurs reprojetées. Mêmes résultats, même vitesse.

Corrections :

- Un panoramique rapide en extrapolation ne laisse plus de bande noire au bord de l’écran. Quand aucune des deux images ne couvre un pixel et que rien de valide ne se trouve à moins de 32 pixels, la sortie prolonge le bord de l’image le long du mouvement.
- Une petite source très lumineuse en HDR linéaire (soleil, éclair de tir) ne déclenche plus de fausse coupe. Les statistiques de changement de scène font la moyenne de la luminance au 1/16 limitée à 2 unités normalisées en exposition (`kSceneCutMaxLuma`, cinq fois le niveau de référence). Les seuils gardent leur valeur et leur sens.
- Un seul vecteur de mouvement corrompu ne coupe plus l’extrapolation de toute l’image. Le garde-fou exige maintenant plus de 1 % des pixels au-dessus de sa limite, et la limite suit la largeur de l’image.
- `VkNfiSession` ne refuse plus un GPU sans arithmétique de sous-groupe, sauf si l’entraînement est activé : les programmes de génération d’images ne l’utilisent plus.
- `saveCynfiFile` et `writePpm` écrivent un fichier temporaire, le vérifient puis le renomment à la place de la cible. Un disque plein ou un plantage ne détruit plus l’ancien modèle, et un fichier tronqué n’est plus annoncé comme un succès.
- `recordTrainStepFromWarp` et `recordDownloadNetwork` renvoient `InvalidArgument` pour un réseau préparé (`prepareNetwork`) mais jamais envoyé, au lieu d’utiliser des poids indéfinis.

À vérifier lors d’une mise à jour :

- Dans un trou (aucune des deux images ne couvre le pixel), `lastWarp0Buffer()` / `lastWarp1Buffer()` contiennent cette couleur de dernier recours au lieu du noir ; le trou reste marqué par -1 dans le quatrième canal de `lastWarp1Buffer()`. Les autres pixels sont inchangés.
- Les champs de luminance de `SceneCutStats` / `CynfiSceneCutGpuResult` sont des moyennes de cette luminance limitée. Une paire dont la luminance au 1/16 reste sous la limite donne les mêmes valeurs qu’avant.
- La mémoire de `lastWarp0Buffer()` / `lastWarp1Buffer()` contient des données intermédiaires pendant les `recordPrepareFlow` / `recordSynthesizeFrame` suivants : lisez ces tampons (ou entraînez à partir d’eux) après un `recordSynthesizeFrame` et avant l’appel `record*` suivant.
- `WarpConfig::extrapMaxSafeFlowPx` (140, inchangé, mêmes fichiers `.cynfi`) s’exprime maintenant en pixels d’une image de 1920 pixels de large : 93 px en 1280, 187 px en 2560, 280 px en 3840. Multipliez par 1920 / largeur une valeur réglée pour une autre largeur. `extrapSafeFlowPx()` et `extrapMaxUnsafePixels()` donnent les limites d’une image, `SceneCutStats::unsafeFlowPixels` le nombre de pixels au-dessus. `maxFlowMagPx` n’est plus qu’informatif. Sur GPU, les pixels sont comptés par `recordPrepareFlow`, avec la configuration en place à ce moment.
- `VkNfiSession::kSceneCutStatsBytes` vaut 40 (au lieu de 32) et `CynfiSceneCutGpuResult` se termine par `exposureScale` et `unsafeFlowPixels`. Les constantes poussées de `flow_fb_err` et des programmes `blend_*` ont changé : livrez le SPIR-V de la même version que la bibliothèque.
- Le quatrième canal de `lastWarp0Buffer()` / `lastWarp1Buffer()` n’est plus un alpha : visibilité analytique, et profondeur visible (-1 pour un trou).
- 20 programmes SPIR-V : `warp_resolve_win` n’existe plus. Un hôte qui distribue le SPIR-V doit tout recompiler.
- Un fichier `.cynfi` enregistré avec `refineEngineMotionVectors = false` est refusé par les versions précédentes ; tous les autres fichiers sont inchangés. Les modèles existants se chargent et fonctionnent sans réentraînement.

## Changements de la 0.2.0

- Nécessite CyNNL **0.4.x** (`4b3812b`) ; CyNNL 0.3 n’est plus accepté.
- `cynfi::vk` ne fait qu’enregistrer : il ne soumet, n’attend ni ne mappe jamais la mémoire. Les transferts passent par `prepareNetwork`, `recordUploadNetwork`, `recordDownloadNetwork`/`applyDownloadNetwork`, `recordReinitializeNetwork`, `prepareModelPackage`/`recordUploadModelPackage` et `recordSceneCutStatsReadback`/`decodeSceneCutStats`.
- Les aides synchrones (`uploadNetworkSync`, `downloadNetworkSync`, `readSceneCutStatsSync`, `readTrainLossSync`…) et `StandaloneVkDevice` passent dans la nouvelle cible `cynfi::vk_tools` ; `trainNfiModelGpu` passe dans `cynfi/train/trainer_gpu.hpp`.
- Le SPIR-V peut venir de l’hôte : `VkNfiSessionCreateInfo::shaderSource`, `NfiSpirvLibrary`, `nfiSpirvPrograms()` ; `-DCYNFI_EMBED_SPIRV=OFF` compile la bibliothèque sans SPIR-V intégré. Les 21 programmes sont listés dans `src/vk/programs.inc`.
- `setWeightsFrozen`, `deterministicTraining` et les options hôte de CyNNL 0.4 (`disableCooperativeVector`/`Matrix`, callbacks d’allocation, cache de pipelines) sont respectés.
- Compilation moteur : `CYNFI_CYNGINE_TIER` (Debug/Development/Test/Shipping) et `CYNFI_CYNGINE_STRICT` (`/W4 /WX`) ; aucun téléchargement à la configuration (doctest est dans `third_party/`). Voir [docs/BuildManifest.fr.md](docs/BuildManifest.fr.md).
- Résultats numériques inchangés sur le chemin du périphérique ; le chemin commun forcé (FP16) reste à moins de 1e-3 d’écart moyen des chemins coopératifs.

## Fonctions incluses

- Interpolation/extrapolation CPU et Vulkan, avec ×2/×3/×4 et fractions continues.
- Intégration de CyNNL 0.4.x, repli analytique et préréglages neuronaux Tiny/Balanced/Ultra.
- Gestion des changements de scène, flot optique hybride, reprojection déterministe guidée par la profondeur et composition séparée du HUD.
- Entraînement CPU/GPU, validation sur des séquences synthétiques réservées et modèles `.cynfi` v2 avec lecture du format v1.
- Documentation anglaise et française générée avec CyDoc 0.2.0.

## Limites connues

- Il s’agit d’une bibliothèque et d’outils en ligne de commande, sans application graphique de bureau ni modèle préentraîné fourni.
- L’entraînement et la validation utilisent des séquences synthétiques ; la qualité sur le contenu d’un moteur doit être évaluée séparément. L’extrapolation peut perdre des détails dans les régions nouvellement visibles.
- Les backends GPU nécessitent les fonctions Vulkan correspondantes. Un périphérique Vulkan 1.3 ne prend pas nécessairement en charge tous les backends neuronaux.
- La CI GitHub compile le code GPU mais n’exécute pas les tests GPU sur les agents hébergés. Les cibles CI Windows/Linux ne démontrent pas la compatibilité avec tous les matériels et plateformes.
- L’interpolation attend l’image réelle suivante ; l’extrapolation évite cette attente mais conserve un coût de calcul.
- Aucune liste distincte de bugs confirmés n’est maintenue ici. Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNFI/issues).

Consultez le [manuel](Documentation/Documentation.html#/fr/overview) pour les contrats d’entrée, l’intégration et l’entraînement.
