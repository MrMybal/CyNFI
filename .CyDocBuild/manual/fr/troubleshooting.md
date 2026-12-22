---
id: troubleshooting
title: Dépannage
description: Résoudre les erreurs de configuration, backends indisponibles et artefacts.
section: Référence
order: 7
sourceRevision: 3
parent: overview
---

## La configuration échoue {#configure}

Si CMake indique que CyNNL manque ou est incompatible, pointez `CYNNL_DIR` vers des sources 0.4.x contenant `CMakeLists.txt`. Pour un paquet installé, activez `CYNFI_USE_INSTALLED_CYNNL=ON` et définissez `CMAKE_PREFIX_PATH`. Une configuration réussie expose `cynnl::core` et, pour le GPU, `cynnl::vk`.

Si slangc est introuvable, définissez `CYNNL_SLANGC_PATH` ou vérifiez la configuration Slang de CyNNL. Avec `CYNFI_EMBED_SPIRV=OFF`, une session dont la `shaderSource` n’a pas un programme requis échoue avec `Unsupported` ; chargez le dossier indiqué par `CYNFI_SPIRV_OUTPUT_DIR`. Utilisez le préréglage CPU pour travailler sans Vulkan. Ne transformez pas une récupération de dépendance échouée en compilation réussie par simple saut d’étape.

## Un appel renvoie InvalidArgument {#arguments}

Contrôlez dimensions, tailles des tableaux, fractions finies, plages de configuration et alignement GPU. Les entrées optionnelles doivent être vides ou complètes. `searchRadiusCoarse` ne peut pas dépasser 8. Lisez le message, corrigez l’argument et utilisez un nouveau tampon de commandes après une erreur d’enregistrement GPU.

## Un backend est indisponible {#backend}

Vérifiez que le backend appartient à la session CPU ou GPU, que le réseau correspondant est chargé et que le périphérique expose les fonctions Vulkan nécessaires. Essayez `Analytical` comme référence, puis un chemin neuronal pris en charge. Consultez le backend actif et les diagnostics : Auto ne sélectionne pas toujours la même implémentation.

## Images fantômes ou mouvement incorrect {#artifacts}

Contrôlez sens des vecteurs et unités en pixels, profondeur linéaire, dimensions concordantes et mode alpha de la surcouche. Consultez les diagnostics de changement de scène et de protection d’extrapolation. Comparez au backend analytique, inspectez les occlusions et évaluez sur du contenu réservé. L’extrapolation ne reconstitue pas chaque détail nouvellement visible ; augmenter le multiplicateur n’ajoute pas d’observations réelles.

## Mesurer une intégration lente {#performance}

Préparez le flot une fois par paire réelle, réutilisez-le pour toutes les fractions et évitez les lectures synchrones dans la boucle d’image. Des identifiants d’image stables réutilisent les pyramides de luminance, sur CPU et GPU. Sur GPU, mesurez séparément les quatre étapes. Comparez chemins analytique et neuronal avec les mêmes entrées et résolution.

## Signaler un problème {#report}

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNFI/issues). Joignez une reproduction minimale, versions CyNFI/CyNNL, compilateur, système, dimensions, backend, périphérique/pilote si pertinent et message d’erreur. Retirez données privées et chemins propres à votre machine des pièces jointes.
