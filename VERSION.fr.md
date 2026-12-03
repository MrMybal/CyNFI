# CyNFI 0.1.0

Distribution des sources. Aucun statut Alpha, Beta ou Stable n’est établi, et aucun téléchargement d’application précompilée n’est fourni ici.

## Fonctions incluses

- Interpolation/extrapolation CPU et Vulkan, avec ×2/×3/×4 et fractions continues.
- Intégration de CyNNL 0.3.x, repli analytique et préréglages neuronaux Tiny/Balanced/Ultra.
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
