---
id: pipeline
title: Entrées et pipeline
description: Fournir des couleurs, profondeurs, mouvements et HUD cohérents.
section: Intégration
order: 2
sourceRevision: 3
parent: overview
---

## Contrat d’entrée {#inputs}

`CpuFrameInputs` contient `width`, `height`, les champs obligatoires `color0` et `color1`, et les champs optionnels `depth0`, `depth1`, `mv0To1`, `mv1To0`, `mvPrev1To0` et `uiOverlay`. Les tableaux obligatoires et la sortie contiennent `width × height` pixels. Chaque tableau optionnel est vide ou possède exactement cette taille. Vulkan utilise des vues `BufferSlice` équivalentes.

| Donnée | Organisation et convention |
| --- | --- |
| Couleurs / sortie / UI | `Float4`, RGBA32F, 16 octets par pixel |
| Profondeur | `float`, linéaire de 0 proche à 1 lointain |
| Vecteurs de mouvement | `Float2`, déplacement en pixels, 8 octets par pixel ; sens indiqué par le nom du champ |
| `uiPremultiplied` | Indique si les couleurs de la surcouche ont un alpha prémultiplié |

Utilisez les mêmes coordonnées et dimensions pour les deux images et les entrées optionnelles. Retirez le HUD des couleurs de scène si vous le composez séparément. Convertissez une profondeur inversée ou non linéaire vers la représentation linéaire attendue.

Les vecteurs NaN/Inf deviennent nuls ; les vecteurs finis sont bornés à ±8192 pixels. Les couleurs des caractéristiques sont limitées à ±65000 pour protéger le calcul FP16. Une sortie neuronale non finie déclenche le mélange analytique pour ce pixel. Les fractions doivent être finies et sont bornées à [0,1] en interpolation ou [0,1.5] en extrapolation. Ces protections ne corrigent pas des conventions d’entrée incohérentes.

## Exposition {#exposure}

Les couleurs sont linéaires, dans n’importe quelle exposition ou unité. Chaque paire d’images reçoit une échelle, calculée sur la luminance au 1/16 des deux images (`SceneCutStats::exposureScale`), qui la ramène à un niveau de référence. Les seuils de changement de scène, les coûts de mise en correspondance photométrique et les couleurs lues par le réseau utilisent cette échelle. Les couleurs de sortie ne sont jamais remises à l’échelle : multiplier les deux entrées par un facteur multiplie la sortie par ce même facteur. Les deux images d’une paire doivent avoir la même exposition.

Les statistiques de changement de scène limitent la luminance de chaque cellule au 1/16 à 2 unités normalisées en exposition (`kSceneCutMaxLuma`) : un soleil ou un éclair de tir qui traverse l’écran n’est pas pris pour un changement de scène.

## Étapes de traitement {#stages}

1. Construire une pyramide de luminance et détecter les changements de scène. Le repli sélectionne une image de référence au lieu de mélanger des scènes sans rapport.
2. Associer mouvement du moteur et correction photométrique de 1/16 à 1/8, 1/4 puis pleine résolution, puis contrôler la cohérence bidirectionnelle. Quand le moteur fournit les vecteurs de mouvement dans les deux sens, `OpticalFlowConfig::refineEngineMotionVectors = false` évite la recherche photométrique : c’est beaucoup moins coûteux, mais les ombres et reflets mobiles suivent alors la géométrie.
3. Reprojeter en privilégiant la profondeur la plus proche. La clé profondeur/erreur gagne d’abord, puis le plus petit indice source départage les égalités, ce qui rend le résultat déterministe. Collecter les échantillons par interpolation bilinéaire.
4. Estimer la visibilité et un noyau de correction 3×3 normalisé guidé par la profondeur, avec un réseau entraîné ou des poids analytiques.
5. Composer la surcouche UI séparée.

En extrapolation, une image qui bouge trop vite est remplacée par I1 : le garde-fou se déclenche quand plus de 1 % des pixels se déplacent de plus de `WarpConfig::extrapMaxSafeFlowPx`. Cette valeur s’exprime en pixels d’une image de 1920 pixels de large : 140, la valeur par défaut, représente 93 px en 1280 et 280 px en 3840. Quelques vecteurs corrompus ne le déclenchent pas. Là où aucune des deux images ne couvre un pixel, la sortie prolonge le bord de l’image le long du mouvement.

Les caractéristiques neuronales ont 32 composantes. Dix logits donnent une visibilité après sigmoïde et neuf poids de noyau après softmax. La couleur reconstruite est une combinaison convexe des échantillons reprojetés ; elle ne peut pas inventer les détails absents.

## Comparer les sorties {#comparison}

Ces images sont de véritables exports de la scène synthétique produits par l’outil de mesure, convertis sans perte de PPM en PNG. Elles illustrent une scène, sans garantir une qualité générale.

```image
{"id":"interpolation","src":"assets/interpolation.png","compare":"assets/linear-blend.png","labels":["Interpolation CyNFI","Mélange linéaire"],"alt":"Objets mobiles, sol, ombre et HUD dans une scène synthétique","controls":"minimal"}
```

Déplacez la poignée pour comparer l’image générée à un simple mélange linéaire. Évaluez séparément régions nouvellement visibles, ombres mobiles, reflets et HUD sur votre moteur.
