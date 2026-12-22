---
id: training
title: Entraîner et évaluer
description: Entraîner un modèle avec des séquences réservées et interpréter les résultats.
section: Parcours
order: 5
sourceRevision: 3
parent: overview
---

## Entraîner un modèle {#train}

Compilez la CLI, puis lancez ce petit essai CPU depuis la racine du dépôt :

```sh
./build/cpu-release/cynfi-train --backend cpu --mode both --preset tiny --epochs 2 --seqs 2 --val-seqs 1 --width 64 --height 36 --out build/tiny.cynfi
```

Pour l’entraînement Vulkan, utilisez l’exécutable `vk-release` et `--backend gpu` ; `--device` choisit un indice de périphérique. Sous Windows, ajoutez `.exe`. Le paquet de sortie contient les réseaux d’interpolation et/ou d’extrapolation demandés. L’entraîneur génère ses séquences 3D synthétiques ; ce n’est pas un importeur de jeux de vidéos.

## Options {#options}

| Option | Défaut | Signification |
| --- | --- | --- |
| `--backend auto\|gpu\|cpu` | `auto` | Implémentation de l’entraînement |
| `--mode interp\|extrap\|both` | `both` | Réseaux à entraîner |
| `--preset tiny\|balanced\|ultra` | `balanced` | Couches cachées 2×16, 2×32 ou 3×64 |
| `--epochs` | `20` | Nombre d’époques |
| `--seqs` | `6` | Séquences d’entraînement |
| `--val-seqs` | `2` | Séquences réservées ; zéro désactive cette évaluation |
| `--width`, `--height` | `256`, `144` | Dimensions des images synthétiques |
| `--scales` | `1` | Multiples de résolution, p. ex. `1,2,4` : la séquence *s* utilise l’échelle *s* modulo leur nombre |
| `--lr` | `0.004` | Taux d’apprentissage Adam fini et positif |
| `--device` | `-1` | Sélection GPU automatique ou indice positif ou nul |
| `--out` | `cynfi_model.cynfi` | Fichier de modèle de sortie |

## Couvrir les résolutions visées {#resolutions}

Le réseau ne voit que quelques pixels autour du pixel de sortie. Un modèle entraîné seulement en 256×144 perd en qualité en 1080p. Mélangez les résolutions avec `--scales`, avec assez de séquences pour chacune et assez d’époques :

```sh
./build/vk-release/cynfi-train --backend gpu --mode both --preset balanced --width 256 --height 144 --scales 1,2,4 --seqs 12 --val-seqs 1 --epochs 180 --lr 0.002 --out build/model.cynfi
```

Comptez plusieurs minutes sur un GPU de bureau ; les échantillons restent en mémoire vive (environ 3 Go ici, bien plus avec une échelle 1080p). Chaque fenêtre réservée est évaluée à toutes les échelles. L’exposition ne demande pas ce mélange : les entrées du réseau sont déjà [normalisées en exposition](doc:pipeline#exposure).

## Comprendre le résultat {#evaluation}

L’entraînement indique perte, durée, backend et qualité analytique/neuronale. Distinguez les résultats d’entraînement de ceux sur séquences réservées. Les fenêtres réservées ne participent jamais aux mises à jour des poids ; elles restent synthétiques et ne démontrent pas la généralisation aux jeux réels. Comparez interpolation et extrapolation séparément, notamment zones découvertes, changements d’éclairage et UI.

La perte personnalisée différencie la sigmoïde de visibilité et le softmax du noyau à travers reconstruction, erreur de couleur Charbonnier et gradient spatial à quatre voisins. CyNNL 0.4 reçoit ce gradient de sortie par son API de perte externe. Les préréglages utilisent 32 caractéristiques d’entrée, 10 logits de sortie, Adam et des poids EMA.

## Mesurer les étapes GPU {#benchmark}

```sh
./build/vk-release/bench/cynfi-bench --device 0 --iters 15 --model build/model.cynfi --dump-images build/ppm_dumps
```

L’outil utilise des horodatages GPU et peut exporter des comparaisons PPM. Associez périphérique, résolution, préréglage, backend et multiplicateur aux résultats. La préparation du flot peut être partagée entre les images générées ; le temps par image varie donc entre ×2/×3/×4. Le backend analytique retire l’évaluation neuronale, mais conserve les coûts de flot, reprojection et composition.
