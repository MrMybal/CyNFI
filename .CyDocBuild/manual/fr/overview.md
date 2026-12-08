---
id: overview
title: CyNFI
description: Choisir l’interpolation, l’extrapolation et son parcours d’intégration.
section: Guides
order: 0
sourceRevision: 2
---

## Commencer {#start}

CyNFI 0.2.0 est une bibliothèque C++20 de génération d’images fondée sur CyNNL 0.4.x. Elle propose un chemin CPU et un chemin Vulkan 1.3/Slang optionnel. Les sources comprennent une scène synthétique, un entraîneur et un outil de mesure. Aucun modèle préentraîné ni application graphique n’est fourni.

1. [Compiler la bibliothèque](doc:build#cpu-build).
2. [Générer une première image CPU](doc:cpu#example) avec le backend analytique.
3. [Préparer les entrées du moteur](doc:pipeline#inputs) et intégrer l’[enregistrement Vulkan](doc:vulkan#recording) selon les besoins.
4. [Entraîner un modèle](doc:training#train), puis [l’enregistrer ou le charger](doc:models#loading).

## Choisir un mode {#modes}

| Mode | Images nécessaires | Sens de la fraction |
| --- | --- | --- |
| Interpolation | I0 antérieure et I1 postérieure | `t` entre 0 et 1 |
| Extrapolation | Deux dernières images I0 et I1 | `dt` après I1, borné de 0 à 1,5 |

×2 produit une image générée, ×3 deux et ×4 trois. `multiplierFractions()` renvoie 0,5 ; 1/3 et 2/3 ; ou 0,25, 0,5 et 0,75. Les API multi-images réutilisent la préparation du flot pour une même paire.

L’interpolation nécessite l’image postérieure. L’extrapolation évite de l’attendre, mais conserve un coût de calcul et des artefacts de prédiction. Évaluez qualité et latence sur votre contenu réel.

## Lire le manuel {#reading}

Parcourez l’arbre, recherchez une fonction et changez de langue entre les éditions anglaise et française complètes. Les identifiants de pages et ancres de sections sont communs aux deux langues. Le lecteur HTML fonctionne localement avec son dossier `DocData/` complet, sans serveur web. La bibliothèque est sous licence MIT ; les notices des dépendances accompagnent l’export.
