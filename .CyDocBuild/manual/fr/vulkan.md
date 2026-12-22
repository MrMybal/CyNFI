---
id: vulkan
title: Intégration Vulkan
description: Enregistrer la synthèse dans les tampons de commandes de l’hôte.
section: Intégration
order: 4
sourceRevision: 3
parent: pipeline
---

## Propriété et tampons {#ownership}

Incluez `<cynfi/vk/session.hpp>` et liez `cynfi::vk`. Créez une `cynfi::vk::VkNfiSession` avec `create(ctx, info)`. La session conserve un `VkContext` CyNNL partagé mais ne possède ni le périphérique ni la file de l’hôte. Gardez ces objets valides jusqu’à la fin du travail GPU et la destruction de la session.

`VkFrameInputs` utilise des vues sans propriété sur des tampons de stockage, avec les [mêmes formats que le CPU](doc:pipeline#inputs). Prévoyez `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`, une taille suffisante et des décalages alignés sur `minStorageBufferOffsetAlignment`. L’hôte gère allocations, durée de vie, soumission des commandes et synchronisation externe. Les lectures d’horodatage et transferts de modèles peuvent nécessiter des usages de transfert supplémentaires.

## Enregistrement {#recording}

1. Créez une session avec dimensions, configuration du pipeline et backend souhaité.
2. Pour la reconstruction neuronale, obtenez la taille de transfert avec `prepareModelPackage(pkg)`, écrivez-la dans une mémoire visible par l’hôte qui vous appartient et enregistrez `recordUploadModelPackage(cmd, pkg, staging)`. La session ne soumet, n’attend ni ne mappe jamais la mémoire ; `cynfi::vk_tools` propose des aides synchrones `*Sync` pour les outils et les tests.
3. Enregistrez `recordPrepareFlow(cmd, inputs)` une fois par paire.
4. Enregistrez `recordSynthesizeFrame(cmd, inputs, request, outColor)` pour chaque fraction et contrôlez chaque statut.
5. Soumettez et attendez avec la synchronisation habituelle de l’hôte avant de réutiliser ou libérer les ressources.

`recordGenerateFrame()` regroupe préparation et synthèse pour une sortie. `recordGenerateMultiFrame()` fait de même pour ×2/×3/×4, avec une vue de sortie par image générée. Après une erreur, le tampon peut déjà contenir des passes : abandonnez-le au lieu de soumettre un travail partiel.

Quand `maxFramesInFlight > 0`, appelez `beginFrame(slot)` seulement après la fin du travail GPU précédent utilisant ce créneau. Cela recycle les pools de descripteurs sans push descriptors. Une valeur nulle conserve le recyclage implicite et convient uniquement à peu d’images simultanées.

## Backends et mesures {#backends}

La session GPU accepte `Auto`, `Analytical`, `GpuFp16`, `GpuDp4a`, `GpuCoopMat` et `GpuCoopVec`. Leur prise en charge dépend du périphérique. FP16/DP4a/CoopVec utilisent l’inférence intégrée CyNNL ; CoopMat utilise un noyau CyNFI à matrices coopératives. Contrôlez le statut de création/setBackend et `activeBackend()` pour connaître le chemin sélectionné. CoopVec demande un réseau à encodage identité, ce qui est le cas de tous les préréglages ; le pilote met quelques secondes à le compiler la première fois : conservez un cache de pipelines d’une exécution à l’autre.

`VkStageTimestampSlots` réserve huit horodatages : flot, reprojection, mélange et UI utilisent chacun deux créneaux. Lisez les résultats après la fin du travail. Les statistiques de changement de scène se lisent avec `recordSceneCutStatsReadback(cmd, dst)` puis `decodeSceneCutStats()` une fois le travail terminé. `lastWarp0Buffer()` et `lastWarp1Buffer()` sont des diagnostics dont le quatrième canal n’est pas un alpha : il contient la visibilité analytique et la profondeur visible (-1 pour un trou).

Lancez les tests Vulkan avec `--validation` sur votre GPU cible. La compilation des shaders ne vérifie ni le comportement du pilote ni la synchronisation de l’application.
