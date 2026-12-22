---
id: models
title: Paquets de modèles
description: Charger, enregistrer et valider le format .cynfi versionné.
section: Référence
order: 6
sourceRevision: 3
parent: overview
---

## Charger et enregistrer {#loading}

Incluez `<cynfi/core/format.hpp>`. `loadCynfiFile(path)` renvoie `Result<NfiModelPackage>` ; contrôlez-le avant de déplacer le paquet vers `CpuNfiSession::createFromModel()`. `saveCynfiFile(pkg, path)` renvoie `Status` et remplace le fichier d’un seul coup : en cas d’échec, l’ancien fichier reste intact. Les équivalents en mémoire sont `deserializeCynfiModel(bytes)` et `serializeCynfiModel(pkg)`.

`NfiModelPackage` contient `config` et des instances `cynnl::CpuNetwork` d’interpolation/extrapolation optionnelles. Le contrat impose 32 entrées, 10 sorties, un encodage identité et un seul réseau ; la validation contrôle aussi la compatibilité de topologie. Utilisez `makeNfiNetworkConfig(preset)` plutôt qu’un réseau sans rapport. Choisir un backend neuronal ne fournit pas de poids entraînés.

Pour Vulkan, créez la session avec la configuration voulue et dimensionnez une zone de transfert avec `prepareModelPackage()` puis enregistrez le transfert avec `recordUploadModelPackage()` (les outils peuvent utiliser `uploadModelPackageSync()` de `cynfi::vk_tools`). Gardez cohérentes les configurations du modèle et de la session.

## Organisation binaire {#format}

L’écriture produit le format v2 ; la lecture accepte aussi v1. Les champs sont petit-boutistes. L’en-tête de 64 octets décrit version, indicateurs, préréglage, dimensions, nombre de sections, taille totale et CRC32 de l’en-tête et du contenu. Les entrées de table occupent 32 octets ; les données des sections sont alignées sur 64 octets.

| Section | Contenu |
| --- | --- |
| `CONF` | Configuration du pipeline, 60 octets écrits champ par champ ; booléens en u32 0/1 |
| `NINT` | Réseau CyNNL d’interpolation sérialisé optionnel |
| `NEXT` | Réseau CyNNL d’extrapolation sérialisé optionnel |

V1 stocke la configuration comme structure brute ; le lecteur de compatibilité utilise l’octet bas de chaque booléen. N’écrivez pas directement les structures de l’hôte pour produire des fichiers v2.

## Validation et erreurs {#validation}

Le chargeur contrôle bornes des sections, CRC32, étiquettes dupliquées/inconnues, cohérence des indicateurs/préréglages, plages de configuration et compatibilité des réseaux. Il accepte une à trois sections ; une configuration valide est requise même pour un paquet uniquement analytique. L’écriture applique les mêmes contraintes de configuration et de réseau.

Traitez les résultats en échec comme des erreurs ; ne poursuivez pas avec un paquet partiellement lu. Le CRC32 détecte la corruption mais n’est pas une signature d’authenticité. Échangez les modèles par des canaux de confiance et conservez l’original pendant le diagnostic.
