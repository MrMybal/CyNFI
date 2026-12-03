---
id: cpu
title: Intégration CPU
description: Créer une session, générer des images et réutiliser les données en continu.
section: Intégration
order: 3
sourceRevision: 1
parent: pipeline
---

## Première image analytique {#example}

Incluez `<cynfi/core/session.hpp>` et liez `cynfi::core`. Ce programme complet génère 2304 pixels depuis une paire de couleur constante. Le backend analytique ne nécessite aucun réseau entraîné.

```cpp
#include <cynfi/core/session.hpp>
#include <iostream>
#include <utility>
#include <vector>

int main() {
    cynfi::CpuNfiSessionCreateInfo info;
    info.backend = cynfi::Backend::Analytical;
    auto result = cynfi::CpuNfiSession::create(info);
    if (!result.ok()) {
        std::cerr << result.status().message << '\n';
        return 1;
    }
    auto session = std::move(result).value();
    constexpr unsigned width = 64, height = 36;
    std::vector<cynfi::Float4> first(width * height, {0.2f, 0.4f, 0.6f, 1.0f});
    auto second = first;
    std::vector<cynfi::Float4> output(width * height);
    cynfi::CpuFrameInputs inputs;
    inputs.width = width;
    inputs.height = height;
    inputs.color0 = first;
    inputs.color1 = second;
    cynfi::FrameGenerateRequest request;
    request.mode = cynfi::GenerationMode::Interpolation;
    request.fraction = 0.5f;
    cynfi::FrameGenerateDiagnostics diagnostics;
    auto status = session.generateFrame(inputs, request, output, &diagnostics);
    if (!status.ok()) {
        std::cerr << status.message << '\n';
        return 1;
    }
    std::cout << output.size() << " pixels generated\n";
}
```

Contrôlez chaque `Result` ou `Status` avant de lire sa valeur. Le message d’erreur se trouve dans `status.message` ou `result.status().message`.

## Opérations publiques de session {#api}

| Opération | Utilisation |
| --- | --- |
| `CpuNfiSession::create(info)` | Créer depuis `CpuNfiSessionCreateInfo` et la configuration du pipeline |
| `createFromModel(pkg, backend, useEmaWeights)` | Créer depuis un paquet de modèle chargé |
| `setInterpNetwork(net)`, `setExtrapNetwork(net)` | Installer des réseaux CyNNL compatibles par valeur |
| `setBackend(backend)` | Choisir Auto, Analytical, CpuFp32, CpuFp16 ou CpuDp4a ; les choix GPU sont refusés |
| `generateFrame(inputs, request, output, diagnostics)` | Écrire une image dans un tableau de sortie appartenant à l’appelant |
| `generateMultiFrame(inputs, mode, multiplier, outputs, diagnostics)` | Remplir un vecteur d’images générées en préparant le flot une seule fois |

`Auto` choisit le chemin neuronal CPU FP32 quand le réseau nécessaire existe ; sans réseau, la reconstruction est analytique. Consultez `FrameGenerateDiagnostics::activeBackend`, `usedSceneCutFallback` et `usedExtrapGuardrail` pour comprendre le traitement réel.

## Traitement continu et durée de vie {#streaming}

Les vues d’entrée ne possèdent pas les données : gardez les tableaux valides pendant l’appel. Une session possède ses tampons de travail et réseaux ; utilisez des sessions distinctes pour le traitement simultané. Définissez `frameId0/1` avec des identifiants non nuls stables pour le contenu des images. Quand l’ancienne I1 devient la nouvelle I0, réutilisez son identifiant pour réutiliser sa pyramide de luminance. Ne réutilisez jamais un identifiant pour des pixels modifiés.

Consultez le [contrat d’entrée](doc:pipeline#inputs) pour le mouvement, la profondeur et le HUD, puis le [chargement des modèles](doc:models#loading) pour passer de cet exemple analytique à l’inférence entraînée.
