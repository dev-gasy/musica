# Data drift / Model drift

Module : `src/musica/drift/` — commande : `musica drift`.

## Les trois types de dérive

| Type | Ce qui change | Comment on le détecte ici |
|---|---|---|
| **Data drift** | P(X) : distribution des entrées (volume, bruit, timbre, bande passante) | Test KS par feature + rapport Evidently `DataDriftPreset` |
| **Concept drift** | P(y\|X) : la relation entrée → label | Scénario `pitch` (audio transposé, labels d'origine conservés), ou perte de performance sans data drift |
| **Performance drift** | L'accuracy du modèle sur des données labellisées récentes | Écart d'accuracy référence / récent > `--max-accuracy-drop` |

## Démarche (exigences du TP)

1. **Jeu de référence** : clips du split *train* (`ChordDataset.split()`, seed de la config), résumés en 19 features tabulaires
   (`rms`, `peak`, `zero_crossing_rate`, `spectral_centroid/bandwidth/rolloff/flatness`, `chroma_00..11`).
2. **Jeu récent** : clips du split *test* (jamais vus à l'entraînement), auxquels on applique une **dérive simulée contrôlée**
   (`drift/simulation.py`, qui réutilise `augmentation.noise.mix_at_snr`, `augmentation.realism.apply_gain`
   et `augmentation.transpose.pitch_shift_audio`) :

   | Scénario | Perturbation |
   |---|---|
   | `none` | aucune (contrôle : on n'attend aucune alerte) |
   | `noise` | bruit blanc, SNR 5 dB |
   | `gain` | −18 dB |
   | `lowpass` | passe-bas à 1500 Hz |
   | `pitch` | +2 demi-tons, labels conservés → concept drift |
   | `combined` | bruit 10 dB + −12 dB + passe-bas 2500 Hz |

   Chaque paramètre peut être surchargé : `--noise-snr-db`, `--gain-db`, `--pitch-semitones`, `--lowpass-hz`.
3. **Comparaison des distributions** : test de Kolmogorov-Smirnov à deux échantillons par feature
   (une feature dérive si p < `--p-value`, 0,05 par défaut). Si Evidently est installé, le rapport HTML Evidently est produit en plus.
4. **Seuil d'alerte** : alerte si la part de features dérivées ≥ `--share-threshold` (0,3 par défaut),
   ou si une dérive de concept ou de performance est détectée. `--fail-on-drift` renvoie le code 2 (utilisable en CI ou par un cron).
5. **Rapport et journalisation** dans `reports/drift/` :
   - `drift_<scenario>_<timestamp>.html` : rapport Evidently, ou tableau HTML de repli ;
   - `drift_<scenario>_<timestamp>.json` : résumé (features dérivées, statistiques KS, accuracy, types de dérive) ;
   - `reference_features.csv`, `current_features_<scenario>.csv` : jeux comparés ;
   - `drift_events.jsonl` : un événement par exécution, également loggé (`DRIFT_EVENT`, niveau WARNING si alerte).

## Utilisation

```bash
uv sync --extra dev --extra drift
uv run musica drift --scenario none
uv run musica drift --scenario combined
uv run musica drift --scenario noise --model logs/models/<signature>/best_model.keras
uv run musica drift --scenario pitch --model logs/models/<signature>/best_model.keras
uv run musica drift --scenario gain --gain-db -30 --share-threshold 0.2 --fail-on-drift
uv run pytest tests/drift
```

Résultats attendus : `none` → `no_drift`. `noise`, `gain`, `lowpass` → `data_drift` (rms/peak ou flatness/zcr/centroid dérivent),
avec `performance_drift` si l'accuracy chute de plus de 10 points. `pitch` → `concept_drift` (les chroma tournent, les labels non).

## Mesures correctives

| Diagnostic | Action |
|---|---|
| Data drift sans perte de performance | Surveiller ; vérifier la chaîne d'acquisition (gain, micro). Pas de réentraînement immédiat. |
| Data drift + performance drift | **Réentraîner** en ajoutant aux données d'entraînement des exemples couvrant la nouvelle distribution : `musica augment-noise`, `musica augment-realistic` (gain, filtrage, réverbération), puis `python main.py` ; comparer le nouveau run au modèle en production dans MLflow avant de le promouvoir. |
| Dérive d'amplitude seule (`rms`, `peak`) | Normaliser le niveau (RMS/peak) avant l'extraction des features : correction peu coûteuse, sans réentraînement. |
| Concept drift (relation entrée → label) | Relabelliser un échantillon récent, mettre à jour le jeu de référence, réentraîner (augmentation par transposition `musica augment-transpose`) et revalider. |
| Après correction | Relancer `musica drift` sur le nouveau modèle et le nouveau jeu de référence ; l'alerte doit disparaître. |

Politique de déclenchement proposée : exécution périodique de `musica drift --fail-on-drift` ; en cas d'alerte (événement dans
`drift_events.jsonl`), ouverture d'un réentraînement si `performance_drift` est présent, sinon simple investigation.
