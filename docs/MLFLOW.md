# Entraînement, évaluation, MLflow et versionnage

Ce document couvre les sections *Entraînement*, *Évaluation*, *MLflow* et *Versionnage* du TP,
ainsi que les points 1 et 4 de la démonstration (pipeline reproductible, réentraînement et rollback).

Code : `src/musica/mlops/` · CLI : `musica-mlops` · Tests : `tests/mlops/test_pipeline_mlflow.py`, `tests/mlops/test_mlops_metrics.py` et `tests/mlops/test_registry.py`.

## 1. Une commande : données brutes → modèle enregistré

```bash
uv run musica-mlops pipeline
```

Étapes enchaînées (`musica.mlops.pipeline.run_pipeline`) :

1. Ingestion des prises et clips ESC‑10 dans `data/raw/`, avec journal, SHA‑256 et provenance. Les copies ESC‑10 versionnées permettent de travailler hors ligne. En leur absence, la récupération HTTP applique une politique de relance.
2. Génération des accords et augmentations manquants dans `audio/chords/`.
3. Validation Pandera, retrait des fichiers invalides et split par groupe d’origine. Les prises réelles sont réservées au test. Le manifeste des splits et le journal d’ingestion sont enregistrés dans MLflow.
4. Extraction des chromas CQT, entraînement et évaluation des deux candidats dans des runs distincts.
5. Sélection par F1 macro de validation, enregistrement et promotion éventuelle selon le contrôle qualité.

Les fichiers de départ sont identifiés par le commit Git et les empreintes d’ingestion. Les données dérivées sont reconstruites localement. Le stage `train` de `dvc.yaml` permet d’orchestrer la même commande après `uv run dvc init`. Le stockage DVC distant est optionnel et doit être provisionné séparément.

## 2. Modèles comparés

| Modèle | Entrée | Rôle |
|---|---|---|
| `cnn` | trames chroma-CQT `(frames, 12, 1)` | CNN Keras existant (3 blocs conv + BN + dropout, early stopping, ReduceLROnPlateau) |
| `logreg` | moyenne + écart-type de chaque classe de hauteur sur le temps (24 features) | Baseline scikit-learn (StandardScaler + régression logistique) |

Les deux modèles reçoivent la même augmentation (12 transpositions). La baseline est rapide et
interprétable : le CNN n'est retenu que s'il la bat en validation, ce qui justifie sa complexité.
Le CNN exploite la dynamique temporelle (attaque, résonance) que la baseline perd en moyennant.

Choisir un sous-ensemble : `musica-mlops pipeline --models logreg`.

## 3. Métriques et justification

Problème : classification multi-classe (36 accords = 12 fondamentales × maj/min/dim), classes équilibrées.

| Métrique | Pourquoi |
|---|---|
| `accuracy` | lecture métier directe : part d'accords reconnus |
| `f1_macro` | **métrique de sélection** : moyenne par classe, pénalise un modèle qui sacrifie les accords difficiles (dim) |
| `top3_accuracy` | diagnostic hors ligne uniquement, la reconnaissance retient un seul accord |
| `log_loss` | calibration des probabilités affichées |

Chaque métrique est loggée pour `train_`, `val_` et `test_`.

### Surapprentissage

`overfit_gap = train_accuracy − val_accuracy` est loggé pour chaque modèle ; `overfitting = 1`
si l'écart dépasse 0,10. À score de validation égal, le modèle au plus petit écart est retenu.
Pour le CNN, les courbes `training/training_log.csv` (loss/val_loss par époque) sont en artefact.

### Analyse des erreurs

Artefacts `evaluation/classification_report.txt` et `evaluation/confusion_matrix.csv` par run.
Confusions attendues : accords qui partagent deux notes (ex. `C_min` / `Eb_maj`, `B_dim` / `G_maj`).

### Limites et conditions d'utilisation

- Données majoritairement synthétiques (rendu MIDI + bruit) : la performance sur enregistrements réels
  peut être inférieure ; surveiller via le bloc drift.
- Triades uniquement (pas de 7e, renversements partiellement couverts), extraits ~1,5 s mono-accord.
- Le test est petit : interpréter les écarts < 2–3 points avec prudence.

## 4. Tracking MLflow

Par exécution : un run parent (`pipeline` ou `retrain`) et un run enfant par modèle.

| Élément | Contenu |
|---|---|
| Paramètres | hyperparamètres, tailles de split, digest du dataset, config features |
| Métriques | `{train,val,test}_{accuracy,f1_macro,top3_accuracy,log_loss}`, `overfit_gap`, `overfitting` |
| Artefacts | rapport de classification, matrice de confusion, log d'entraînement, `comparison.json`, `labels.json` |
| Modèles | `mlflow.tensorflow` (CNN) / `mlflow.sklearn` (baseline) avec signature |
| Tags | `git_commit`, `best_model`, `registered_version`, `flavor` |

Comparer : UI MLflow → expérience `musica-chords` → sélectionner les runs enfants → *Compare*.

## 5. Model Registry, réentraînement, rollback

Modèle enregistré `musica-chords` (variable `MUSICA_MODEL_NAME`). On utilise les **alias**
(les *stages* sont dépréciés depuis MLflow 2.9) :

- `@champion` : version servie (`models:/musica-chords@champion`) ;
- `@previous` : ancien champion, cible par défaut du rollback.

Gate de promotion : la nouvelle version ne devient champion que si son `val_f1_macro` est ≥ à celui
du champion actuel (sinon elle est enregistrée mais non promue). `--force-promote` contourne le gate,
`--no-promote` enregistre sans promouvoir.

```bash
# Réentraînement complet (ignore le cache modèle), promotion seulement si non dégradé
uv run musica-mlops retrain

# État du registry
uv run musica-mlops versions

# Rollback vers l'ancien champion (@previous), ou vers une version précise
uv run musica-mlops rollback
uv run musica-mlops rollback --version 3

# Promotion manuelle
uv run musica-mlops promote 4
```

L’API résout l’alias au démarrage. Après une promotion ou un rollback, redémarrez l’API et vérifiez la version renvoyée par `/model`, puis lancez une prédiction.

Chaque promotion pose le tag `promotion_reason` sur la version (traçabilité du rollback).

## 6. Serveur MLflow : PostgreSQL + MinIO

Par défaut le tracking est local (`sqlite:///mlflow.db`, artefacts dans `./mlruns`).
Pour la configuration cible :

```bash
cp configs/mlflow.env.example configs/mlflow.env   # puis changer les mots de passe
```

```bash
docker compose --project-directory . -f docker/compose/mlflow.yml --env-file configs/mlflow.env up -d --build
```

Le premier démarrage compile MinIO et son client `mc` à partir de versions figées des sources officielles.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5001
uv run musica-mlops pipeline
```

- backend store : PostgreSQL 16 (volume `mlflow-postgres`) ;
- artifact store : MinIO, bucket `mlflow`, servi par le serveur (`--serve-artifacts`) : le client n'a
  besoin d'aucun identifiant S3 ;
- UI MLflow : http://localhost:5001 · console MinIO : http://localhost:9001.

`configs/mlflow.env` est ignoré par git ; aucun secret n'est versionné.

## 7. Versionnage

- Code, configs (`musica.toml`, `configs/`), pipeline (`dvc.yaml`) : git.
- Modèles : Model Registry MLflow (versions numérotées + alias), reliés au commit via le tag `git_commit`.
- Données : DVC, remote S3 sur le bucket `dvc` de MinIO :

```bash
uv run dvc init
```

```bash
uv run dvc remote add -d minio s3://dvc
```

```bash
uv run dvc remote modify minio endpointurl http://localhost:9000
```

```bash
uv run dvc add audio/chords
```

```bash
git add audio/chords.dvc .dvc dvc.yaml && git commit -m "Version chord dataset"
```

```bash
uv run dvc push
```

Les identifiants MinIO sont fournis à DVC par `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
(ou `dvc remote modify --local`), jamais commités.

## 8. Vérification

```bash
uv sync --extra dev
```

```bash
uv run pytest tests/mlops -q
```

Les tests `tests/mlops` n'utilisent pas TensorFlow : ils entraînent la baseline sur des chromas
synthétiques et utilisent un MLflow sqlite temporaire pour vérifier tracking, registry, gate,
réentraînement et rollback.
