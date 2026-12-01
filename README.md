# Musica

**Musica** est un prototype de reconnaissance automatique d’accords à partir de
courts extraits audio WAV.

L’objectif est de montrer comment un pipeline audio peut transformer un fichier
sonore en prédiction d’accord. Ce type de brique peut servir, à terme, à des
usages comme l’aide à la transcription, l’indexation simple d’extraits musicaux
ou l’analyse automatique de petits catalogues audio.

## À lire

- [Setup](docs/SETUP.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Guide pédagogique](docs/GUIDE.md)
- [Notebook](musica.ipynb)

## Setup rapide

Depuis la racine du dépôt :

```bash
uv sync --extra dev
uv run musica setup-env
```

Musica supporte Python 3.12 et 3.13. TensorFlow 2.21 ne publie pas encore de
wheel pour Python 3.14, donc le dépôt inclut `.python-version` pour guider `uv`
vers Python 3.13.

`setup-env` prépare ce qui manque. À la
fin, le dataset de travail doit contenir ces dossiers :

```text
audio/chords/clean
audio/chords/noisy
audio/chords/realistic
audio/chords/recorded
```

Les fichiers de `assets/recorded` sont copiés dans `audio/chords/recorded`
pendant le setup.

Pour voir ce qui serait fait sans écrire de fichiers :

```bash
uv run musica setup-env --plan-only
```

FluidSynth est optionnel. Quand il est installé avec une SoundFont, Musica
l’utilise pour le rendu audio. Sinon, le rendu passe par PrettyMIDI.

Si le téléchargement automatique de la SoundFont échoue avec `HTTP Error 403:
Forbidden`, téléchargez manuellement `FluidR3_GM.sf2` depuis
[Musical Artifacts](https://musical-artifacts.com/artifacts/738/FluidR3_GM.sf2)
ou une autre source fiable, puis placez le fichier ici :

```text
assets/soundfonts/FluidR3_GM.sf2
```

Sans ce fichier, `setup-env` continue quand même avec le renderer `auto`, qui
utilise PrettyMIDI.

## Structure

| Dossier ou fichier | Rôle |
| --- | --- |
| `src/musica/cli/` | Définition des arguments, exécution et dispatch des commandes `musica`. |
| `src/musica/config.py`, `src/musica/config_sections.py`, `musica.toml` | Chargement du fichier TOML et validation Pydantic de ses sections. |
| `src/musica/audio/`, `augmentation/` | Génération et lecture de l’audio, manifestes et augmentation WAV. |
| `src/musica/data/` | Ingestion, validation et partitionnement des données. |
| `src/musica/modeling/`, `workflows/` | Extraction de caractéristiques, modèles et orchestration de l’entraînement. |
| `src/musica/mlops/`, `drift/` | Suivi MLflow, registre des modèles et mesure de la dérive. |
| `src/musica/serving/`, `observability/` | API FastAPI, schémas de réponse Pydantic, journaux et métriques. |
| `tests/` | Tests à plat, organisés par domaine dans les noms de fichiers. |
| `assets/`, `audio/`, `data/` | Ressources audio, jeux de données préparés et données locales. |
| `configs/`, `docker/`, `supervision/`, `.github/workflows/` | Configurations d’exécution, conteneurs, supervision et CI. |
| `docs/`, `examples/`, `musica.ipynb` | Documentation, exemples et démonstration interactive. |

## Commandes courantes

```bash
uv run musica setup-env
uv run python main.py
uv run musica build-manifest
uv run pytest
```

## Démonstration MLOps

Depuis un checkout propre, installez Python 3.12 ou 3.13, [uv](https://docs.astral.sh/uv/)
et Docker Compose. Le pipeline local utilise SQLite et enregistre les artefacts dans
le répertoire de travail. Le premier entraînement génère les audios dérivés et peut durer plusieurs minutes.

```bash
uv sync --locked --extra dev --extra serving --extra monitoring --extra drift
uv run --no-sync musica-mlops pipeline
uv run --no-sync musica-mlops versions
uv run --no-sync uvicorn musica.serving.app:get_app --factory --port 8000
```

Depuis un autre terminal, envoyez un extrait WAV et consultez les métriques.

```bash
curl -fsS -F 'file=@examples/G_maj.wav;type=audio/wav' http://localhost:8000/predict
curl -fsS http://localhost:8000/metrics
uv run --no-sync musica drift --scenario none --samples 30
uv run --no-sync musica drift --scenario combined --samples 30 --registry-model
```

Pour servir le champion dans Docker, entraînez le modèle avec le [serveur MLflow](docs/MLFLOW.md#6-serveur-mlflow--postgresql--minio) plutôt qu’avec SQLite. Copiez
`.env.example` dans `.env` et définissez `MLFLOW_TRACKING_URI=http://host.docker.internal:5001`.
Lancez `docker compose up -d --build` puis ouvrez Grafana après avoir démarré
la [pile de monitoring](docs/MONITORING.md). Configurez le webhook GitHub et l’URL
de vérification pour un [déploiement automatique distant](docs/CICD.md).

Réentraînez avec `uv run --no-sync musica-mlops retrain`, puis revenez à une version
antérieure avec `uv run --no-sync musica-mlops rollback`. Après modification de
l’alias, redémarrez l’API et contrôlez la version sur `/model`.

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync coverage run -m pytest -q
uv run --no-sync coverage report
```

## Livrables du TP

- [Rapport technique Word](docs/exports/MUSICA_RAPPORT_TECHNIQUE.docx)
- [Présentation PowerPoint](docs/exports/MUSICA_PRESENTATION_TP.pptx)
- [Démonstration vidéo de trois minutes](docs/exports/MUSICA_DEMONSTRATION_TP.mp4)
- [Rapport de la simulation de dérive](docs/exports/MUSICA_RAPPORT_DERIVE.html)

## Assistant documentaire RAG

`POST /assistant` répond aux questions sur les prédictions, MLflow et la dérive
en citant les extraits consultés. La recherche fonctionne hors ligne et la
sélection par un LLM local s’active avec Ollama.
[Configuration et évaluation de l’assistant](docs/RAG.md).

## Entraînement sur des accords réellement joués

Le profil GuitarSet ajoute des prises de guitare acoustique et sépare les
guitaristes entre entraînement, validation et test. Il compare le CNN et la
régression enrichis à une régression entraînée uniquement sur le synthétique.
[Reproduire l’expérience GuitarSet](docs/GUITARSET.md).
