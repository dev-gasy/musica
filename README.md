# Musica

**Musica** est un prototype de reconnaissance automatique d’accords à partir de
courts extraits audio WAV.

Un utilisateur transmet un extrait contenant un accord isolé. Musica identifie
l’accord parmi 36 classes et affiche son nom, par exemple **G Maj**. Une application
peut intégrer cette identification via l’API pour faciliter la transcription
ou l’indexation d’extraits audio.

## Démo locale MLOps

### 1. Lancer les applications Docker

Depuis la racine du dépôt, avec Docker démarré, Docker Compose v2.24.4 ou
plus récent, Bash, curl et OpenSSL, lancez toute la démo en une commande.

```bash
bash scripts/demo-local.sh
```

Le premier démarrage peut prendre plusieurs minutes pour télécharger et
construire les images. Le script crée `configs/mlflow.env` avec des mots de
passe aléatoires si ce fichier manque. Il réutilise les services et volumes
Docker du projet. L’API charge le modèle champion du registre MLflow ou,
à défaut, le CNN fourni dans `deployment/`. Aucun entraînement n’est requis.

### 2. Ouvrir les applications dans le navigateur

| Application | À montrer pendant la démo |
|---|---|
| [Musica](http://127.0.0.1:8018/) | Importer un WAV et identifier l’accord. |
| [FastAPI](http://127.0.0.1:8000/docs) | Tester `POST /predict` et vérifier le modèle actif avec [`/health`](http://127.0.0.1:8000/health). |
| [MLflow · Experiments](http://127.0.0.1:5001/) | Ouvrir `Default` pour les prédictions. Dans `musica-chords`, déplier `pipeline` pour comparer le F1 macro du CNN et de la régression logistique. |
| [MLflow · Registre](http://127.0.0.1:5001/#/models/musica-chords) | Repérer l’alias `champion` et comparer sa version à celle de l’API. |
| [Grafana · Modèle](http://127.0.0.1:3000/d/musica-model) et [Grafana · API](http://127.0.0.1:3000/d/musica-technical) | Suivre les prédictions, les erreurs et les temps de réponse. |
| [Prometheus](http://127.0.0.1:9090/targets) | Vérifier que la cible `musica-api` est `UP`. |
| [Grafana Explore · Loki](http://127.0.0.1:3000/explore) | Sélectionner Loki et rechercher `{job="musica"}` pour consulter les journaux transmis par Promtail. |
| [Alertmanager](http://127.0.0.1:9093/) | Consulter les alertes actives. |
| [MinIO](http://127.0.0.1:9001/) | Explorer les artefacts MLflow avec les identifiants `AWS_ACCESS_KEY_ID` et `AWS_SECRET_ACCESS_KEY` de `configs/mlflow.env`. |
| [Evidently · Rapports](http://127.0.0.1:8019/) | Comparer les données avant et après perturbation. Lancer séparément les commandes de l’étape 3. |

PostgreSQL conserve les métadonnées de MLflow. Docker démarre PostgreSQL,
Promtail et Loki en arrière-plan. Sur une installation neuve, les essais
d’entraînement et l’alias `champion` apparaissent après [l’entraînement avec le serveur MLflow](docs/MLFLOW.md#6-serveur-mlflow--postgresql--minio).

1. Ouvrez [la démo audio](http://127.0.0.1:8018/). Écoutez l’exemple ou
   sélectionnez un fichier WAV de 5 Mio maximum contenant un seul accord.
2. Cliquez sur **Identifier l’accord** pour afficher l’accord, la confiance
   et la version du modèle. La première analyse peut prendre une minute.
3. Cliquez sur **Voir cette prédiction dans MLflow**. Chaque prédiction de
   cette page crée une exécution dans [MLflow](http://127.0.0.1:5001/)
   sous `Default`, avec le résultat et l’identifiant de requête, sans le WAV.
4. Consultez [Grafana · Modèle](http://127.0.0.1:3000/d/musica-model) et
   [Grafana · API](http://127.0.0.1:3000/d/musica-technical). Par défaut,
   utilisez `admin` / `admin` à la première connexion. Lancez plusieurs
   prédictions espacées de 15 secondes pour alimenter les graphiques.

### 3. Générer et ouvrir les rapports Evidently

Musica génère des rapports HTML à partir du jeu de test local. Les WAV
envoyés à la démo restent indépendants de cette comparaison. Depuis la
racine du dépôt, avec uv et Python 3.12 ou 3.13, préparez les dépendances
et les extraits audio lors de la première utilisation.

```bash
uv sync --locked --extra dev --extra serving --extra monitoring --extra drift
uv run --no-sync musica setup-env
```

Générez les deux rapports et laissez ce terminal ouvert pour les consulter.

```bash
uv run --no-sync musica drift --scenario none --samples 30
uv run --no-sync musica drift --scenario combined --samples 30
uv run --no-sync python -m http.server 8019 --bind 127.0.0.1 --directory reports/drift
```

Dans [les rapports locaux](http://127.0.0.1:8019/), ouvrez le dernier
`drift_none_*.html` (témoin), puis `drift_combined_*.html` (bruit, baisse
du volume et filtrage des aigus). Comparez la part des caractéristiques
dont la distribution a changé. Voir le [guide de la dérive](docs/DRIFT.md).

### 4. Arrêter la démo

Appuyez sur **Ctrl+C** dans le terminal du serveur de rapports Evidently.

Pour arrêter les services du projet, y compris l’API et la supervision,
sans supprimer les données, utilisez la commande suivante.

```bash
bash scripts/demo-local.sh stop
```

## Guide interactif des 15 diapositives

Depuis la racine du dépôt, avec Python 3.12 ou 3.13 et uv, lancez le guide local.

```bash
uv sync --locked --extra dev --extra serving --extra monitoring --extra drift
uv run --no-sync uvicorn demo.app:app --port 8017
```

Ouvrez [le guide Musica](http://127.0.0.1:8017/) et gardez le serveur actif.
Copiez les commandes dans un autre terminal à la racine du projet.
Les coches sont manuelles et enregistrées dans le navigateur. Les liens vers
les outils locaux nécessitent le démarrage des services correspondants.
Le lecteur audio utilise le modèle local du guide, distinct de l’API Docker sur le port 8000.

## À lire

- [Démonstration et proposition de pilote](docs/INVESTISSEURS.md)
- [Setup](docs/SETUP.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Guide technique](docs/GUIDE.md)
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

### Démontrer le retour arrière sans modifier le registre courant

Après la synchronisation des dépendances ci-dessus, cette démonstration peut
être lancée sans entraînement préalable.

```bash
uv run --no-sync python scripts/demo_rollback.py
```

Le script crée un registre SQLite temporaire et y enregistre la régression
en v1 puis le CNN en v2. Il rétablit ensuite la v1. À chaque étape, un nouveau
client de test FastAPI vérifie la version dans `/model` et la prédiction de
`G_maj.wav` dans `/predict`. Un chargement local de secours fait échouer le test.
Le registre temporaire est supprimé à la fin. Ces numéros de version sont propres
à la démonstration. Le CNN embarqué dans Docker reste la v1 de Musica.

Consulter les [scores et matrices de confusion](docs/resultats/README.md)
pour distinguer l’essai court, le modèle livré et le profil GuitarSet.

### Vérifier le CNN directement dans Docker

Avec Docker, Bash, curl et jq, depuis la racine du dépôt, sur un port 8000 libre, lancez ce contrôle indépendamment de l’entraînement précédent.

```bash
docker build -t musica-api:verification .
docker run --rm -d --name musica-verification -p 127.0.0.1:8000:8000 musica-api:verification
bash .github/scripts/check-api.sh http://localhost:8000
curl -fsS http://localhost:8000/model
docker stop musica-verification
```

Le [CNN embarqué](docs/CICD.md#provenance-et-preuves) reconnaît les quatre exemples. Ce contrôle vérifie le service. Pour mesurer la généralisation, consulter [GuitarSet](docs/GUITARSET.md). Si un ancien fichier `.env` pointe vers un modèle absent, utiliser `MUSICA_LOCAL_MODEL_PATH=deployment/musica-chords-v1.keras`.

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

- [Rapport technique Word](delivery/MUSICA_RAPPORT_TECHNIQUE.docx)
- [Présentation PowerPoint](delivery/MUSICA_PRESENTATION_TP.pptx)
- [Démonstration vidéo de trois minutes](delivery/MUSICA_DEMONSTRATION_TP.mp4)
- [Narration française avec minutage](delivery/MUSICA_NARRATION.docx) · [Écouter la piste audio](delivery/MUSICA_NARRATION.m4a)
- [Rapport de la simulation de dérive](delivery/MUSICA_RAPPORT_DERIVE.html)

Pour régénérer la voix française avec [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox), exécuter `uv run scripts/narration.py` avec FFmpeg installé. Le premier lancement télécharge le modèle. Le script lit le minutage du DOCX, conserve les deux premières secondes du M4A et remplace la piste audio et la vidéo dans `delivery/` sans réencoder les images.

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
