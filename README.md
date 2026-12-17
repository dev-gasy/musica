# Musica

Musica reconnaît un accord isolé parmi 36 classes à partir d’un court extrait WAV.
Pour essayer le modèle fourni, lancez la **démo Docker** ci-dessous. Aucun entraînement
n’est nécessaire. Pour modifier le code ou entraîner un modèle sans Docker,
passez à [l’installation Python](#installation-python).

## Récupérer le projet

Si vous avez déjà le dépôt, ouvrez un terminal à sa racine, là où se trouvent
`musica.toml` et `docker-compose.yml`. Sinon, exécutez les commandes suivantes.

```console
git clone https://github.com/dev-gasy/musica.git
cd musica
```

Exécutez toutes les commandes du guide depuis ce dossier, y compris dans les nouveaux terminaux.

## Lancer la démo Docker

### 1. Vérifier les prérequis

Installez [Docker avec Compose](https://docs.docker.com/compose/install/) (v2.24.4 ou plus récente)
et [uv](https://docs.astral.sh/uv/getting-started/installation/). Démarrez Docker.
Vérifiez que Docker et uv sont disponibles
et préparez Python 3.13, la version indiquée dans `.python-version`.

```console
docker info
docker compose version
uv --version
uv python install 3.13
```

Les ports 3000, 3100, 5001, 8000, 8018, 8019, 9000, 9001, 9090 et 9093
doivent être libres ou déjà utilisés par les services de cette démo.

### 2. Démarrer les services

```console
uv run --no-project python scripts/demo_local.py
```

Le premier lancement nécessite une connexion Internet et peut prendre plusieurs
minutes. Le script construit les images, crée `configs/mlflow.env` avec des mots
de passe aléatoires si le fichier manque et prépare les données nécessaires aux
rapports Evidently. Le fichier `.env` est facultatif. Gardez les identifiants locaux privés.

L’API charge le modèle `champion` de MLflow ou, à défaut, le CNN fourni dans
`deployment/`. Attendez que le terminal affiche les adresses de la démo et des
rapports. Les services continuent de tourner en arrière-plan.

### 3. Identifier un premier accord

1. Ouvrez [Musica](http://127.0.0.1:8018/) et cliquez sur **Importer**.
2. Sélectionnez [examples/G_maj.wav](examples/G_maj.wav) ou un WAV de 5 Mio maximum contenant un seul accord.
3. Cliquez sur **Identifier l’accord**. La première analyse peut prendre une minute.
   Avec le CNN fourni, le résultat attendu pour cet exemple est **G Maj** (sol majeur).
4. Cliquez sur **Voir dans MLflow** pour retrouver la prédiction dans l’expérience
   `Default`. La page y enregistre le résultat et l’identifiant de requête, sans le WAV.

Pour tester directement l’API, exécutez le script Python suivant. Il attend que
le modèle soit chargé, affiche la réponse de `/health` puis envoie `G_maj.wav`
à `/predict`. Le champ `prediction` contient l’accord reconnu.

```console
uv run --no-project --with httpx python scripts/check_api.py
```

### 4. Arrêter et relancer la démo

```console
uv run --no-project python scripts/demo_local.py stop
```

Cette commande arrête aussi l’API et la supervision. Les volumes et les données
sont conservés. Relancez la démo avec `uv run --no-project python scripts/demo_local.py`.

### En cas de problème

- **Docker ne répond pas** — démarrez le moteur Docker et vérifiez que `docker info` affiche la section serveur.
- **Port déjà occupé** — vérifiez les ports publiés avec `docker ps`. Si vous avez lancé l’API Python sur le port 8000, arrêtez-la avec `Ctrl+C`.
- **Service indisponible** — consultez les derniers journaux de l’API avec `docker compose logs --tail=100 api`, puis le [guide de dépannage](docs/TROUBLESHOOTING.md).

## Explorer les services de la démo

Gardez la démo en marche pour accéder aux liens suivants.

| Application | Utilisation |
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
| [Evidently · Rapports](http://127.0.0.1:8019/) | Comparer les données avant et après perturbation. |

PostgreSQL conserve les métadonnées de MLflow. Docker démarre PostgreSQL,
Promtail et Loki en arrière-plan. Sur une installation neuve, les essais
d’entraînement et l’alias `champion` apparaissent après [l’entraînement avec le serveur MLflow](docs/MLFLOW.md#6-serveur-mlflow--postgresql--minio).

Pour Grafana, utilisez par défaut `admin` / `admin` à la première connexion.
Lancez plusieurs prédictions espacées de 15 secondes pour alimenter les graphiques.

### Actualiser les rapports Evidently

Le script prépare les extraits audio si nécessaire et génère chaque rapport
manquant à partir du jeu de test local. Les WAV envoyés à la démo restent
indépendants de cette comparaison. Pour actualiser les deux rapports
pendant que la démo tourne, exécutez ces commandes.

```console
uv run --locked --inexact --extra drift musica drift --scenario none --samples 30
uv run --locked --inexact --extra drift musica drift --scenario combined --samples 30
```

Dans [les rapports locaux](http://127.0.0.1:8019/), ouvrez le dernier
`drift_none_*.html` (témoin), puis `drift_combined_*.html` (bruit, baisse
du volume et filtrage des aigus). Comparez la part des caractéristiques
dont la distribution a changé. Voir le [guide de la dérive](docs/DRIFT.md).

## Installation Python

Utilisez [uv](https://docs.astral.sh/uv/getting-started/installation/) avec Python
3.13 (3.12 est également pris en charge). Installez les dépendances dans `.venv`
à partir de `uv.lock`. Les commandes `uv run --no-sync` utilisent ensuite cet
environnement sans avoir à l’activer.

```console
uv python install 3.13
uv sync --locked --extra dev --extra serving --extra monitoring --extra drift
uv run --no-sync musica --help
```

### Préparer les données

Les chemins et paramètres d’entraînement se règlent dans [musica.toml](musica.toml).
La première commande affiche les opérations prévues. La seconde prépare les fichiers manquants.

```console
uv run --no-sync musica setup-env --plan-only
uv run --no-sync musica setup-env
```

Vérifiez que les quatre répertoires suivants existent.

```text
audio/chords/clean
audio/chords/noisy
audio/chords/realistic
audio/chords/recorded
```

Les fichiers de `assets/recorded` sont copiés dans `audio/chords/recorded`
pendant le setup.

FluidSynth est optionnel. Quand il est installé avec une SoundFont, Musica
l’utilise pour le rendu audio. Sinon, le rendu passe par PrettyMIDI.

Si le téléchargement automatique de la SoundFont échoue avec `HTTP Error 403:
Forbidden`, téléchargez manuellement `FluidR3_GM.sf2` depuis
[Musical Artifacts](https://musical-artifacts.com/artifacts/738/FluidR3_GM.sf2)
ou une autre source fiable, puis placez le fichier ici :

```text
assets/soundfonts/FluidR3_GM.sf2
```

Sans ce fichier, `setup-env` continue quand même avec le mode de rendu `auto`, qui
utilise PrettyMIDI.

### Entraîner et lancer l’API locale

Arrêtez la démo Docker si elle occupe le port 8000. Par défaut, le pipeline local
utilise SQLite et stocke les artefacts dans le répertoire de travail.
Le premier entraînement peut prendre plusieurs minutes.

```console
uv run --no-sync musica-mlops pipeline
uv run --no-sync musica-mlops versions
uv run --no-sync uvicorn musica.serving.app:get_app --factory --port 8000
```

Depuis un autre terminal, envoyez un extrait WAV et consultez [les métriques](http://127.0.0.1:8000/metrics).

```console
uv run --no-sync python scripts/check_api.py
uv run --no-sync musica drift --scenario none --samples 30
uv run --no-sync musica drift --scenario combined --samples 30 --registry-model
```

Arrêtez le serveur avec `Ctrl+C` dans le premier terminal.

### Guide interactif des 15 diapositives

Après l’installation Python, lancez le guide local.

```console
uv run --no-sync uvicorn demo.app:app --port 8017
```

Ouvrez [le guide Musica](http://127.0.0.1:8017/) et gardez le serveur actif.
Copiez les commandes dans un autre terminal à la racine du projet.
Les coches sont manuelles et enregistrées dans le navigateur. Les liens vers
les outils locaux nécessitent le démarrage des services correspondants.
Le lecteur audio utilise le modèle local du guide, distinct de l’API Docker sur le port 8000.

### Vérifier le code et lancer les tests

```console
uv run --no-sync pytest
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync coverage run -m pytest -q
uv run --no-sync coverage report
```

## Vérifications et déploiement

### Démontrer le retour arrière sans modifier le registre courant

Après la synchronisation des dépendances ci-dessus, cette démonstration peut
être lancée sans entraînement préalable.

```console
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

Avec Docker et uv, depuis la racine du dépôt, sur un port 8000 libre, lancez ce contrôle indépendamment de l’entraînement précédent.

```console
docker build -t musica-api:verification .
docker run --rm -d --name musica-verification -p 127.0.0.1:8000:8000 musica-api:verification
uv run --no-project --with httpx python scripts/check_api.py --verify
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

## À lire

- [Démonstration et proposition de pilote](docs/INVESTISSEURS.md)
- [Configuration détaillée](docs/SETUP.md)
- [Dépannage](docs/TROUBLESHOOTING.md)
- [Guide technique](docs/GUIDE.md)
- [Notebook](musica.ipynb)

## Livrables du TP

Les livrables sont conservés localement dans `delivery/` et ne sont pas inclus
dans le dépôt Git. Ils sont facultatifs pour lancer Musica.

Si vous disposez des fichiers originaux de narration et de la vidéo attendus par [le script](scripts/narration.py), vous pouvez régénérer la voix française avec [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) en exécutant `uv run scripts/narration.py` avec FFmpeg installé. Le premier lancement télécharge le modèle. Le script lit le minutage du DOCX, conserve les deux premières secondes du M4A et remplace la piste audio et la vidéo dans `delivery/` sans réencoder les images.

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
