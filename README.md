# Laboratoire MLOps — Musica

Reconnaissance d’accords à partir de fichiers WAV, de la préparation des données
à la supervision d’une API FastAPI.

**Premier lancement** — installez [les prérequis](#5-prérequis), puis lancez
`python tasks.py install` et `python tasks.py demo` depuis la racine du projet.
Ouvrez [Musica](http://127.0.0.1:8018/) une fois les services prêts.

## Table des matières

- [1. Description du projet](#1-description-du-projet)
- [2. Architecture](#2-architecture)
- [3. Technologies et versions](#3-technologies-et-versions)
- [4. Structure du projet](#4-structure-du-projet)
- [5. Prérequis](#5-prérequis)
- [6. Installation de l’environnement virtuel](#6-installation-de-lenvironnement-virtuel)
- [7. Le lanceur de tâches tasks.py](#7-le-lanceur-de-tâches-taskspy)
- [8. Exécution rapide](#8-exécution-rapide)
- [9. Exécution pas à pas](#9-exécution-pas-à-pas)
- [10. Servir l’API avec Uvicorn](#10-servir-lapi-avec-uvicorn)
- [11. Intégration et déploiement avec GitHub Actions](#11-intégration-et-déploiement-avec-github-actions)
- [12. Référence de l’API REST](#12-référence-de-lapi-rest)
- [13. Supervision et alertes](#13-supervision-et-alertes)
- [14. Configuration](#14-configuration)
- [15. Résultats obtenus](#15-résultats-obtenus)
- [16. Dépannage](#16-dépannage)
- [17. Pour aller plus loin](#17-pour-aller-plus-loin)

## 1. Description du projet

Musica identifie un accord isolé parmi 36 classes (12 notes et 3 qualités).
Le laboratoire permet de tester un CNN déjà entraîné, de comparer ce modèle à une
régression logistique et de suivre les prédictions, les erreurs et la dérive.

## 2. Architecture

```text
Fichiers WAV → préparation → caractéristiques → CNN et régression → registre MLflow
                                                                          ↓
Navigateur → interface Musica → API FastAPI ← modèle champion ou CNN fourni
                   ↓                 ├── métriques → Prometheus → Grafana
                 MLflow              └── journaux → Promtail → Loki → Grafana

Jeu de test → scénarios de perturbation → rapports Evidently
```

Par défaut, le pipeline Python utilise SQLite (`mlflow.db`). La démo Docker dispose
de son propre serveur MLflow avec PostgreSQL et MinIO. Pour rendre un modèle
entraîné localement visible dans la démo, suivez le [guide MLflow](docs/MLFLOW.md#6-serveur-mlflow--postgresql--minio).

## 3. Technologies et versions

| Composant | Version ou référence | Utilisation |
|---|---|---|
| Python | 3.12 ou 3.13 | 3.13 en local par défaut, 3.12 dans Docker |
| TensorFlow et scikit-learn | [uv.lock](uv.lock) | Entraînement et prédiction |
| FastAPI et Uvicorn | [pyproject.toml](pyproject.toml) | Service HTTP |
| MLflow et Evidently | [uv.lock](uv.lock) | Suivi des expériences et dérive |
| Docker Compose | 2.24.4 ou plus récent | Démarrage de la démo et de la supervision |

## 4. Structure du projet

```text
musica/
├── tasks.py                    Commandes du projet
├── main.py                     Ancien point d’entrée de l’entraînement
├── pyproject.toml              Dépendances et configuration des outils
├── uv.lock                     Versions verrouillées
├── requirements*.txt           Installation avec pip
├── musica.toml                 Configuration de l’entraînement
├── .env.example                Exemple de configuration de l’API
├── src/musica/                 Paquet Python
│   ├── audio/, augmentation/   Génération et transformation des WAV
│   ├── data/, modeling/        Données, modèles et évaluation
│   ├── mlops/, workflows/      Entraînement et registre MLflow
│   ├── serving/                API FastAPI
│   ├── observability/, drift/  Métriques, journaux et dérive
│   └── cli/                    Commandes du paquet
├── scripts/                    Automatisation en Python
│   ├── demo_local.py           Démarrage et arrêt des services
│   ├── check_api.py            Contrôle des prédictions
│   └── demo_rollback.py        Démonstration du retour arrière
├── tests/                      Tests regroupés par domaine
├── demo/                       Interfaces web et guide interactif
├── notebooks/                  Notebook et fonctions de visualisation
├── assets/, examples/          Ressources et extraits WAV
├── deployment/                 Modèles livrés et empreintes SHA-256
├── configs/                    Profils et modèles de configuration
├── Dockerfile                  Image de l’API
├── docker-compose.yml          Service API par défaut
├── docker/                     Images MLflow et MinIO
│   └── compose/                Services complémentaires de la démo
├── monitoring/                 Prometheus, Grafana, Loki et alertes
├── .github/workflows/          Intégration et déploiement
└── docs/
    ├── assignment/             Consignes originales du projet
    ├── results/                Scores et matrices de confusion
    └── exports/, images/       Supports et illustrations
```

Les tâches créent les données de travail dans `audio/`, `data/raw/` et `models/`.
Les journaux et les rapports sont écrits dans `logs/`, `mlruns/` et `reports/`.
Les fichiers locaux contenant des secrets restent hors du dépôt.

Pour ajouter un module à `src/musica/serving/`, placez ses tests dans
`tests/serving/`. Exécutez ce groupe avec `python tasks.py tests tests/serving -q`.
Les tests partagent les fixtures de `tests/conftest.py`.

## 5. Prérequis

Installez [Python](https://www.python.org/downloads/) 3.12 ou 3.13 et
[uv](https://docs.astral.sh/uv/getting-started/installation/). Si la commande Python
s’appelle `python3` ou `py -3.13` sur votre machine, remplacez `python` dans les exemples.

Si vous avez déjà le dépôt, ouvrez un terminal à sa racine, là où se trouvent
`musica.toml` et `docker-compose.yml`. Sinon, exécutez les commandes suivantes.

```console
git clone https://github.com/dev-gasy/musica.git
cd musica
```

Exécutez toutes les commandes du guide depuis ce dossier, y compris dans les nouveaux terminaux.

Pour la démo uniquement, démarrez [Docker avec Compose](https://docs.docker.com/compose/install/).
Vérifiez que `docker info` affiche la section serveur et que `docker compose version`
indique une version compatible.

Les ports 3000, 3100, 5001, 8000, 8018, 8019, 9000, 9001, 9090 et 9093
doivent être libres ou déjà utilisés par les services de cette démo.

## 6. Installation de l’environnement virtuel

```console
python --version
uv --version
python tasks.py install
```

Le lanceur utilise `uv sync --locked` avec les groupes optionnels de développement,
service, supervision et dérive. Il crée ou synchronise `.venv` et utilise ensuite
directement ses exécutables. Aucune activation manuelle n’est nécessaire.
Les fichiers `requirements*.txt` référencent les mêmes dépendances pour les utilisateurs de pip.

## 7. Le lanceur de tâches tasks.py

```console
python tasks.py help
python tasks.py data --plan-only
```

La première commande liste les tâches. La seconde affiche les opérations prévues
sans générer de fichiers audio. Les options placées après le nom d’une tâche
sont transmises à la commande correspondante.

| Objectif | Tâches |
|---|---|
| Gérer la démo | `demo`, `check-api`, `stop` |
| Préparer et entraîner | `data`, `manifest`, `train`, `pipeline` |
| Gérer le registre | `registry`, `promote`, `retrain`, `rollback` |
| Servir et évaluer | `api`, `guide`, `drift`, `tests`, `coverage` |

## 8. Exécution rapide

### Essayer le modèle fourni avec Docker

```console
python tasks.py demo
```

Le premier lancement nécessite une connexion Internet et peut prendre plusieurs
minutes. Le script construit les images, crée `configs/mlflow.env` avec des mots
de passe aléatoires si le fichier manque et prépare les données nécessaires aux
rapports Evidently. Le fichier `.env` est facultatif. Gardez les identifiants locaux privés.

L’API charge le modèle `champion` de MLflow ou, à défaut, le CNN fourni dans
`deployment/`. Attendez que le terminal affiche les adresses de la démo et des
rapports. Les services continuent de tourner en arrière-plan.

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
python tasks.py check-api
```

Pour arrêter les services et conserver les données, exécutez la commande suivante.

```console
python tasks.py stop
```

### Entraîner les modèles en local sans Docker

```console
python tasks.py pipeline
```

Cette tâche enchaîne la préparation des données, la comparaison des deux modèles
et l’affichage des versions enregistrées. Elle peut prendre plusieurs minutes.
Passez ensuite à [l’API locale](#10-servir-lapi-avec-uvicorn).

## 9. Exécution pas à pas

Ces étapes détaillent le pipeline local. Si vous venez de l’exécuter, vous pouvez
passer directement aux contrôles.

### Étape 1 — Préparer les données

```console
python tasks.py data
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

### Étape 2 — Comparer les modèles

```console
python tasks.py train
```

Relevez le F1 macro de validation des deux candidats et le nom du modèle retenu.

### Étape 3 — Consulter le registre

```console
python tasks.py registry
```

Repérez la version associée à l’alias `champion`. Pour réentraîner les modèles,
utilisez `python tasks.py retrain`. Pour revenir à une version antérieure,
utilisez `python tasks.py rollback`, puis redémarrez l’API et vérifiez `/model`.

### Étape 4 — Comparer les rapports de dérive

La démo Docker génère les rapports manquants à partir du jeu de test local. Les WAV envoyés à la démo restent
indépendants de cette comparaison. Pour générer les deux rapports en local, exécutez ces commandes.

```console
python tasks.py drift --scenario none --samples 30
python tasks.py drift --scenario combined --samples 30
```

Dans `reports/drift/` ou [avec la démo Docker](http://127.0.0.1:8019/), ouvrez le dernier
`drift_none_*.html` (témoin), puis `drift_combined_*.html` (bruit, baisse
du volume et filtrage des aigus). Comparez la part des caractéristiques
dont la distribution a changé. Voir le [guide de la dérive](docs/DRIFT.md).

### Étape 5 — Vérifier le code et les tests

```console
python tasks.py tests -q
python tasks.py coverage -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

## 10. Servir l’API avec Uvicorn

Après l’entraînement, libérez le port 8000 avec `python tasks.py stop` si
la démo Docker est active. Dans un premier terminal, lancez le serveur.

```console
python tasks.py api
```

Dans un second terminal, exécutez `python tasks.py check-api` puis consultez
[la documentation interactive](http://127.0.0.1:8000/docs).
Arrêtez Uvicorn avec `Ctrl+C` dans le premier terminal.

## 11. Intégration et déploiement avec GitHub Actions

Le [workflow CI/CD](.github/workflows/ci.yml) contrôle le formatage, les tests,
la couverture et les prédictions de l’image Docker. Voir le [guide de déploiement](docs/CICD.md).

### Vérifier le CNN directement dans Docker

Avec Docker et uv, depuis la racine du dépôt, sur un port 8000 libre, lancez ce contrôle indépendamment de l’entraînement précédent.

```console
docker build -t musica-api:verification .
docker run --rm -d --name musica-verification -p 127.0.0.1:8000:8000 musica-api:verification
python tasks.py check-api --verify
docker stop musica-verification
```

Le [CNN embarqué](docs/CICD.md#provenance-et-preuves) reconnaît les quatre exemples. Ce contrôle vérifie le service. Pour mesurer la généralisation, consulter [GuitarSet](docs/GUITARSET.md). Si un ancien fichier `.env` pointe vers un modèle absent, utiliser `MUSICA_LOCAL_MODEL_PATH=deployment/musica-chords-v1.keras`.

## 12. Référence de l’API REST

| Méthode | Route | Résultat attendu |
|---|---|---|
| GET | `/health` | `model_loaded` vaut `true` quand le modèle est prêt |
| GET | `/model` | Identité et version du modèle actif |
| POST | `/predict` | Accord et confiance pour un WAV envoyé dans le champ `file` |
| GET | `/metrics` | Mesures au format Prometheus |
| POST | `/assistant` | Réponse documentaire avec sources |

Consultez [les formats de requête et de réponse](docs/API.md).

## 13. Supervision et alertes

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

La règle `MusicaHighErrorRate` surveille le taux de réponses HTTP 5xx sur cinq minutes.
Consultez les [règles d’alerte](monitoring/prometheus/alerts.yml) et le
[guide de supervision](docs/MONITORING.md).

## 14. Configuration

| Fichier | Paramètres |
|---|---|
| [musica.toml](musica.toml) | Données, préparation audio et entraînement |
| [.env.example](.env.example) | Modèle local, alias MLflow, port de l’API et taille maximale des fichiers |
| [configs/mlflow.env.example](configs/mlflow.env.example) | Modèle de configuration de PostgreSQL et MinIO |

Pour personnaliser l’API Docker autonome, copiez `.env.example` dans `.env`.
La commande `demo` fixe ses propres ports et utilise `http://mlflow:5000` entre conteneurs.
Gardez `.env` et `configs/mlflow.env` hors de Git.

## 15. Résultats obtenus

| Modèle Musica v1 | F1 macro de validation | F1 macro de test |
|---|---:|---:|
| CNN livré | 99,13 % | 99,13 % |
| Régression logistique | 92,88 % | 93,40 % |

Ces valeurs viennent des [expériences archivées](docs/results/README.md).
Elles décrivent le jeu de données de la version livrée.

## 16. Dépannage

- **Docker ne répond pas** — démarrez le moteur Docker et vérifiez que `docker info` affiche la section serveur.
- **Port déjà occupé** — vérifiez les ports publiés avec `docker ps`. Si vous avez lancé l’API Python sur le port 8000, arrêtez-la avec `Ctrl+C`.
- **Service indisponible** — consultez les derniers journaux de l’API avec `docker compose logs --tail=100 api`, puis le [guide de dépannage](docs/TROUBLESHOOTING.md).

- **Commande introuvable dans .venv** — relancez `python tasks.py install` à la racine.
- **Registre Docker vide après entraînement** — vérifiez la destination MLflow indiquée en section 2.

## 17. Pour aller plus loin

### Guide interactif des 15 diapositives

Après l’installation Python, lancez le guide local.

```console
python tasks.py guide
```

Ouvrez [le guide Musica](http://127.0.0.1:8017/) et gardez le serveur actif.
Copiez les commandes dans un autre terminal à la racine du projet.
Les coches sont manuelles et enregistrées dans le navigateur. Les liens vers
les outils locaux nécessitent le démarrage des services correspondants.
Le lecteur audio utilise le modèle local du guide, distinct de l’API Docker sur le port 8000.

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

### À lire

- [Démonstration et proposition de pilote](docs/INVESTORS.md)
- [Configuration détaillée](docs/SETUP.md)
- [Dépannage](docs/TROUBLESHOOTING.md)
- [Guide technique](docs/GUIDE.md)
- [Notebook](notebooks/musica.ipynb)

### Livrables du TP

Les livrables sont conservés localement dans `delivery/` et ne sont pas inclus
dans le dépôt Git. Ils sont facultatifs pour lancer Musica.

Si vous disposez des fichiers originaux de narration et de la vidéo attendus par [le script](scripts/narration.py), vous pouvez régénérer la voix française avec [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) en exécutant `uv run scripts/narration.py` avec FFmpeg installé. Le premier lancement télécharge le modèle. Le script lit le minutage du DOCX, conserve les deux premières secondes du M4A et remplace la piste audio et la vidéo dans `delivery/` sans réencoder les images.

### Assistant documentaire RAG

`POST /assistant` répond aux questions sur les prédictions, MLflow et la dérive
en citant les extraits consultés. La recherche fonctionne hors ligne et la
sélection par un LLM local s’active avec Ollama.
[Configuration et évaluation de l’assistant](docs/RAG.md).

### Entraînement sur des accords réellement joués

Le profil GuitarSet ajoute des prises de guitare acoustique et sépare les
guitaristes entre entraînement, validation et test. Il compare le CNN et la
régression enrichis à une régression entraînée uniquement sur le synthétique.
[Reproduire l’expérience GuitarSet](docs/GUITARSET.md).
