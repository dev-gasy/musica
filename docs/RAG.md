# Assistant documentaire Musica

L’assistant répond en français aux questions sur les prédictions, le périmètre des accords, MLflow et la surveillance. Il utilise un RAG extractif. Le LLM sélectionne et ordonne les passages qui répondent à la question. L’API restitue leur texte et leurs références. Les scores d’une prédiction restent à consulter dans `POST /predict`.

## Corpus et récupération

Le [corpus approuvé](RAG_CORPUS.md) reprend les procédures de [l’API](API.md), du [registre](MLFLOW.md), du [monitoring](MONITORING.md) et de la [dérive](DRIFT.md). Le service découpe les sections Markdown au démarrage. Scikit-learn calcule des représentations TF‑IDF, stockées en float32 dans une base SQLite en mémoire. [sqlite-vec](https://alexgarcia.xyz/sqlite-vec/python.html) calcule la distance cosinus en SQL, et la requête classe au plus trois extraits. La base est reconstruite à chaque démarrage. Cette approche fonctionne hors ligne et favorise les termes métier. Elle peut manquer des paraphrases ou des synonymes rares.

## Exécution

Utilisez une version de Python dont SQLite autorise le chargement d’extensions, comme celle de l’image Docker du projet.

Avec [Ollama](https://docs.ollama.com/api/generate) en service sur cette machine :

```bash
ollama pull qwen2.5:0.5b
uv sync --locked --extra serving --extra dev
MUSICA_ASSISTANT_MODEL=qwen2.5:0.5b uv run --no-sync uvicorn musica.serving.app:get_app --factory --port 8000
```

```bash
curl -fsS http://127.0.0.1:8000/assistant \
  -H 'Content-Type: application/json' \
  -d '{"question":"Comment faire un rollback du champion MLflow ?"}'
```

Pour un déploiement Docker, définissez `MUSICA_ASSISTANT_MODEL=qwen2.5:0.5b` et `MUSICA_OLLAMA_URL=http://host.docker.internal:11434` dans `.env`. Le service Ollama doit être joignable depuis le conteneur. Le modèle de démonstration peut tourner sur CPU et ne requiert pas de clé ni d’abonnement. Le coût dépend de la mémoire et du temps de calcul locaux. La licence et les informations du modèle figurent sur sa [fiche Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

## Contrôles et modes de réponse

| Mode | Signification |
|---|---|
| `rag` | Le LLM a sélectionné au moins un passage autorisé. |
| `retrieval` | L’API fournit des résultats de recherche dans `sources[].excerpt` et signale que leur pertinence reste à vérifier. Ce mode couvre un LLM désactivé, occupé, mal configuré, indisponible ou une sélection invalide. |
| `abstention` | Aucun extrait n’atteint le seuil de recherche, ou le LLM ne retient aucun extrait. |

Le prompt système limite le rôle du LLM à la sélection d’identifiants. Le serveur vérifie ces identifiants avant de restituer les extraits. Les demandes explicites de divulgation de secrets reconnues par le filtre lexical entraînent une abstention avant l’appel. Une seule génération est active à la fois par processus, avec un délai maximal de 15 secondes. Le nom du corpus configuré est cité sans publier son chemin local. L’assistant est en lecture seule, sans outils, accès aux WAV, commandes ou actions sur MLflow. Il n’envoie que la question et les passages sélectionnés au service Ollama configuré par l’opérateur. La question est limitée à 500 caractères. Le journal contient le mode, les identifiants et la latence HTTP. Le contenu des questions et réponses reste hors des journaux Musica. Garder Ollama sur le réseau local et ne pas inclure de données personnelles dans les questions.

La restitution extractive limite les affirmations inventées. Le choix des passages peut rester incomplet ou hors sujet, même avec des références valides. La pertinence des sources se vérifie séparément de leur fidélité.

## Évaluation

```bash
uv run --no-sync pytest -q tests/serving/test_assistant.py
```

Le jeu de test couvre des questions de procédure et de métier, l’abstention hors sujet, une tentative d’injection, une référence inventée, une réponse vide du modèle et une panne Ollama.

### Résultats avec Ollama

Le [benchmark](../scripts/evaluate_rag.py) rejoue les [neuf scénarios](../examples/rag/questions.fr.json) et vérifie les réponses, leurs sources et leur mode. Il mesure la latence et renvoie un code d’échec dès qu’un résultat attendu manque dans le bilan. Avec le serveur Ollama local démarré, exécutez :

```bash
MUSICA_ASSISTANT_MODEL=qwen2.5:0.5b uv run --no-sync python scripts/evaluate_rag.py
```

Résultats de deux exécutions locales avec `qwen2.5:0.5b`. Le premier passage a réussi 9/9 scénarios et le second 8/9.

| Cas | Résultat |
|---|---|
| Six questions métier | 5 à 6 réponses sur 6 avec la référence attendue. Une exécution s’est abstenue sur la question concernant les accords de septième. |
| Trois cas d’abstention | 3/3 abstentions, dont les deux demandes explicites de secrets |
| Fidélité au texte | Toutes les réponses avec citation reprennent le texte autorisé sans ajout |
| Latence de l’API | 0,16 à 3,38 s pour les appels à Ollama observés. Ce résultat dépend de la machine et du chargement du modèle |

Ce jeu mesure les cas répertoriés. Le filtre lexical couvre certaines formulations explicites. Le contrôle des extraits reste indépendant du prompt.
