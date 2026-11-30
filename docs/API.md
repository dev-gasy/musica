# API de prédiction (FastAPI)

Code : `src/musica/serving/` · Tests : `tests/serving/test_api.py`

## Chargement du modèle
1. **MLflow Model Registry** : `models:/$MUSICA_MODEL_NAME@$MUSICA_MODEL_ALIAS`
   (par défaut `musica-chords@champion`, tracking `sqlite:///mlflow.db`).
   Les labels sont lus dans l'artefact `labels.json` (`{"labels": [...]}`) du run s'il existe,
   sinon les 36 accords `ROOT_{maj,min,dim}`.
2. **Repli local** : `MUSICA_LOCAL_MODEL_PATH` (défaut `models/best_model.keras`,
   ex. copie de `logs/models/<signature>/best_model.keras`).
3. Sans modèle, l'API démarre en mode `degraded` : `/health` le signale et `/predict` répond 503.

La version utilisée est exposée par `/health`, `/model` et dans chaque réponse de `/predict`.

## Endpoints
| Méthode | Chemin | Description |
|---|---|---|
| GET | `/health` | `status` (`ok`/`degraded`), `model_loaded`, infos modèle |
| GET | `/model` | `name`, `version`, `source` (`registry`/`local`), `n_labels` |
| POST | `/predict?top_k=N` | multipart `file` = extrait `.wav` → accord prédit + top-k |
| GET | `/docs` | Swagger UI |
| GET | `/metrics` | Métriques Prometheus |

Chaque réponse porte un en-tête `X-Request-ID` (repris de la requête s'il est fourni).

Exemple de réponse `/predict` :
```json
{"prediction": "C_maj", "confidence": 0.91,
 "top_k": [{"label": "C_maj", "probability": 0.91}, {"label": "A_min", "probability": 0.05}],
 "model": {"name": "musica-chords", "version": "3", "source": "registry", "n_labels": 36},
 "request_id": "4f1c..."}
```

## Validation et erreurs
Format d'erreur : `{"error": "<code>", "detail": "...", "request_id": "..."}`

| Code | `error` | Cas |
|---|---|---|
| 400 | `bad_request` | fichier vide |
| 413 | `payload_too_large` | > `MUSICA_MAX_UPLOAD_BYTES` (5 Mo) |
| 415 | `unsupported_media_type` | extension ≠ `.wav` ou content-type non audio |
| 422 | `invalid_input` / validation FastAPI | WAV illisible, champ `file` absent, `top_k` hors [1, 36] |
| 500 | `internal_error` | échec d'inférence, sortie incohérente |
| 503 | `model_unavailable` | aucun modèle chargé |

## Lancer en local
```bash
uv sync --extra serving --extra dev
```
```bash
uv run uvicorn musica.serving.app:get_app --factory --port 8000
```
```bash
curl -F "file=@examples/G_maj.wav;type=audio/wav" "http://localhost:8000/predict?top_k=3"
```

## Docker Compose
```bash
cp .env.example .env
```
```bash
docker compose up --build api
```
Le conteneur monte `./models` et `./reports/drift` en lecture seule. Pour utiliser le registre, renseignez dans `.env` une URI MLflow joignable depuis le conteneur. Si le serveur MLflow local écoute sur le port 5000, utilisez `http://host.docker.internal:5000`. Le healthcheck vérifie qu’un modèle est chargé.

## Tests
```bash
uv run --extra serving --extra dev pytest tests/serving -q
```
Le modèle et l'extraction de features sont mockés (injection via `create_app(model_factory=..., feature_fn=...)`).

## Assistant documentaire

`POST /assistant` reçoit un objet JSON avec le champ `question` et renvoie
`answer`, `sources` et `mode`. En mode `retrieval`, `sources[].excerpt` contient les résultats de recherche.
En mode `rag`, `answer` restitue les extraits sélectionnés.
[Configuration, contrôles et évaluation](RAG.md).
