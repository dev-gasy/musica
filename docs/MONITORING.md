# Monitoring, logs et observabilité

Couvre les sections *Logging* et *Monitoring et observabilité* de `docs/assignment/brief.md`.

## Vue d'ensemble

```
API FastAPI ──/metrics──► Prometheus ──► Grafana (dashboards Technique + Modèle)
   │                          │
   │ logs JSON (stdout/fichier)└──► Alertmanager (règles monitoring/prometheus/alerts.yml)
   ▼
Promtail ──► Loki ──► Grafana (Explore / panneaux logs)
```

| Fichier | Rôle |
|---|---|
| `src/musica/observability/logging.py` | Logs JSON structurés, request id, masquage des secrets |
| `src/musica/observability/metrics.py` | Métriques Prometheus, `instrument(app)`, `record_prediction`, `set_model_info` |
| `docker/compose/monitoring.yml` | Stack Prometheus, Alertmanager, Loki, Promtail, Grafana |
| `monitoring/prometheus/` | Scrape config + règles d'alerte |
| `monitoring/grafana/` | Datasources et dashboards provisionnés |
| `monitoring/loki/`, `monitoring/promtail/` | Logs centralisés |

## Logging structuré

Chaque ligne est un objet JSON :

```json
{"timestamp": "2026-11-29T10:00:00+00:00", "level": "INFO", "service": "musica",
 "component": "model", "event": "prediction", "message": "prediction",
 "request_id": "4f2c…", "context": {"label": "C:maj", "confidence": 0.91, "model_version": "3"}}
```

```python
from musica.observability import configure_json_logging, log_event

configure_json_logging(
    "INFO"
)  # stdout ; passer stream=open("logs/musica.log", "a") pour un fichier
log_event("training", "train_started", epochs=30)
log_event("drift", "drift_detected", level=30, feature="rms", score=0.31)
```

Événements recommandés : `startup`, `shutdown`, `extraction_started/finished`, `train_started/finished`,
`evaluation`, `prediction`, `http_request`, `request_error`, `model_loaded`, `drift_detected`.

**Secrets** : toute clé contenant `password`, `secret`, `token`, `api_key`, `authorization`, `cookie`,
`credential`, `private_key` est remplacée par `***` (récursivement). Ne pas logguer l'audio brut.

**Corrélation** : le middleware lit `X-Request-ID` (ou en génère un), l'attache à tous les logs émis
pendant la requête et le renvoie dans la réponse. Dans Grafana/Loki : `{job="musica"} |= "<request_id>"`.

## Métriques

L’API conteneurisée expose directement `/metrics`. Après une prédiction, la réponse et les logs partagent le même `request_id`.

| Métrique | Type | Usage |
|---|---|---|
| `musica_http_requests_total{method,route,status}` | Counter | nb de requêtes, taux d'erreurs |
| `musica_http_request_duration_seconds` | Histogram | temps de réponse (p50/p95/p99) |
| `musica_http_errors_total{route,kind}` | Counter | exceptions et 5xx |
| `musica_http_requests_in_progress` | Gauge | charge instantanée |
| `process_cpu_seconds_total`, `process_resident_memory_bytes` | — | CPU, mémoire |
| `up{job="musica-api"}` | — | disponibilité |
| `musica_predictions_total{model_version,label}` | Counter | nb de prédictions, distribution des sorties |
| `musica_prediction_confidence` | Histogram | distribution de la confiance |
| `musica_input_audio_duration_seconds`, `musica_input_audio_rms`, `musica_input_feature_mean{feature}` | Histogram | distribution des entrées |
| `musica_model_info{name,version,stage}`, `musica_model_loaded` | Info/Gauge | version du modèle servie |
| `musica_model_accuracy{model_version}` | Gauge | accuracy du jeu de test labellisé issue du run MLflow du modèle servi |
| `musica_drift_score{feature}` | Gauge | statistique KS du dernier rapport JSON. L’alerte reprend la décision du rapport. |

Les routes sont étiquetées par leur gabarit (`/items/{id}`) pour éviter l'explosion de cardinalité.

## Lancer la stack

```bash
docker compose --project-directory . -f docker/compose/monitoring.yml up -d
```

- Grafana : http://localhost:3000 (dossier *musica* : dashboards **Technique** et **Modèle**)
- Prometheus : http://localhost:9090 (Status → Targets, Alerts)
- Alertmanager : http://localhost:9093
- Loki : via Grafana → Explore → datasource Loki

Mot de passe Grafana : variable `GF_ADMIN_PASSWORD` (défaut `admin`, usage local uniquement ; à définir dans `.env`, jamais commité).

Prometheus collecte `host.docker.internal:8000`. Démarrez l’API sur le port hôte 8000. Le Compose API monte `reports/drift` en lecture seule et ajoute le label `logging=promtail` pour la collecte des journaux JSON par Loki.

## Alertes

| Alerte | Condition |
|---|---|
| `MusicaApiDown` | aucune cible API joignable pendant 1 min |
| `MusicaHighErrorRate` | 5xx > 5 % sur 5 min |
| `MusicaHighLatencyP95` | p95 > 1 s |
| `MusicaHighMemory` | RSS > 2 Go |
| `MusicaNoModelLoaded` | aucun modèle chargé |
| `MusicaLowConfidence` | confiance moyenne < 0.5 sur 30 min (signal de dérive) |
| `MusicaDataDrift` | `musica_drift_score` > 0.2 |
| `MusicaAccuracyDrop` | accuracy feedback < 0.7 |

## Tests

```bash
uv run --extra dev --extra monitoring pytest tests/observability -q
```

Vérifier les configs :

```bash
docker run --rm -v "$PWD/monitoring/prometheus:/p" --entrypoint promtool prom/prometheus:v2.55.1 check config /p/prometheus.yml
```

(`check config` charge aussi `alerts.yml` si on monte le fichier au même chemin ; sinon `promtool check rules /p/alerts.yml`.)
