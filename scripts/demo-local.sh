#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f configs/mlflow.env ]]; then
  (umask 077
   set -C
   sed -e "s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=$(openssl rand -hex 20)/" \
       -e "s/^AWS_SECRET_ACCESS_KEY=.*/AWS_SECRET_ACCESS_KEY=$(openssl rand -hex 20)/" \
       configs/mlflow.env.example > configs/mlflow.env)
fi
stack=(docker compose --env-file configs/mlflow.env -f docker-compose.yml -f docker-compose.mlflow.yml -f docker-compose.demo.yml)
monitor=(docker compose -f docker-compose.monitoring.yml -f docker-compose.demo-monitoring.yml)
export MLFLOW_PORT=5001 API_PORT=8000 MLFLOW_TRACKING_URI=http://mlflow:5000
export MUSICA_LOCAL_MODEL_PATH=/app/deployment/musica-chords-v1.keras
case "${1:-start}" in
  stop)
    "${stack[@]}" stop
    "${monitor[@]}" stop
    exit ;;
  start) ;;
  *) echo "Usage: bash scripts/demo-local.sh [start|stop]" >&2; exit 2 ;;
esac

wait_for() {
  for ((i=0; i<90; i++)); do
    if curl -fs --max-time 3 "$1" | grep -q "$2"; then return; fi
    sleep 2
  done
  echo "Service indisponible : $1. Consultez docker compose logs." >&2
  exit 1
}

"${stack[@]}" up -d mlflow
wait_for http://127.0.0.1:5001/health OK
"${monitor[@]}" up -d
"${stack[@]}" up -d api
wait_for http://127.0.0.1:8000/health '"model_loaded":true'
for scenario in none combined; do
  if ! compgen -G "reports/drift/drift_${scenario}_*.html" >/dev/null; then
    if ! compgen -G 'audio/chords/clean/*/*.wav' >/dev/null; then
      uv run --locked --inexact --extra drift musica setup-env
    fi
    uv run --locked --inexact --extra drift musica drift --scenario "$scenario" --samples 30
  fi
done

"${stack[@]}" up -d web evidently
wait_for http://127.0.0.1:8019/ 'drift_none_'
wait_for http://127.0.0.1:8019/ 'drift_combined_'
wait_for http://127.0.0.1:8018/ Musica
wait_for http://127.0.0.1:3000/api/health database
wait_for http://127.0.0.1:3100/ready ready
wait_for http://127.0.0.1:9093/-/ready "OK"
wait_for 'http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22musica-api%22%7D' ',"1"'
echo 'Démo Musica → http://127.0.0.1:8018/'
echo 'Rapports Evidently → http://127.0.0.1:8019/'
