#!/usr/bin/env bash
set -euo pipefail

url=${1%/}
for ((attempt=0; attempt<60; attempt++)); do
  if curl -fsS --max-time 5 "$url/health" |
      jq -e '.model_loaded == true and (.model.version | length > 0)' >/dev/null; then
    for label in E_dim E_maj G_maj G_min; do
      curl -fsS --max-time 90 -F "file=@examples/$label.wav;type=audio/wav" "$url/predict" |
        jq -e --arg expected "$label" '
          if .prediction == $expected and (.model.version | length > 0) and (has("top_k") | not) and (.confidence >= 0 and .confidence <= 1)
          then {prediction, confidence, model, request_id}
          else error("Attendu " + $expected + ", reçu " + (.prediction // "aucune prédiction"))
          end'
    done
    exit 0
  fi
  sleep 2
done
echo "Le service n'a pas chargé de modèle" >&2
exit 1
