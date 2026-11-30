#!/usr/bin/env bash
set -euo pipefail

url=${1%/}
for ((attempt=0; attempt<60; attempt++)); do
  if curl -fsS --max-time 5 "$url/health" |
      jq -e '.model_loaded == true and (.model.version | length > 0)' >/dev/null; then
    curl -fsS --max-time 90 -F 'file=@examples/G_maj.wav;type=audio/wav' "$url/predict" |
      jq -e '(.prediction == "G_maj") and (.model.version | length > 0) and (.top_k | length > 0)'
    exit
  fi
  sleep 2
done
echo "Le service n'a pas chargé de modèle" >&2
exit 1
