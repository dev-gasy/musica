# CI/CD — musica

Pipeline GitHub Actions : `.github/workflows/ci.yml`.

## Déclenchement
- `push` sur toutes les branches, `pull_request`, `workflow_dispatch` (manuel).
- Un run en cours est annulé si un nouveau commit arrive sur la même ref.

## Jobs

| Job | Rôle | Condition |
|---|---|---|
| `lint` | `uv sync --locked --extra dev --extra serving --extra monitoring --extra drift` puis `ruff check` + `ruff format --check` | toujours |
| `test` | `coverage run -m pytest`, rapports JUnit + XML (artefact `test-reports`), **quality gate** `coverage report` (échoue sous `fail_under`) | toujours |
| `docker` | build de l'image depuis `Dockerfile` (racine), **smoke test** avec modèle de test, prédiction WAV et collecte de métriques, push GHCR (`ghcr.io/<owner>/musica-api:<sha>` et `:latest`) | après `lint` + `test` ; push GHCR seulement sur `main` |
| `deploy-test` | déploiement dans l'environnement GitHub `test` | push sur `main` uniquement |

## Quality gate
Configurée dans `pyproject.toml` :
- `[tool.ruff]` / `[tool.ruff.lint]` : règles E, F, W, I (imports), B (bugbear), UP (pyupgrade).
- `[tool.coverage.run]` : source `src/musica`, couverture des branches.
- `[tool.coverage.report]` : `fail_under = 70` — ajuster si besoin.

## Déploiement en environnement de test
Le job `deploy-test` utilise l'environnement GitHub **`test`** (Settings → Environments) :
- **Secret `DEPLOY_WEBHOOK_URL`** (optionnel) : URL appelée en POST avec `{"image": "ghcr.io/...:<sha>"}`. Compatible avec Render (deploy hook), Azure Web App / Container Apps (webhook), Railway, ou un petit agent sur une VM (`docker pull && docker run`).
- **Variable `TEST_ENV_URL`** : URL à configurer avec le webhook. Le job vérifie le chargement du modèle et envoie un WAV à `/predict`. Configurez aussi l’hôte distant avec un registre MLflow et un champion accessibles depuis le conteneur.
- Sans webhook : repli sur un environnement de test **éphémère** sur le runner (pull de l'image GHCR, `docker run`, contrôle de l’état et prédiction avec un modèle de test) — preuve que l'image publiée est déployable.

L’image écoute sur le port **8000**. Le test exige `model_loaded: true` dans `GET /health` avant l’envoi du WAV.

## Vérification locale
```bash
uv lock
```
```bash
uv sync --locked --extra dev --extra serving --extra monitoring --extra drift
```
```bash
uv run ruff check . && uv run ruff format --check .
```
```bash
uv run coverage run -m pytest && uv run coverage report
```
```bash
docker build -t musica-api:ci .
docker run -d --rm --name musica-smoke -p 8000:8000 \
  -v "$PWD/.github/scripts/start-smoke-api.sh:/smoke.sh:ro" \
  --entrypoint /bin/sh musica-api:ci /smoke.sh
bash .github/scripts/check-api.sh http://localhost:8000
docker stop musica-smoke
```
Optionnel : simuler le workflow avec [`act`](https://github.com/nektos/act) : `act push -j lint`.

## Démo (point 2 / 5 du TP)
1. `git push` sur `main` → onglet **Actions** : lint → tests/couverture → build + smoke test → push GHCR → `deploy-test`.
2. Montrer l'image dans **Packages** et l'environnement `test` (URL) dans la page du dépôt.
3. Pour une PR, seuls lint/tests/build/smoke tournent (pas de déploiement).
