# CI/CD — musica

Pipeline GitHub Actions : `.github/workflows/ci.yml`.

## Déclenchement
- `push` sur toutes les branches, `pull_request`, `workflow_dispatch` (manuel).
- Un run en cours est annulé si un nouveau commit arrive sur la même ref.

## Jobs

| Job | Rôle | Condition |
|---|---|---|
| `lint` | `uv sync --extra dev` puis `ruff check` + `ruff format --check` | toujours |
| `test` | `coverage run -m pytest`, rapports JUnit + XML (artefact `test-reports`), **quality gate** `coverage report` (échoue sous `fail_under`) | toujours |
| `docker` | build de l'image depuis `Dockerfile` (racine), **smoke test** `GET /health` sur le port 8000, push GHCR (`ghcr.io/<owner>/musica-api:<sha>` et `:latest`) | après `lint` + `test` ; push GHCR seulement sur `main` |
| `deploy-test` | déploiement dans l'environnement GitHub `test` | push sur `main` uniquement |

## Quality gate
Configurée dans `pyproject.toml` :
- `[tool.ruff]` / `[tool.ruff.lint]` : règles E, F, W, I (imports), B (bugbear), UP (pyupgrade).
- `[tool.coverage.run]` : source `src/musica`, couverture des branches.
- `[tool.coverage.report]` : `fail_under = 70` — ajuster si besoin.

## Déploiement en environnement de test
Le job `deploy-test` utilise l'environnement GitHub **`test`** (Settings → Environments) :
- **Secret `DEPLOY_WEBHOOK_URL`** (optionnel) : URL appelée en POST avec `{"image": "ghcr.io/...:<sha>"}`. Compatible avec Render (deploy hook), Azure Web App / Container Apps (webhook), Railway, ou un petit agent sur une VM (`docker pull && docker run`).
- **Variable `TEST_ENV_URL`** (optionnelle) : URL publique ; le job vérifie `${TEST_ENV_URL}/health` après déploiement.
- Sans webhook : repli sur un environnement de test **éphémère** sur le runner (pull de l'image GHCR, `docker run`, check `/health`) — preuve que l'image publiée est déployable.

Hypothèses à aligner avec le bloc API/Docker : l'image écoute sur le port **8000** et expose `GET /health` (code 200).

## Vérification locale
```bash
uv lock
```
```bash
uv sync --extra dev
```
```bash
uv run ruff check . && uv run ruff format --check .
```
```bash
uv run coverage run -m pytest && uv run coverage report
```
```bash
docker build -t musica-api:ci . && docker run -d --rm --name musica-smoke -p 8000:8000 musica-api:ci && sleep 10 && curl -f http://localhost:8000/health; docker stop musica-smoke
```
Optionnel : simuler le workflow avec [`act`](https://github.com/nektos/act) : `act push -j lint`.

## Démo (point 2 / 5 du TP)
1. `git push` sur `main` → onglet **Actions** : lint → tests/couverture → build + smoke test → push GHCR → `deploy-test`.
2. Montrer l'image dans **Packages** et l'environnement `test` (URL) dans la page du dépôt.
3. Pour une PR, seuls lint/tests/build/smoke tournent (pas de déploiement).
