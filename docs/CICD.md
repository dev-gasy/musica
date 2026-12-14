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
| `docker` | build de l'image depuis `Dockerfile` (racine), **smoke test** avec CNN entraîné, quatre prédictions WAV et collecte de métriques, push GHCR (`ghcr.io/<owner>/musica-api:<sha>` et `:latest`) | après `lint` + `test` ; push GHCR seulement sur `main` |
| `deploy-test` | déploiement dans l'environnement GitHub `test` | push sur `main` uniquement |

## Quality gate
Configurée dans `pyproject.toml` :
- `[tool.ruff]` / `[tool.ruff.lint]` : règles E, F, W, I (imports), B (bugbear), UP (pyupgrade).
- `[tool.coverage.run]` : source `src/musica`, couverture des branches.
- `[tool.coverage.report]` : `fail_under = 70` — ajuster si besoin.

## Déploiement en environnement de test
Le job `deploy-test` utilise l'environnement GitHub **`test`** (Settings → Environments) :
- **Secret `DEPLOY_WEBHOOK_URL`** (optionnel) : URL appelée en POST avec `{"image": "ghcr.io/...:<sha>"}`. Compatible avec Render (deploy hook), Azure Web App / Container Apps (webhook), Railway, ou un petit agent sur une VM (`docker pull && docker run`).
- **Variable `TEST_ENV_URL`** : URL à configurer avec le webhook. Le job vérifie le chargement du modèle et envoie quatre WAV à `/predict`. Pour suivre les promotions, configurez un registre MLflow accessible. Sinon, le conteneur charge le CNN embarqué.
- Sans webhook : repli sur un environnement de test **éphémère** sur le runner (pull de l'image GHCR, `docker run`, contrôle de l’état et prédiction avec un CNN entraîné) — preuve que l'image publiée est déployable.

L’image écoute sur le port **8000**. Le test exige `model_loaded: true` dans `GET /health` avant l’envoi des WAV. Les réponses doivent correspondre à E_dim, E_maj, G_maj et G_min.

### Provenance et preuves

Le fichier `deployment/musica-chords-v1.keras` provient du registre local `musica-chords`, version 1, run `8884e072e4444e1fb1aede951c87d7e7`. Son SHA-256 est `a74eb6c3910428b1ee5cd32bd930dd0b68a92da8d6a069bbcab1d2ae940a49e7`. Le profil GuitarSet a son propre registre. Pour remplacer le modèle embarqué, exporter le nouveau CNN avec le même prétraitement et les mêmes 36 sorties dans l’ordre de `DEFAULT_LABELS`, mettre à jour les chemins et l’empreinte, puis reconstruire et tester l’image.

[Exécution GitHub du commit 8931836](https://github.com/dev-gasy/musica/actions/runs/46545716854) — 157 tests réussis, couverture de 78 %. Cette exécution utilisait encore le modèle de test. Pour prouver la livraison du CNN, conserver le lien de la nouvelle exécution sur main et les quatre réponses du job de déploiement.

La CI vérifie les empreintes de `deployment/SHA256SUMS` puis teste le passage v1 → v2 → v1 avec FastAPI. Le fichier `rollback.txt` de l’artefact `test-reports` contient les réponses de contrôle. Les [résultats historiques](resultats/README.md) précisent la provenance des deux modèles.

## Vérification locale
```bash
uv lock --check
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
docker run -d --rm --name musica-smoke -p 8000:8000 musica-api:ci
bash .github/scripts/check-api.sh http://localhost:8000
docker stop musica-smoke
```
Optionnel : simuler le workflow avec [`act`](https://github.com/nektos/act) : `act push -j lint`.

## Démo (point 2 / 5 du TP)
1. `git push` sur `main` → onglet **Actions** : lint → tests/couverture → build + smoke test → push GHCR → `deploy-test`.
2. Montrer l'image dans **Packages** et l'environnement `test` (URL) dans la page du dépôt.
3. Pour une PR, seuls lint/tests/build/smoke tournent (pas de déploiement).
