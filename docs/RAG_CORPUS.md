# Sources de l’assistant Musica

## Prédiction et confiance

L’API Musica reçoit un WAV via `POST /predict` et renvoie l’accord prédit, les autres candidats classés, leur score de confiance et la version du modèle. La confiance est une probabilité estimée par le modèle. Elle peut être élevée sur une prédiction erronée et ne garantit pas l’exactitude.

## Classes d’accords et limites

Musica reconnaît 36 triades isolées, soit douze fondamentales et trois qualités : majeur, mineur et diminué. Les accords de septième et les extraits contenant plusieurs accords sont hors du périmètre validé. Une confusion entre deux triades peut se produire lorsqu’elles partagent des notes.

## MLflow et rollback

L’alias `champion` dans MLflow désigne la version à servir. Pour un rollback vers la version précédente, exécuter `uv run --no-sync musica-mlops rollback`, redémarrer l’API, puis contrôler `GET /model` et refaire une prédiction WAV.

## Dérive des entrées

Le data drift désigne un changement de distribution des entrées. Musica compare 19 caractéristiques audio avec un test de Kolmogorov–Smirnov. Le seuil par variable est p < 0,05 et le seuil d’alerte du jeu est de 30 % de variables signalées par défaut.

## Dérive de performance et dérive de concept

La dérive de performance correspond à une baisse de la qualité du modèle, mesurée avec des étiquettes. La dérive de concept concerne le changement du lien entre les entrées et leurs étiquettes. Musica simule ce dernier cas en transposant l’audio tout en gardant les étiquettes d’origine.

## Données et jeu de test

Les prises réelles du projet sont réservées au jeu de test. Les accords synthétiques et leurs variantes fournissent le volume d’entraînement. Les bruits d’augmentation proviennent de clips publics ESC-10 et les variantes d’une même prise restent dans le même split.

## Métriques et journaux

Prometheus collecte `GET /metrics` pour suivre les requêtes et les prédictions. Dans Loki, le champ `request_id` lie les événements de prédiction et les journaux HTTP. Grafana affiche les métriques techniques et les métriques du modèle.
