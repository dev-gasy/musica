# TP — Projet intégrateur MLOps : exigences

Solution d'IA (ML, DL ou LLM) fonctionnelle, reproductible, automatisée, traçable et observable, sur données publiques réelles. Sujet réalisable en 4 semaines, validé par l'enseignant. Individuel ou équipe de 2 à 4.

## Démonstration en direct (attendu final)

1. Pipeline reproductible de la donnée brute au modèle enregistré (une commande ou un déclenchement CI).
2. Modèle servi par une API/application conteneurisée, déployée automatiquement après `git push` sur la branche principale.
3. Dashboard de surveillance (métriques techniques + ML) et rapport de dérive des données.
4. Procédure de réentraînement et de rollback vers une version antérieure du modèle.

## Sources de données

Au moins une source réelle. Pour chaque source, documenter :

1. Nom et organisme propriétaire
2. Description et objectif des données
3. URL / documentation / endpoint
4. Format, structure, nb d'enregistrements et de variables
5. Fréquence de mise à jour, modalités d'accès
6. Licence et conditions d'utilisation
7. Limites, biais, qualité, contraintes
8. Justification du choix

Données synthétiques autorisées en complément (ex. simuler une dérive), pas en remplacement sans justification. Respect de la confidentialité.

## Fonctionnalités obligatoires

### Extraction
- Connexion à une ou plusieurs sources (API, fichiers, BD).
- Gestion des erreurs, exceptions, tentatives de reconnexion.
- Stockage des données brutes, journalisation et traçabilité.

### Préparation
- Nettoyage, valeurs manquantes, valeurs aberrantes.
- Encodage catégoriel, normalisation/standardisation.
- Feature engineering, validation des types et contraintes.
- Split Train/Validation/Test, prévention du data leakage.

### Entraînement
- Au moins **deux modèles** comparés, choix justifié.

### Évaluation
- Métriques adaptées au type de problème, justifiées.
- Comparaison, analyse des erreurs, vérification du surapprentissage, sélection.
- Documenter limites, biais, conditions d'utilisation.

### MLflow
- Tracking : paramètres, métriques, artefacts, modèles.
- Comparaison et traçabilité des expériences.
- Model Registry avec version retenue identifiée.
- Si possible : PostgreSQL (backend store), MinIO/Azure Blob (artifact store).

### Versionnage
- Dépôt GitHub/Azure Repos, branches, commits réguliers, PR si pertinent.
- Versionner code, configs, modèles ; DVC (ou équivalent) pour les données si pertinent.

### Tests
- Tester extraction, préparation, transformations, entraînement, prédiction.
- Tester endpoints API, entrées invalides, cas d'erreur.
- Pytest/unittest, couverture Coverage.py, intégrés au CI/CD.

### CI/CD
- Déclenchement sur push / PR.
- Installation des dépendances, qualité du code (lint).
- Tests + couverture.
- Build de l'image Docker.
- Vérification du service et déploiement dans un environnement de test.

### Déploiement
- API REST (FastAPI/Flask) ou interface équivalente.
- Endpoint de prédiction avec validation des entrées et gestion d'erreurs.
- Version du modèle utilisée identifiée.
- Déploiement documenté et reproductible.

### Logging
- Tracer démarrage/arrêt, extractions, erreurs, entraînements, évaluations, prédictions, événements de monitoring et de dérive.
- Champs : date, niveau, composant, événement, contexte.
- Jamais de secrets ni de données sensibles inutiles.

### Monitoring et observabilité
- **Technique** : CPU, mémoire, temps de réponse, nb de requêtes, taux d'erreurs, disponibilité.
- **Modèle** : nb de prédictions, distribution entrées/sorties, version du modèle, performances si labels disponibles.
- **Observabilité** : logs centralisés, événements, erreurs, traçabilité et corrélation des requêtes.
- Un dashboard des principaux indicateurs techniques et applicatifs.

### Data Drift / Model Drift
Distinguer data drift, concept drift et model performance drift.
1. Définir un jeu de référence.
2. Collecter ou préparer un jeu récent.
3. Comparer les distributions, identifier les variables ayant dérivé.
4. Définir un seuil d'alerte, produire un rapport.
5. Visualiser et documenter les mesures correctives.

**Simulation contrôlée de dérive obligatoire.**

## Contraintes techniques
- Python >= 3.12.
- Infrastructure libre (local, Docker Compose, VM, cloud) ; privilégier le gratuit.
- Pas de secrets, clés, mots de passe ni gros fichiers de données dans Git.

## Livrables

### 1. Présentation (~12–15 diapositives)
Domaine et problématique · besoin métier et objectifs · sources de données · architecture et flux · extraction, préparation, qualité · modèles et démarche · comparaison et modèle retenu · MLflow et versionnage · tests et CI/CD · déploiement et API · monitoring, observabilité, logs · data drift · démo, limites, perspectives.
Avec diagrammes, graphiques, tableaux et captures réelles.

### 2. Rapport technique Word
Introduction et objectifs · sources (licences, formats, volumes, limites) · EDA et qualité · architecture · extraction, préparation, feature engineering · modèles, entraînement, optimisation · évaluation, erreurs, limites · MLflow, registry, versionnage · tests, qualité, CI/CD · déploiement, API, utilisation · monitoring, logs, observabilité · data drift (simulation, détection, résultats) · conclusion · installation, configuration, exécution.

### 3. Code source
Dépôt GitHub/Azure DevOps contenant code, configs, tests, scripts, pipeline CI/CD, documentation et références des données. Structure indicative adaptable (`data/`, `notebooks/`, `src/`, `tests/`, `configs/`, `monitoring/`, `reports/`, `.github/workflows/`, `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.env.example`, `.gitignore`, `README.md`).

### 4. Démonstration fonctionnelle
1. Extraction/chargement des données
2. Pipeline de préparation
3. Entraînement et évaluation
4. Expériences et modèle dans MLflow
5. Tests et pipeline CI/CD
6. Utilisation de l'API/application
7. Logs et dashboards
8. Simulation et détection d'un data drift

## Facultatif
Extension LLM / RAG / IA agentique : bonus jusqu'à 5 points, ne compense aucune exigence obligatoire. Si réalisée : 1–2 diapositives et une section dédiée au rapport.
