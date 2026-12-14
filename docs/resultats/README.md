# Résultats des expériences MLflow

Ces exports conservent les scores et les matrices de confusion du projet. Les lignes représentent les accords attendus et les colonnes les prédictions. Le modèle est sélectionné sur le F1 macro de validation, avant lecture du test.

| Expérience | Candidat | F1 validation | F1 test | Matrice |
|---|---|---:|---:|---|
| [Musica v1](musica-v1.json) | CNN livré | 99,13 % | 99,13 % | [8884e072](8884e072.csv) |
| Musica v1 | Régression | 92,88 % | 93,40 % | [50ce79c8](50ce79c8.csv) |
| [GuitarSet](guitarset.json) | CNN enrichi | 89,60 % | 91,50 % | [e82a1a38](e82a1a38.csv) |
| GuitarSet | Régression enrichie | 92,82 % | 83,77 % | [d6b61447](d6b61447.csv) |

## Lire les scores

- Le premier essai du rapport limite le CNN à une époque et utilise 36 prises de test. Ce protocole court sélectionne la régression. Il est distinct du run de livraison.
- Le run parent Musica bb263fc63ea04ad49e3bc41cf0b4026e comporte 2 772 fichiers d’apprentissage, 576 de validation et 576 de test. Les cinq erreurs du CNN incluent deux B Dim classés A# Maj. Le CNN a été enregistré sous musica-chords v1.
- Le run parent GuitarSet 68867fb8a4334a9a95207dc59b2f7c57 utilise les métriques val_guitarset_f1_macro et test_guitarset_f1_macro. Les matrices incluent les 126 extraits GuitarSet et les 36 prises locales toutes réussies. Soustraire une observation par case diagonale pour isoler GuitarSet. Voir le [protocole](../GUITARSET.md).
- Les identifiants des matrices correspondent aux huit premiers caractères des runs enfants. Les fichiers JSON proviennent de comparison.json et les matrices de evaluation/confusion_matrix.csv. Les exports historiques ne permettent pas de reconstituer à eux seuls les partitions exactes du premier CNN.

## Vérifier les deux fichiers livrés

Le CNN vient du run 8884e072e4444e1fb1aede951c87d7e7 et la régression du run 50ce79c8e9604ac6aa4b82a9c1f83c9c. La régression sert uniquement à la démonstration du retour arrière. Depuis la racine, exécuter `shasum -a 256 -c deployment/SHA256SUMS` ou `sha256sum --check deployment/SHA256SUMS` sous Linux.
