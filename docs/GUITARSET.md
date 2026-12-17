# Entraînement avec GuitarSet

Le profil enrichi conserve les 36 sorties de Musica. Il ajoute 898 extraits réellement joués provenant de [GuitarSet 1.1.0](https://zenodo.org/records/3371780), avec leur provenance et les limites temporelles dans un manifeste.

## Reproduire l’expérience

```bash
uv sync --locked --extra dev
python tasks.py fetch-guitarset
MLFLOW_EXPERIMENT_NAME=musica-guitarset-v1 uv run --no-sync musica-mlops \
  --config configs/guitarset.toml --model-name musica-chords-guitarset \
  pipeline --models logreg-synthetic logreg cnn --no-promote
```

Le téléchargement représente environ 696 Mo. Le profil standard reste utilisable hors ligne avec les données déjà présentes dans le dépôt. Le profil GuitarSet attend les archives dans `data/raw/guitarset/` et extrait les clips dans `audio/chords/guitarset/`. Il consigne le manifeste et la version des archives dans MLflow.

## Protocole

| Jeu | Guitaristes | Clips GuitarSet | Autres clips |
|---|---|---:|---:|
| Entraînement | 00, 01, 02 et 03 | 676 | 3 888 synthétiques |
| Validation | 04 | 96 | 0 |
| Test | 05 | 126 | 36 prises Musica |

Le pipeline utilise la couche d’accords joués des accompagnements. Il prend une fenêtre centrée d’au plus 1,5 s par intervalle, ménage une marge d’environ 40 ms de chaque côté et écarte les fenêtres de moins de 350 ms. Il accepte les triades majeures, mineures et diminuées, y compris les renversements dont la basse fait partie de la triade. Il écarte les accords étendus et les agrégats hors vocabulaire. Les 898 segments retenus contiennent uniquement des accords majeurs ou mineurs.

Les deux modèles enrichis donnent le même poids total aux clips GuitarSet et aux clips synthétiques. La transposition est appliquée uniquement à l’entraînement. La régression synthétique sert de témoin sur les mêmes jeux de validation et de test. Les deux régressions partagent la même représentation et les mêmes hyperparamètres. Le CNN utilise un maximum de huit époques dans ce profil.

La sélection s’appuie sur le F1 macro des classes présentes en validation GuitarSet. Les partitions ont 19 classes en validation et 20 au test GuitarSet. Les prédictions restent ouvertes aux 36 classes. Les métriques GuitarSet et celles des 36 prises Musica sont journalisées séparément pour éviter qu’un score agrégé masque les difficultés. Le registre consacré à l’expérience évite de comparer directement les scores à ceux de l’ancien champion mesurés sur un autre jeu.

## Résultats locaux

| Entraînement | F1 macro validation GuitarSet | F1 macro test GuitarSet | Accords corrects au test GuitarSet |
|---|---:|---:|---:|
| Régression logistique synthétique | 84,03 % | 85,04 % | 109/126 (86,51 %) |
| Régression logistique enrichie | **92,82 %** | 83,77 % | 111/126 (88,10 %) |
| CNN enrichi | 89,60 % | **91,50 %** | **118/126 (93,65 %)** |

La régression enrichie est retenue par le protocole de sélection. Sa validation l’emporte, mais au test elle gagne deux prédictions correctes et perd 1,27 point de F1 macro face à la référence synthétique. Le CNN gagne neuf prédictions correctes sur le même guitariste de test et 6,46 points de F1 macro. Keras a restauré ses poids de la quatrième époque, qui obtenait la meilleure perte en validation. Le classement différent en validation et en test limite la conclusion à ces deux guitaristes.

L’expérience `musica-guitarset-v1` contient le détail des trois candidats et les manifestes. La régression retenue est enregistrée en version 1 de `musica-chords-guitarset`. Le déploiement du champion Musica reste indépendant de cette expérience.
