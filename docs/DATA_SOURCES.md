# Sources de données

Ce document décrit chaque source utilisée par Musica selon les 8 points exigés
par le TP. Le code d'extraction est dans `src/musica/data/` (`sources.py`,
`extraction.py`), la préparation dans `validation.py` et `splitting.py`.

Synthèse :

| Source | Type | Rôle |
|---|---|---|
| S1. Prises enregistrées (`assets/recorded`) | Réelle | Évaluation en conditions réelles, référence de dérive |
| S2. Bruits ESC-50 (sous-ensemble ESC-10) | Réelle (API HTTP GitHub) | Augmentation « bruit de fond » |
| S3. SoundFont FluidR3_GM | Réelle (instruments échantillonnés) | Timbres pour le rendu des accords |
| S4. Accords synthétiques (MIDI → WAV) | Synthétique | Volume d'entraînement, classes équilibrées |
| S5. Variantes augmentées (bruit, réalisme, transposition) | Synthétique dérivée | Robustesse, simulation contrôlée de dérive |

---

## S1. Prises d'accords enregistrées

1. **Nom / propriétaire** : prises `*_take001.wav`, enregistrées par l'auteur du projet (propriétaire : l'équipe projet).
2. **Description / objectif** : un enregistrement réel par accord (12 fondamentales × maj/min/dim = 36 classes). Sert de jeu de test « monde réel » et de jeu de référence pour la détection de dérive.
3. **URL / accès** : dépôt Git, `assets/recorded/` ; ingestion via `musica.data.sources.run_extraction` → `data/raw/recorded_takes/`.
4. **Format / volume** : WAV PCM, ~1 Mo chacun, 36 fichiers ; variables dérivées : `root_note`, `quality`, `label`, `sample_rate`, `channels`, `duration`, `rms`, `peak`, `clip_ratio`.
5. **Fréquence / accès** : statique, mis à jour manuellement lors de nouvelles sessions d'enregistrement ; lecture fichier locale.
6. **Licence** : propriété de l'équipe projet, usage pédagogique ; aucune donnée personnelle (pas de voix).
7. **Limites / biais** : une seule prise par classe, un seul instrument, une seule pièce et un seul micro → faible variance, risque de surestimation ; ne doit jamais être utilisé pour l'entraînement *et* le test (option `recorded_test_only=True`).
8. **Justification** : seule source qui reflète les conditions réelles d'usage ; indispensable pour mesurer l'écart synthétique → réel.

## S2. Bruits d'environnement ESC-50 (ESC-10)

1. **Nom / propriétaire** : ESC-50 Dataset for Environmental Sound Classification, Karol J. Piczak (clips issus de Freesound.org).
2. **Description / objectif** : clips de 5 s de sons environnementaux (pluie, vagues, tic-tac d'horloge) mélangés aux accords à SNR contrôlé.
3. **URL** : https://github.com/karolpiczak/ESC-50 ; fichiers via `https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/<clip>.wav` (liste dans `musica.augmentation.noise.DEFAULT_INTERNET_NOISES`).
4. **Format / volume** : WAV mono 44,1 kHz, 5 s ; jeu complet 2 000 clips / 50 classes, 3 clips utilisés ici.
5. **Fréquence / accès** : jeu figé (pas de mise à jour) ; accès HTTP public sans authentification. Les trois fichiers sourcés sont aussi fournis dans le dépôt pour une ingestion hors ligne. Le téléchargement de secours applique timeout, 3 tentatives avec backoff exponentiel sur erreurs réseau/5xx/429, aucune relance sur 4xx, et journalise chaque tentative.
6. **Licence** : [ESC-10 sous CC BY 3.0](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) (clips d'origine CC0/CC BY) ; attribution conservée dans `NoiseSource.attribution`.
7. **Limites / biais** : peu de types de bruit, enregistrements amateurs hétérogènes ; ne couvre pas le bruit de foule, la réverbération de salle ou la compression.
8. **Justification** : jeu de référence académique, licence ouverte, téléchargeable de façon reproductible.

## S3. SoundFont FluidR3_GM

1. **Nom / propriétaire** : FluidR3_GM.sf2, Frank Wen (distribuée par les projets FluidSynth / Debian, miroir Musical Artifacts).
2. **Description / objectif** : banque d'instruments échantillonnés General MIDI pour rendre des accords réalistes.
3. **URL** : https://musical-artifacts.com/artifacts/738 ; stockée localement dans `assets/soundfonts/` (non versionnée).
4. **Format / volume** : SF2, ~140 Mo, 128 programmes GM.
5. **Fréquence / accès** : figée ; téléchargement manuel ou par `musica setup-env`.
6. **Licence** : [MIT pour la banque FluidR3_GM](https://metadata.ftp-master.debian.org/changelogs/main/f/fluid-soundfont/fluid-soundfont_3.1-5.3_copyright).
7. **Limites / biais** : timbres « General MIDI » plus propres qu'un instrument réel ; dépendance optionnelle (repli PrettyMIDI).
8. **Justification** : licence permissive, qualité suffisante, standard de fait.

## S4. Accords synthétiques (MIDI → WAV)

1. **Nom / propriétaire** : générés par Musica (`musica.audio.chords`).
2. **Description / objectif** : accords maj/min/dim sur 12 fondamentales, plusieurs instruments, renversements et vélocités.
3. **Accès** : `uv run musica setup-env` → `audio/chords/clean/`.
4. **Format / volume** : WAV PCM 16 bits ; volume paramétrable (`configs` / `MusicaConfig`), classes équilibrées par construction.
5. **Fréquence** : régénéré à la demande, déterministe (graine `seed`).
6. **Licence** : produit du projet.
7. **Limites / biais** : distribution « idéale » (accordage parfait, pas de bruit) → écart au réel ; d'où S1 pour l'évaluation.
8. **Justification** : il n'existe pas de jeu ouvert d'accords isolés, étiquetés et équilibrés de cette taille ; la synthèse fournit le volume nécessaire **en complément** des données réelles S1–S3, pas en remplacement. Aucune donnée personnelle.

## S5. Variantes augmentées (synthétique dérivée)

1. **Propriétaire** : générées par Musica (`musica.augmentation`).
2. **Description** : bruit (S2 à SNR contrôlé), réalisme (EQ, réverbération, désaccord), transposition.
3. **Accès** : `audio/chords/{noisy,realistic}/`.
4. **Format** : WAV ; noms dérivés du clip d'origine (`_noise-…`, `_real_vNNN`, `…_from_<origine>`).
5. **Fréquence** : à la demande, déterministe.
6. **Licence** : dérivée de S2/S4 (attribution ESC-50 conservée).
7. **Limites** : corrélées à leur clip d'origine → **risque de fuite** si une variante et son original tombent dans des splits différents.
8. **Justification** : robustesse du modèle et **simulation contrôlée de dérive** (augmenter le SNR/réverbération sur le jeu « récent »).

---

## Traçabilité et préparation

- **Stockage brut** : `data/raw/<source>/` (ignoré par Git) ; chaque fichier ingéré ou chaque échec ajoute une ligne à `data/raw/ingestion_log.jsonl` (source, origine, sha256, taille, statut, tentatives, horodatage UTC, erreur).
- **Nettoyage** : fichiers illisibles et étiquettes inconnues = valeurs manquantes (supprimés) ; doublons supprimés ; aberrants supprimés (durée hors [0,25 ; 30] s, silence RMS < 1e-4, saturation > 1 % d'échantillons) ; chaque suppression est journalisée.
- **Validation** : schéma Pandera strict (`catalog_schema`) : types, fondamentales/qualités autorisées, format du label et cohérence `label = root_note_quality`, plages de valeurs, unicité des chemins.
- **Split sans fuite** : `group_split` répartit par *groupe d'origine* (toutes les variantes d'une prise restent dans le même split), stratifié par label, déterministe ; `assert_no_leakage` le vérifie. La régression logistique ajuste son `StandardScaler` sur le train. Le CNN utilise les chromas normalisés par extrait.

## GuitarSet 1.1.0

1. **Source** · GuitarSet, Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye et Juan P. Bello, Music and Audio Research Lab de NYU et collaborateurs.
2. **Rôle** · Augmenter l’entraînement avec des accords réellement joués et évaluer Musica sur un guitariste indépendant. Le profil utilise les accompagnements acoustiques captés au microphone.
3. **Accès** · [Archive officielle Zenodo et DOI 10.5281/zenodo.3371780](https://zenodo.org/records/3371780). Les archives retenues sont `annotation.zip` et `audio_mono-mic.zip`.
4. **Données** · La publication décrit 360 enregistrements. Les JAMS donnent la durée, l’instant de départ et l’étiquette d’accord. Le profil retient 898 segments utilisables. Son manifeste associe chaque WAV à son guitariste, son enregistrement, son split, son étiquette et ses limites temporelles.
5. **Mise à jour** · Version 1.1.0 figée. Le script vérifie les empreintes publiées par Zenodo avant l’usage des archives. Les archives et les WAV dérivés restent hors de Git.
6. **Licence** · CC BY 4.0. Citer Xi et al., *GuitarSet: A Dataset for Guitar Transcription*, ISMIR 2018. Les clips Musica sont des extraits dérivés.
7. **Limites** · Six guitaristes acoustiques et des grilles partagées entre les musiciens. Le test mesure le transfert à un guitariste tenu à l’écart. Il ne mesure pas le transfert à des compositions, instruments ou microphones distincts. Les annotations d’accords joués sont semi-automatiques. Aucun accord diminué n’a été retenu avec le filtre de triades.
8. **Justification** · Les enregistrements et annotations temporelles apportent des variations de timbre, de doigté, d’attaque et de durée absentes du rendu MIDI.
