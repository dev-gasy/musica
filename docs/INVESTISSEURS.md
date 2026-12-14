# Musica · Identification automatique des accords

Un utilisateur souhaite annoter une prise de guitare. Il transmet un court extrait WAV à Musica, qui identifie l’accord joué. Un logiciel de transcription peut intégrer ce résultat directement dans la session de travail.

## La démonstration

Faites écouter [G Maj](../examples/G_maj.wav), puis [G Min](../examples/G_min.wav). La fondamentale reste la même. Musica distingue les deux accords à partir du son. Pour le montrer, envoyez les deux fichiers sous le même nom à l’[API](API.md).

![Résultats des quatre extraits de démonstration](images/notebook-example-predictions.png)

## Ce qui fonctionne aujourd’hui

Musica reconnaît 36 accords isolés, répartis entre majeurs, mineurs et diminués. Le modèle livré a identifié correctement **571 extraits sur 576** lors du test interne. Le jeu de données comprend des sons générés et augmentés. Ce résultat ne permet pas encore d’estimer la fiabilité sur des enregistrements réalisés avec différents téléphones et microphones. Les [résultats détaillés](resultats/README.md) documentent aussi les essais sur guitare acoustique.

## Premier client visé

Nous proposons un pilote avec un éditeur de logiciels de transcription musicale. L’éditeur intégrerait la reconnaissance d’accords à son interface via l’API. Le pilote permettrait de tester une licence facturée par utilisateur actif et de vérifier la disposition à payer du partenaire.

## Ce que financerait l’investissement

Le financement servirait à intégrer l’API au logiciel partenaire et à constituer un corpus de prises annotées avec le consentement des participants. Les essais couvriraient plusieurs instruments, microphones et environnements sonores.

La décision de commercialiser dépendra de trois mesures suivies pendant le pilote.

- **Fiabilité** — Quelle proportion des accords identifiés correspond aux annotations de référence, par instrument et par microphone ?
- **Gain de temps** — Combien de temps faut-il pour annoter un même lot d’extraits avec et sans Musica, corrections comprises ?
- **Viabilité** — Le tarif accepté par le partenaire couvre-t-il le coût de traitement par utilisateur actif ?
