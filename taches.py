"""Lanceur du laboratoire Musica. Utilisation : python taches.py aide"""

import os
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
BIN = RACINE / ".venv" / ("Scripts" if os.name == "nt" else "bin")
PY = str(BIN / ("python.exe" if os.name == "nt" else "python"))
MUSICA = str(BIN / ("musica.exe" if os.name == "nt" else "musica"))
MLOPS = [PY, "-m", "musica.mlops.cli"]
DEMO = [sys.executable, "src/demo_locale.py"]

TACHES = {
    "installer": (
        "Préparer .venv avec uv",
        [
            "uv",
            "sync",
            "--locked",
            "--extra",
            "dev",
            "--extra",
            "serving",
            "--extra",
            "monitoring",
            "--extra",
            "drift",
        ],
    ),
    "demo": ("Démarrer les services Docker", [*DEMO, "start"]),
    "arreter": ("Arrêter les services Docker", [*DEMO, "stop"]),
    "donnees": ("Préparer les fichiers audio", [MUSICA, "setup-env"]),
    "manifest": ("Construire le manifeste audio", [MUSICA, "build-manifest"]),
    "entrainer-mlflow": ("Comparer et enregistrer les modèles", [*MLOPS, "pipeline"]),
    "registre": ("Afficher les versions et les alias", [*MLOPS, "versions"]),
    "promouvoir": ("Désigner une version champion", [*MLOPS, "promote"]),
    "reentrainer": ("Relancer l’entraînement", [*MLOPS, "retrain"]),
    "rollback": ("Revenir à une version précédente", [*MLOPS, "rollback"]),
    "api": (
        "Servir le modèle local sur le port 8000",
        [PY, "-m", "uvicorn", "musica.serving.app:get_app", "--factory", "--port", "8000"],
    ),
    "verifier-api": (
        "Tester une prédiction ou les quatre exemples avec --verify",
        [PY, "src/verifier_api.py"],
    ),
    "surveillance": ("Générer un rapport Evidently", [MUSICA, "drift"]),
    "guide": (
        "Ouvrir le serveur du guide sur le port 8017",
        [PY, "-m", "uvicorn", "demo.app:app", "--port", "8017"],
    ),
    "tests": ("Exécuter les tests", [PY, "-m", "pytest"]),
    "couverture": (
        "Mesurer la couverture des tests",
        [PY, "-m", "coverage", "run", "-m", "pytest"],
    ),
}


def lancer(nom, *args):
    description, commande = TACHES[nom]
    if commande[0] in (PY, MUSICA) and not Path(commande[0]).exists():
        raise SystemExit("Exécutez d’abord python taches.py installer.")
    print(f"\n=== {description} ===", flush=True)
    subprocess.run([*commande, *args], cwd=RACINE, check=True)


def pipeline(*args):
    """Préparer les données, entraîner les modèles et consulter le registre."""
    lancer("donnees")
    lancer("entrainer-mlflow", *args)
    lancer("registre")


def main(args):
    nom, *options = args or ["aide"]
    if nom in ("aide", "-h", "--help"):
        print(__doc__)
        print(f"  {'pipeline':18} {pipeline.__doc__}")
        for cle, (description, _) in TACHES.items():
            print(f"  {cle:18} {description}")
    elif nom == "pipeline":
        pipeline(*options)
    elif nom in TACHES:
        lancer(nom, *options)
        if nom == "couverture":
            subprocess.run([PY, "-m", "coverage", "report"], cwd=RACINE, check=True)
    else:
        raise SystemExit(f"Tâche inconnue : {nom}. Consultez python taches.py aide.")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
    except FileNotFoundError as exc:
        raise SystemExit(f"Commande introuvable : {exc.filename}") from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None
