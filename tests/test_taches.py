"""Contrôles du lanceur sans démarrer Docker ni entraîner les modèles."""

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

import taches
from src import demo_locale


def test_commandes_du_guide():
    guide = (taches.RACINE / "README.md").read_text(encoding="utf-8")
    noms = set(re.findall(r"python taches\.py ([\w-]+)", guide))
    assert {"demo", "pipeline", "installer"} <= noms
    assert noms <= set(taches.TACHES) | {"pipeline", "aide"}


def test_pipeline(monkeypatch):
    lancer = Mock()
    monkeypatch.setattr(taches, "lancer", lancer)
    taches.main(["pipeline", "--models", "logreg"])
    assert [appel.args for appel in lancer.call_args_list] == [
        ("donnees",),
        ("entrainer-mlflow", "--models", "logreg"),
        ("registre",),
    ]


def test_pipeline_interrompu(monkeypatch):
    lancer = Mock(side_effect=SystemExit(2))
    monkeypatch.setattr(taches, "lancer", lancer)
    with pytest.raises(SystemExit):
        taches.main(["pipeline"])
    lancer.assert_called_once_with("donnees")


def test_tache_inconnue():
    with pytest.raises(SystemExit, match="inconnue"):
        taches.main(["introuvable"])


def test_secrets_conserves(tmp_path: Path, monkeypatch):
    fichier = tmp_path / "mlflow.env"
    monkeypatch.setattr(demo_locale, "ENV_FILE", fichier)
    fichier.with_suffix(".env.example").write_text(
        "POSTGRES_PASSWORD=test\nAWS_SECRET_ACCESS_KEY=test\n"
    )
    demo_locale.prepare_env()
    contenu = fichier.read_text()
    assert "test" not in contenu
    demo_locale.prepare_env()
    assert fichier.read_text() == contenu


def test_arret_sans_suppression(monkeypatch):
    run = Mock()
    monkeypatch.setattr(demo_locale, "run", run)
    monkeypatch.setattr(demo_locale, "prepare_env", Mock())
    monkeypatch.setattr(demo_locale.os, "environ", {})
    monkeypatch.setattr("sys.argv", ["demo_locale.py", "stop"])
    demo_locale.main()
    assert [appel.args for appel in run.call_args_list] == [
        (demo_locale.STACK, "stop"),
        (demo_locale.MONITOR, "stop"),
    ]
