"""Test the task runner without starting Docker or training models."""

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

import tasks
from scripts import demo_local


def test_documented_tasks():
    guide = (tasks.ROOT / "README.md").read_text(encoding="utf-8")
    names = set(re.findall(r"python tasks\.py ([\w-]+)", guide))
    assert {"demo", "pipeline", "install"} <= names
    assert names <= set(tasks.TASKS) | {"pipeline", "help"}


def test_pipeline(monkeypatch):
    run_task = Mock()
    monkeypatch.setattr(tasks, "run_task", run_task)
    tasks.main(["pipeline", "--models", "logreg"])
    assert [call.args for call in run_task.call_args_list] == [
        ("data",),
        ("train", "--models", "logreg"),
        ("registry",),
    ]


def test_pipeline_stops_on_error(monkeypatch):
    run_task = Mock(side_effect=SystemExit(2))
    monkeypatch.setattr(tasks, "run_task", run_task)
    with pytest.raises(SystemExit):
        tasks.main(["pipeline"])
    run_task.assert_called_once_with("data")


def test_unknown_task():
    with pytest.raises(SystemExit, match="Unknown task"):
        tasks.main(["missing"])


def test_existing_secrets_are_preserved(tmp_path: Path, monkeypatch):
    env_file = tmp_path / "mlflow.env"
    monkeypatch.setattr(demo_local, "ENV_FILE", env_file)
    env_file.with_suffix(".env.example").write_text(
        "POSTGRES_PASSWORD=test\nAWS_SECRET_ACCESS_KEY=test\n"
    )
    demo_local.prepare_env()
    content = env_file.read_text()
    assert "test" not in content
    demo_local.prepare_env()
    assert env_file.read_text() == content


def test_stop_preserves_volumes(monkeypatch):
    run = Mock()
    monkeypatch.setattr(demo_local, "run", run)
    monkeypatch.setattr(demo_local, "prepare_env", Mock())
    monkeypatch.setattr(demo_local.os, "environ", {})
    monkeypatch.setattr("sys.argv", ["demo_local.py", "stop"])
    demo_local.main()
    assert [call.args for call in run.call_args_list] == [
        (demo_local.STACK, "stop"),
        (demo_local.MONITOR, "stop"),
    ]
