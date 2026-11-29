import pytest

from musica.mlops import cli


def test_parser_commands():
    parser = cli.build_parser()
    args = parser.parse_args(["pipeline", "--models", "logreg", "--no-promote"])
    assert args.models == ["logreg"] and args.no_promote
    assert parser.parse_args(["rollback"]).version is None
    assert parser.parse_args(["rollback", "--version", "3"]).version == 3
    assert parser.parse_args(["promote", "2"]).version == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["promote"])


def test_rollback_cli_reports_error(monkeypatch, capsys):
    class Boom:
        def rollback(self, version):
            raise RuntimeError("No version to roll back to")

    monkeypatch.setattr(cli, "registry_for", lambda args: Boom())
    with pytest.raises(SystemExit) as exc:
        cli.main(["rollback"])
    assert exc.value.code == 1
    assert "No version" in capsys.readouterr().err
