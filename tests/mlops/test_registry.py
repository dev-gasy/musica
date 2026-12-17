from types import SimpleNamespace

import pytest

from musica.mlops.registry import CHAMPION, PREVIOUS, ModelRegistry


class FakeClient:
    def __init__(self, versions):
        self.versions = {v: {} for v in versions}
        self.aliases: dict[str, str] = {}

    def search_model_versions(self, _filter):
        return [
            SimpleNamespace(
                version=str(v),
                run_id=f"r{v}",
                aliases=[a for a, t in self.aliases.items() if t == str(v)],
                tags=tags,
            )
            for v, tags in self.versions.items()
        ]

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise RuntimeError("missing alias")
        return SimpleNamespace(version=self.aliases[alias])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def set_model_version_tag(self, name, version, key, value):
        self.versions[int(version)][key] = value


def test_promote_keeps_previous_alias():
    client = FakeClient([1, 2])
    reg = ModelRegistry(client, name="m")
    reg.promote(1)
    reg.promote(2)
    assert client.aliases == {CHAMPION: "2", PREVIOUS: "1"}


def test_rollback_default_uses_previous_then_explicit():
    client = FakeClient([1, 2, 3])
    reg = ModelRegistry(client, name="m")
    reg.promote(2)
    reg.promote(3)
    assert reg.rollback() == 2
    assert client.aliases[CHAMPION] == "2"
    assert reg.rollback(version=1) == 1
    assert client.versions[1]["promotion_reason"].startswith("rollback")


def test_rollback_without_previous_alias_picks_lower_version():
    client = FakeClient([1, 2, 3])
    client.aliases[CHAMPION] = "3"
    assert ModelRegistry(client, name="m").rollback() == 2


def test_rollback_errors():
    client = FakeClient([1])
    reg = ModelRegistry(client, name="m")
    with pytest.raises(RuntimeError):
        reg.rollback()
    reg.promote(1)
    with pytest.raises(ValueError):
        reg.rollback(version=1)
    with pytest.raises(ValueError):
        reg.rollback(version=9)
