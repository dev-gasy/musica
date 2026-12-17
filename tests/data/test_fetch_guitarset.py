"""Exercise archive transfers without connecting to Zenodo."""

import hashlib

import httpx
import pytest

from scripts.fetch_guitarset import ARCHIVES, download


@pytest.mark.parametrize("resume", [True, False])
def test_partial_download(tmp_path, monkeypatch, resume):
    target = tmp_path / "example.zip"
    monkeypatch.setitem(ARCHIVES, target.name, hashlib.md5(b"abcdef").hexdigest())
    target.with_suffix(".zip.part").write_bytes(b"abc")

    def respond(request):
        assert request.headers["range"] == "bytes=3-"
        return (
            httpx.Response(206, content=b"def")
            if resume
            else httpx.Response(200, content=b"abcdef")
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        download(client, target)
        download(client, target)
    assert target.read_bytes() == b"abcdef"


def test_corrupt_download_is_not_published(tmp_path, monkeypatch):
    target = tmp_path / "example.zip"
    monkeypatch.setitem(ARCHIVES, target.name, "invalid")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"broken"))
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="Checksum"):
        download(client, target)
    assert not target.exists()
