"""Download the GuitarSet archives, resume partial transfers and verify checksums."""

from pathlib import Path

import httpx

from musica.data.guitarset import ARCHIVES, verify_guitarset_archive

RAW_DIR = Path(__file__).resolve().parents[1] / "data/raw/guitarset"
BASE_URL = "https://zenodo.org/records/3371780/files/"


def download(client: httpx.Client, target: Path) -> None:
    if not target.exists():
        partial = target.with_suffix(".zip.part")
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with client.stream(
            "GET", f"{BASE_URL}{target.name}?download=1", headers=headers
        ) as response:
            if response.status_code != 416 or not offset:
                response.raise_for_status()
                mode = "ab" if response.status_code == 206 else "wb"
                with partial.open(mode) as stream:
                    for chunk in response.iter_bytes():
                        stream.write(chunk)
        try:
            verify_guitarset_archive(partial)
        except ValueError:
            partial.rename(partial.with_suffix(".invalid"))
            raise
        partial.replace(target)
    else:
        verify_guitarset_archive(target)
    print(f"Verified {target.name}")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        follow_redirects=True, timeout=60, transport=httpx.HTTPTransport(retries=3)
    ) as client:
        for name in ARCHIVES:
            download(client, RAW_DIR / name)
