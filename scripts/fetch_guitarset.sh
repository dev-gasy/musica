#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
archive_dir=data/raw/guitarset
mkdir -p "$archive_dir"

for archive in annotation.zip audio_mono-mic.zip; do
  target="$archive_dir/$archive"
  if [[ ! -f "$target" ]]; then
    curl --fail --location --retry 3 --connect-timeout 15 --continue-at - \
      --output "$target.part" "https://zenodo.org/records/3371780/files/$archive?download=1"
    mv "$target.part" "$target"
  fi
done
uv run --no-sync python -c '
from pathlib import Path
from musica.data.guitarset import ARCHIVES, verify_guitarset_archive
for name in ARCHIVES:
    verify_guitarset_archive(Path("data/raw/guitarset") / name)
'
