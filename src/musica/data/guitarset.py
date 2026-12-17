"""Materialize strictly labelled triad segments from GuitarSet 1.1.0 mono microphone recordings."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

from musica.audio.manifest import ROOT_ALIASES

ARCHIVES = {
    "annotation.zip": "b39b78e63d3446f2e54ddb7a54df9b10",
    "audio_mono-mic.zip": "275966d6610ac34999b58426beb119c3",
}
PLAYER_SPLIT = {
    "00": "train",
    "01": "train",
    "02": "train",
    "03": "train",
    "04": "validation",
    "05": "test",
}
TRIAD = re.compile(r"([A-G][#b]?):(maj|min|dim)(?:/(1|3|b3|5|b5))?")
TRACK = re.compile(r"(0[0-5])_[A-Za-z0-9_#-]+_comp")


def guitarset_player(path: Path) -> str | None:
    if len(path.parents) > 2 and path.parents[2].name == "guitarset":
        return path.parents[1].name
    return None


def triad_label(value: str) -> str | None:
    match = TRIAD.fullmatch(value)
    if not match:
        return None
    root, quality, bass = match.groups()
    if bass not in {
        None,
        "1",
        *{"maj": ("3", "5"), "min": ("b3", "5"), "dim": ("b3", "b5")}[quality],
    }:
        return None
    canonical = ROOT_ALIASES.get(root)
    return f"{canonical}_{quality}" if canonical else None


def verify_guitarset_archive(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing GuitarSet archive: {path}. Run python tasks.py fetch-guitarset."
        )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != ARCHIVES[path.name.removesuffix(".part")]:
        raise ValueError(f"Checksum mismatch for GuitarSet archive: {path}")


def extract_guitarset(raw_dir: Path, output: Path, duration: float) -> Path:
    """Build one centred clip per performed chord interval and keep the segment manifest."""
    manifest = output / "manifest.csv"
    marker = output / "dataset.json"
    provenance = {
        "record": "10.5281/zenodo.3371780",
        "archives": ARCHIVES,
        "duration": duration,
        "recipe": 1,
    }
    for name in ARCHIVES:
        verify_guitarset_archive(raw_dir / name)
    if marker.is_file() and manifest.is_file() and json.loads(marker.read_text()) == provenance:
        with manifest.open(newline="", encoding="utf-8") as stream:
            paths = [output / row["path"] for row in csv.DictReader(stream)]
        if paths and all(path.is_file() for path in paths):
            return manifest
        raise ValueError(f"Incomplete GuitarSet extraction at {output}; move it aside and retry.")
    if output.exists():
        raise ValueError(f"GuitarSet output already exists with a different recipe: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix=".guitarset-", dir=output.parent) as temp,
        ZipFile(raw_dir / "annotation.zip") as annotations,
        ZipFile(raw_dir / "audio_mono-mic.zip") as audio_files,
    ):
        work = Path(temp) / "guitarset"
        work.mkdir()
        audio = {
            Path(name).stem.removesuffix("_mic"): name
            for name in audio_files.namelist()
            if name.endswith(".wav")
        }
        fields = ("path", "player", "recording", "split", "label", "start_s", "end_s")
        players = set()
        with (work / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for name in sorted(annotations.namelist()):
                track = Path(name).stem
                match = TRACK.fullmatch(track)
                if not name.endswith(".jams") or not match:
                    continue
                player = match.group(1)
                metadata = json.loads(annotations.read(name))
                layers = [a for a in metadata["annotations"] if a["namespace"] == "chord"]
                performed = [
                    layer
                    for layer in layers
                    if layer["annotation_metadata"]
                    .get("data_source", "")
                    .startswith("Semi-automatic chord transcription")
                ]
                if len(performed) != 1:
                    raise ValueError(f"Expected exactly one performed chord layer in {track}")
                with sf.SoundFile(io.BytesIO(audio_files.read(audio[track]))) as recording:
                    for i, interval in enumerate(performed[0]["data"]):
                        label = triad_label(interval["value"])
                        span = min(duration, interval["duration"] - 0.08)
                        if not label or span < 0.35:
                            continue
                        start = int(
                            (interval["time"] + (interval["duration"] - span) / 2)
                            * recording.samplerate
                        )
                        end = start + int(span * recording.samplerate)
                        if start < 0 or end > recording.frames:
                            continue
                        recording.seek(start)
                        path = Path(player) / track / f"{label}_{i:03d}.wav"
                        (work / path).parent.mkdir(parents=True, exist_ok=True)
                        sf.write(work / path, recording.read(end - start), recording.samplerate)
                        players.add(player)
                        writer.writerow(
                            dict(
                                path=path,
                                player=player,
                                recording=track,
                                split=PLAYER_SPLIT[player],
                                label=label,
                                start_s=start / recording.samplerate,
                                end_s=end / recording.samplerate,
                            )
                        )
        if players != set(PLAYER_SPLIT):
            raise ValueError(
                f"GuitarSet data missing usable clips for players {sorted(set(PLAYER_SPLIT) - players)}"
            )
        (work / "dataset.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        work.rename(output)
    return manifest
