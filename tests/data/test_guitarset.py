"""GuitarSet extraction and independent player partitions without a network download."""

import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from musica.config import MusicaConfig
from musica.data.guitarset import ARCHIVES, PLAYER_SPLIT, extract_guitarset, guitarset_player
from musica.modeling.augmentation import balanced_domain_weights
from musica.modeling.dataset import ChordDataset


def test_extract_performed_triads_and_hold_out_players(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    wave = io.BytesIO()
    sf.write(wave, 0.15 * np.sin(np.arange(22050) * 0.1), 22050, format="WAV")
    with (
        ZipFile(raw / "annotation.zip", "w") as annotations,
        ZipFile(raw / "audio_mono-mic.zip", "w") as audio,
    ):
        for player in PLAYER_SPLIT:
            track = f"{player}_Rock1-90-C#_comp"
            sheet = {"namespace": "chord", "annotation_metadata": {"data_source": ""}, "data": []}
            performed = {
                "namespace": "chord",
                "annotation_metadata": {
                    "data_source": "Semi-automatic chord transcription with manual verification"
                },
                "data": [
                    {"time": 0.0, "duration": 0.5, "value": "Db:maj/3"},
                    {"time": 0.5, "duration": 0.5, "value": "Db:maj7/1"},
                ],
            }
            annotations.writestr(f"{track}.jams", json.dumps({"annotations": [sheet, performed]}))
            audio.writestr(f"{track}_mic.wav", wave.getvalue())
    for filename in ARCHIVES:
        monkeypatch.setitem(
            ARCHIVES, filename, hashlib.md5((raw / filename).read_bytes()).hexdigest()
        )

    dataset_dir = tmp_path / "audio/chords"
    output = dataset_dir / "guitarset"
    manifest = extract_guitarset(raw, output, duration=1.5)
    assert extract_guitarset(raw, output, duration=1.5) == manifest
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert {row["label"] for row in rows} == {"C#_maj"}
    assert all(row["split"] == PLAYER_SPLIT[row["player"]] for row in rows)

    for kind, name in (("recorded", "C#_maj_take.wav"), ("clean", "C#_maj_synth.wav")):
        directory = dataset_dir / kind
        directory.mkdir()
        (directory / name).write_bytes(wave.getvalue())
    config = MusicaConfig(include_guitarset=True)
    split = ChordDataset(config, project_root=tmp_path).split()
    assert {guitarset_player(path) for path in split.train_paths} == {None, "00", "01", "02", "03"}
    assert {guitarset_player(path) for path in split.val_paths} == {"04"}
    assert {guitarset_player(path) for path in split.test_paths} == {None, "05"}
    real = [guitarset_player(path) is not None for path in split.train_paths]
    one_shift = balanced_domain_weights(split.train_paths)[: len(real)]
    assert np.isclose(one_shift[real].sum(), one_shift[np.logical_not(real)].sum())
    assert all(
        guitarset_player(path) is None
        for path in ChordDataset(MusicaConfig(), tmp_path).discover().audio_paths
    )
