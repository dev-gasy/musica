from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from musica.data.splitting import (
    DataLeakageError,
    assert_no_leakage,
    fit_standardizer,
    group_split,
)
from musica.data.validation import (
    build_catalog,
    clean_catalog,
    kind_from_path,
    origin_group,
    prepare_catalog,
    validate_catalog,
)

GOOD = {
    "sample_rate": 22050,
    "channels": 1,
    "duration": 2.0,
    "rms": 0.1,
    "peak": 0.8,
    "clip_ratio": 0.0,
}


def fake_stats(overrides=None):
    overrides = overrides or {}

    def reader(path: Path):
        if path.name in overrides:
            value = overrides[path.name]
            if isinstance(value, Exception):
                raise value
            return {**GOOD, **value}
        return dict(GOOD)

    return reader


@pytest.mark.parametrize(
    "name,group",
    [
        ("C_maj_take001.wav", "C_maj_take001"),
        ("C_maj_take001_noise-rain_snr10.wav", "C_maj_take001"),
        ("C_maj_take001_real_v002.wav", "C_maj_take001"),
        ("D_maj_from_C_maj_take001.wav", "C_maj_take001"),
    ],
)
def test_origin_group(name, group):
    assert origin_group(Path(name)) == group


def test_kind_from_path():
    assert kind_from_path(Path("audio/chords/noisy/C_maj_x.wav")) == "noisy"
    assert kind_from_path(Path("audio/chords/clean/D_maj_from_C_maj_x.wav")) == "transposed"


def test_prepare_catalog_drops_missing_and_outliers():
    paths = [
        Path(f"clean/{n}")
        for n in ("C_maj_a.wav", "D_min_b.wav", "E_dim_c.wav", "Bb_maj_d.wav", "X_foo_e.wav")
    ]
    reader = fake_stats(
        {
            "D_min_b.wav": OSError("corrupt"),
            "E_dim_c.wav": {"rms": 0.0},  # silence
        }
    )
    df, report = prepare_catalog(paths, stats_reader=reader)
    assert report.total == 5
    assert report.dropped_missing == 2  # unreadable + unknown label
    assert report.dropped_outliers == 1
    assert sorted(df["label"]) == ["A#_maj", "C_maj"]
    assert df["sample_rate"].dtype.kind == "i"


def test_validation_rejects_bad_values():
    df = build_catalog([Path("clean/C_maj_a.wav")], stats_reader=fake_stats())
    df.loc[0, "peak"] = 5.0
    df.loc[0, "label"] = "C_min"
    with pytest.raises(SchemaErrors):
        validate_catalog(df)


def test_clean_catalog_removes_duplicates():
    df = build_catalog([Path("clean/C_maj_a.wav")], stats_reader=fake_stats())
    _, report = clean_catalog(pd.concat([df, df]))
    assert report.dropped_duplicates == 1 and report.kept == 1


def _catalog(n_takes=10):
    paths = []
    for label in ("C_maj", "D_min"):
        for i in range(n_takes):
            paths += [
                Path(f"clean/{label}_t{i:03d}.wav"),
                Path(f"noisy/{label}_t{i:03d}_noise-rain_snr10.wav"),
                Path(f"realistic/{label}_t{i:03d}_real_v001.wav"),
            ]
        paths.append(Path(f"recorded/{label}_take001.wav"))
    df, _ = prepare_catalog(paths, stats_reader=fake_stats())
    return df


def test_group_split_has_no_leakage_and_is_deterministic():
    df = _catalog()
    a = group_split(df, seed=1)
    b = group_split(df, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["split"]) == {"train", "validation", "test"}
    assert (a.groupby("group")["split"].nunique() == 1).all()
    for split in ("train", "validation", "test"):
        assert set(a.loc[a["split"] == split, "label"]) == {"C_maj", "D_min"}


def test_recorded_test_only():
    out = group_split(_catalog(), recorded_test_only=True)
    assert (out.loc[out["kind"] == "recorded", "split"] == "test").all()
    assert (out.loc[out["kind"] != "recorded", "split"] != "test").all()


def test_assert_no_leakage_detects_shared_group():
    df = pd.DataFrame({"path": ["a", "b"], "group": ["g", "g"], "split": ["train", "test"]})
    with pytest.raises(DataLeakageError):
        assert_no_leakage(df)


def test_standardizer_fit_on_train_only():
    train = np.array([[0.0, 1.0], [2.0, 1.0]])
    scaler = fit_standardizer(train)
    np.testing.assert_allclose(scaler.mean, [1.0, 1.0])
    np.testing.assert_allclose(scaler.transform(np.array([[3.0, 1.0]])), [[2.0, 0.0]])
