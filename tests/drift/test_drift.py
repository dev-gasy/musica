import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

from musica.drift.detection import detect_drift
from musica.drift.features import FEATURE_NAMES, extract_summary_features, features_frame
from musica.drift.performance import classify_drift, compare_performance
from musica.drift.pipeline import log_drift_event, write_fallback_html
from musica.drift.simulation import SCENARIOS, DriftScenario, apply_drift

SR = 22050


def tone(freq: float, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_summary_features_have_all_columns():
    pytest.importorskip("librosa")
    features = extract_summary_features(tone(440.0), SR)
    assert list(features) == FEATURE_NAMES
    assert features["rms"] == pytest.approx(0.5 / np.sqrt(2), rel=1e-2)


def test_gain_and_noise_scenarios_change_signal():
    audio = tone(440.0)
    quiet = apply_drift(audio, SR, DriftScenario("g", gain_db=-20.0))
    assert np.sqrt(np.mean(quiet**2)) == pytest.approx(np.sqrt(np.mean(audio**2)) / 10, rel=1e-2)
    noisy = apply_drift(audio, SR, SCENARIOS["noise"], np.random.default_rng(1))
    assert not np.allclose(noisy, audio)
    assert np.allclose(apply_drift(audio, SR, SCENARIOS["none"]), audio, atol=1e-6)


def test_lowpass_removes_high_frequency():
    audio = tone(440.0) + tone(5000.0)
    filtered = apply_drift(audio, SR, DriftScenario("lp", lowpass_hz=1500.0))
    spectrum = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(len(filtered), 1 / SR)
    assert spectrum[freqs > 2000].max() < 1e-3 * spectrum.max()


def test_pitch_scenario_flags_label_shift():
    assert SCENARIOS["pitch"].shifts_labels
    assert not SCENARIOS["noise"].shifts_labels


def frames(shift: float, n: int = 200):
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    cur = pd.DataFrame({"a": rng.normal(shift, 1, n), "b": rng.normal(0, 1, n)})
    return ref, cur


def test_detect_drift_identifies_shifted_column():
    ref, cur = frames(shift=2.0)
    result = detect_drift(ref, cur, share_threshold=0.5, use_evidently=False)
    assert result.drifted_columns == ["a"]
    assert result.drift_share == 0.5
    assert result.dataset_drift


def test_threshold_controls_alert():
    ref, cur = frames(shift=2.0)
    result = detect_drift(ref, cur, share_threshold=0.9, use_evidently=False)
    assert result.drifted_columns == ["a"]
    assert not result.dataset_drift


def test_no_drift_on_same_distribution():
    ref, cur = frames(shift=0.0)
    result = detect_drift(ref, cur, p_value_threshold=0.001, use_evidently=False)
    assert not result.dataset_drift


def test_invalid_share_threshold():
    ref, cur = frames(shift=0.0)
    with pytest.raises(ValueError):
        detect_drift(ref, cur, share_threshold=0.0, use_evidently=False)


def test_performance_and_drift_types():
    y = np.array([0, 1, 2, 3])
    perf = compare_performance(y, y, y, np.array([0, 0, 0, 3]), max_accuracy_drop=0.1)
    assert perf.accuracy_drop == pytest.approx(0.5)
    assert perf.degraded
    assert classify_drift(True, perf) == ["data_drift", "performance_drift"]
    assert classify_drift(False, perf) == ["performance_drift"]
    assert classify_drift(False, perf, label_shift=True) == ["concept_drift", "performance_drift"]
    assert classify_drift(True, None, label_shift=True) == ["data_drift", "concept_drift"]
    assert classify_drift(False, None) == ["no_drift"]


def test_features_frame_orders_columns():
    frame = features_frame([{"path": "x", "rms": 1.0, "peak": 2.0}])
    assert list(frame.columns) == ["rms", "peak", "path"]


def test_report_and_event_log(tmp_path):
    ref, cur = frames(shift=2.0)
    detection = detect_drift(ref, cur, use_evidently=False)
    payload = {
        "timestamp": "t",
        "scenario": {"name": "noise"},
        "drift_types": ["data_drift"],
        "alert": True,
        "data_drift": detection.summary(),
        "performance": None,
    }
    html = tmp_path / "r.html"
    write_fallback_html(html, payload)
    assert "Drift report: noise" in html.read_text()
    events = tmp_path / "events.jsonl"
    log_drift_event(events, payload)
    log_drift_event(events, payload)
    lines = events.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["drifted_columns"] == ["a"]


def test_cli_parses_drift_command():
    from musica.cli import build_parser

    args = build_parser().parse_args(["drift", "--scenario", "noise", "--share-threshold", "0.5"])
    assert args.command == "drift"
    assert args.scenario == "noise"
    assert args.share_threshold == 0.5
