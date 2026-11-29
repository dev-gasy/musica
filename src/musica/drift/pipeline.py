"""End-to-end drift run: reference vs simulated recent data, report, event log."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from musica.config import MusicaConfig
from musica.drift.detection import DriftResult, detect_drift
from musica.drift.features import extract_summary_features, features_frame
from musica.drift.performance import PerformanceDrift, classify_drift, compare_performance
from musica.drift.simulation import DriftScenario, apply_drift
from musica.logging import logger


@dataclass
class DriftRunResult:
    scenario: DriftScenario
    detection: DriftResult
    performance: PerformanceDrift | None
    drift_types: list[str]
    json_path: Path
    html_path: Path

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scenario": self.scenario.as_dict(),
            "drift_types": self.drift_types,
            "alert": self.drift_types != ["no_drift"],
            "data_drift": self.detection.summary(),
            "performance": self.performance.as_dict() if self.performance else None,
            "reports": {"json": str(self.json_path), "html": str(self.html_path)},
        }


def load_mono(path: Path, sample_rate: int, duration: float) -> np.ndarray:
    import librosa

    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    target = int(duration * sample_rate)
    return np.pad(audio[:target], (0, max(0, target - len(audio[:target])))).astype(np.float32)


def chroma_input(audio: np.ndarray, config: MusicaConfig) -> np.ndarray:
    """Same chroma tensor as FeatureExtractor.audio_features, from an array."""
    import librosa

    chroma = librosa.feature.chroma_cqt(
        y=audio,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        bins_per_octave=config.bins_per_octave,
        n_chroma=config.n_chroma,
    )
    return chroma.T[..., np.newaxis].astype(np.float32)


def build_rows(
        paths: list[Path],
        config: MusicaConfig,
        scenario: DriftScenario | None,
        rng: np.random.Generator,
        want_model_input: bool,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    rows, inputs = [], []
    for path in paths:
        audio = load_mono(path, config.sample_rate, config.target_duration)
        if scenario is not None:
            audio = apply_drift(audio, config.sample_rate, scenario, rng)
        row = extract_summary_features(audio, config.sample_rate)
        row["path"] = str(path)
        rows.append(row)
        if want_model_input:
            inputs.append(chroma_input(audio, config))
    return rows, inputs


def sample_paths(paths: list[Path], n: int, rng: np.random.Generator) -> list[Path]:
    if n <= 0 or n >= len(paths):
        return list(paths)
    return [paths[int(i)] for i in sorted(rng.choice(len(paths), size=n, replace=False))]


def run_drift(
        config: MusicaConfig,
        scenario: DriftScenario,
        *,
        project_root: Path | None = None,
        output_dir: Path = Path("reports/drift"),
        model_path: Path | None = None,
        n_samples: int = 200,
        p_value_threshold: float = 0.05,
        share_threshold: float = 0.3,
        max_accuracy_drop: float = 0.1,
        seed: int | None = None,
) -> DriftRunResult:
    from musica.modeling.dataset import ChordDataset

    project_root = project_root or Path.cwd()
    rng = np.random.default_rng(config.seed if seed is None else seed)
    dataset = ChordDataset(config, project_root=project_root).discover()
    split = dataset.split()

    # 1. reference = training distribution; 2. recent = held-out clips + drift.
    ref_paths = sample_paths(split.train_paths, n_samples, rng)
    cur_paths = sample_paths(split.test_paths or split.val_paths, n_samples, rng)
    logger.info("Drift: reference={} recent={} scenario={}", len(ref_paths), len(cur_paths), scenario.name)

    want_model = model_path is not None
    ref_rows, ref_x = build_rows(ref_paths, config, None, rng, want_model)
    cur_rows, cur_x = build_rows(cur_paths, config, scenario, rng, want_model)
    reference, current = features_frame(ref_rows), features_frame(cur_rows)

    output_dir = config.resolve_path(project_root, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    html_path = output_dir / f"drift_{scenario.name}_{stamp}.html"
    json_path = output_dir / f"drift_{scenario.name}_{stamp}.json"
    reference.to_csv(output_dir / "reference_features.csv", index=False)
    current.to_csv(output_dir / f"current_features_{scenario.name}.csv", index=False)

    # 3-4. compare distributions, alert threshold.
    detection = detect_drift(
        reference.drop(columns=["path"]),
        current.drop(columns=["path"]),
        p_value_threshold=p_value_threshold,
        share_threshold=share_threshold,
        html_path=html_path,
    )

    performance = None
    if want_model:
        import tensorflow as tf

        model = tf.keras.models.load_model(config.resolve_path(project_root, model_path))
        # Labels stay the original ones: with a pitch shift the audio now
        # sounds like another chord, i.e. P(y|X) changed (concept drift).
        y_ref = np.array([dataset.label_to_index[dataset.label_from_path(p)] for p in ref_paths])
        y_cur = np.array([dataset.label_to_index[dataset.label_from_path(p)] for p in cur_paths])
        pred_ref = np.argmax(model.predict(np.stack(ref_x), verbose=0), axis=1)
        pred_cur = np.argmax(model.predict(np.stack(cur_x), verbose=0), axis=1)
        performance = compare_performance(y_ref, pred_ref, y_cur, pred_cur, max_accuracy_drop)

    drift_types = classify_drift(detection.dataset_drift, performance, scenario.shifts_labels)
    result = DriftRunResult(scenario, detection, performance, drift_types, json_path, html_path)
    payload = result.as_dict()
    if detection.evidently is None:
        write_fallback_html(html_path, payload)
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log_drift_event(output_dir / "drift_events.jsonl", payload)
    return result


def log_drift_event(events_path: Path, payload: dict[str, Any]) -> None:
    event = {k: payload[k] for k in ("timestamp", "scenario", "drift_types", "alert")}
    event["drifted_columns"] = payload["data_drift"]["drifted_columns"]
    event["drift_share"] = payload["data_drift"]["drift_share"]
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, default=str) + "\n")
    log = logger.warning if payload["alert"] else logger.info
    log(
        "DRIFT_EVENT alert={} types={} share={} columns={}",
        payload["alert"], payload["drift_types"], event["drift_share"], event["drifted_columns"],
    )


def write_fallback_html(path: Path, payload: dict[str, Any]) -> None:
    rows = "".join(
        ("<tr style='background:#fdd'>" if c["drifted"] else "<tr>")
        + f"<td>{c['column']}</td>"
        f"<td>{c['statistic']:.3f}</td><td>{c['p_value']:.4f}</td>"
        f"<td>{c['reference_mean']:.4g}</td><td>{c['current_mean']:.4g}</td>"
        f"<td>{'yes' if c['drifted'] else 'no'}</td></tr>"
        for c in payload["data_drift"]["columns"]
    )
    perf = payload["performance"]
    perf_html = (
        f"<p>Accuracy reference {perf['reference_accuracy']:.3f} -> "
        f"recent {perf['current_accuracy']:.3f} (drop {perf['accuracy_drop']:.3f})</p>"
        if perf else "<p>No model evaluated (use --model).</p>"
    )
    path.write_text(
        "<html><head><meta charset='utf-8'><title>Musica drift report</title></head><body>"
        f"<h1>Drift report: {payload['scenario']['name']}</h1>"
        f"<p>Alert: <b>{payload['alert']}</b> types={payload['drift_types']} "
        f"drift share={payload['data_drift']['drift_share']}</p>{perf_html}"
        "<table border=1><tr><th>feature</th><th>KS</th><th>p-value</th>"
        f"<th>ref mean</th><th>recent mean</th><th>drift</th></tr>{rows}</table>"
        "</body></html>",
        encoding="utf-8",
    )
