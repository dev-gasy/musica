import numpy as np
import pytest

from musica.mlops.candidates import pool_features
from musica.mlops.metrics import compute_metrics, overfitting_report, select_best
from musica.mlops.pipeline import should_promote


def test_compute_metrics_perfect_and_wrong():
    y = np.array([0, 1, 2, 3])
    perfect = np.eye(4)
    m = compute_metrics(y, perfect)
    assert m.accuracy == 1.0 and m.f1_macro == 1.0 and m.top3_accuracy == 1.0
    wrong = np.roll(np.eye(4), 1, axis=1)
    assert compute_metrics(y, wrong).accuracy == 0.0
    assert set(m.prefixed("val")) == {
        "val_accuracy",
        "val_f1_macro",
        "val_top3_accuracy",
        "val_log_loss",
    }


def test_compute_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.eye(3))


def test_overfitting_flag():
    y = np.arange(4)
    train = compute_metrics(y, np.eye(4))
    val = compute_metrics(y, np.roll(np.eye(4), 1, axis=1))
    report = overfitting_report(train, val, threshold=0.1)
    assert report.overfitting and report.gap == pytest.approx(1.0)
    assert not overfitting_report(train, train).overfitting


def test_select_best_uses_validation_then_gap():
    results = [
        {"name": "a", "metrics": {"val_f1_macro": 0.8, "test_f1_macro": 0.99, "overfit_gap": 0.0}},
        {"name": "b", "metrics": {"val_f1_macro": 0.9, "test_f1_macro": 0.10, "overfit_gap": 0.3}},
        {"name": "c", "metrics": {"val_f1_macro": 0.9, "test_f1_macro": 0.10, "overfit_gap": 0.1}},
    ]
    assert select_best(results)["name"] == "c"
    with pytest.raises(ValueError):
        select_best([])


def test_pool_features_shape():
    x = np.ones((5, 10, 12, 1), dtype=np.float32)
    assert pool_features(x).shape == (5, 24)
    with pytest.raises(ValueError):
        pool_features(np.ones((5, 12)))


@pytest.mark.parametrize(
    "new,champ,force,expected",
    [
        (0.8, None, False, True),
        (0.8, 0.9, False, False),
        (0.9, 0.9, False, True),
        (0.1, 0.9, True, True),
    ],
)
def test_promotion_gate(new, champ, force, expected):
    assert should_promote(new, champ, force) is expected
