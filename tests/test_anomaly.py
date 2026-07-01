"""Тесты детектора аномалий. Данные — synthetic + features."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_window
from wattsense.features import extract_features
from wattsense.anomaly import AnomalyDetector


def _settings() -> Settings:
    return Settings(fs_hz=2000.0, window_s=0.5)


def _feats(label: FaultLabel, settings: Settings, seed: int):
    return extract_features(generate_window(label, settings, seed=seed), settings)


def _normal_set(settings: Settings, n: int, seed0: int = 0):
    return [_feats(FaultLabel.NORMAL, settings, seed=seed0 + i) for i in range(n)]


# ── Обучение и ложные срабатывания ───────────────────────────────────────────────
def test_low_false_positive_on_normal():
    s = _settings()
    det = AnomalyDetector(s)
    det.fit(_normal_set(s, 120, seed0=0))

    holdout = _normal_set(s, 60, seed0=1000)
    flags = [det.score(f)[0] for f in holdout]
    false_positive_rate = sum(flags) / len(flags)
    assert false_positive_rate < 0.2


# ── Обнаружение неисправностей ────────────────────────────────────────────────────
@pytest.mark.parametrize("fault", [
    FaultLabel.FILTER_CLOG, FaultLabel.ROTOR_IMBALANCE, FaultLabel.COOLING_FAULT,
])
def test_faults_flagged_as_anomalies(fault):
    s = _settings()
    det = AnomalyDetector(s)
    det.fit(_normal_set(s, 120, seed0=0))

    faulty = [_feats(fault, s, seed=5000 + i) for i in range(40)]
    flags = [det.score(f)[0] for f in faulty]
    detection_rate = sum(flags) / len(flags)
    assert detection_rate > 0.5


def test_anomaly_score_higher_for_faults():
    s = _settings()
    det = AnomalyDetector(s)
    det.fit(_normal_set(s, 120, seed0=0))

    normal_scores = [det.score(f)[1] for f in _normal_set(s, 40, seed0=2000)]
    faulty = [_feats(FaultLabel.COOLING_FAULT, s, seed=7000 + i) for i in range(40)]
    faulty_scores = [det.score(f)[1] for f in faulty]
    assert np.mean(faulty_scores) > np.mean(normal_scores)


def test_guard_only_window_has_higher_combined_score():
    # COOLING ловится преимущественно сторожем (лес даёт низкий score_IF);
    # комбинированный anomaly_score всё равно должен превышать нормальный.
    s = _settings()
    det = AnomalyDetector(s)
    det.fit(_normal_set(s, 120, seed0=0))

    normal = _feats(FaultLabel.NORMAL, s, seed=2500)
    cooling = _feats(FaultLabel.COOLING_FAULT, s, seed=7500)
    normal_score = det.score(normal)[1]
    cooling_flag, cooling_score = det.score(cooling)
    assert cooling_flag is True
    assert cooling_score > normal_score


# ── Защита от вызова до fit ────────────────────────────────────────────────────────
def test_score_before_fit_raises():
    det = AnomalyDetector(_settings())
    assert not det.is_fitted
    with pytest.raises(RuntimeError):
        det.score(_feats(FaultLabel.NORMAL, _settings(), seed=0))


# ── Сериализация ──────────────────────────────────────────────────────────────────
def test_save_load_identical_predictions(tmp_path):
    s = _settings()
    det = AnomalyDetector(s)
    det.fit(_normal_set(s, 80, seed0=0))

    probe = _normal_set(s, 10, seed0=3000) + \
        [_feats(FaultLabel.ROTOR_IMBALANCE, s, seed=8000 + i) for i in range(10)]
    before = [det.score(f) for f in probe]

    path = str(tmp_path / "anom.joblib")
    det.save(path)
    loaded = AnomalyDetector.load(path)
    after = [loaded.score(f) for f in probe]

    for (b_flag, b_score), (a_flag, a_score) in zip(before, after):
        assert b_flag == a_flag
        assert b_score == pytest.approx(a_score)
