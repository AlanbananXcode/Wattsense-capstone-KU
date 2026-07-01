"""Тесты расчёта КПД и базовой модели. Features строятся напрямую."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import Features
from wattsense.config import Settings
from wattsense.efficiency import compute_efficiency, BaselineModel


def _features(p_real_w: float = 1000.0, airflow_mean: float = 12.0,
              i_rms: float = 5.0) -> Features:
    """Собрать Features с управляемыми мощностью и потоком воздуха."""
    return Features(
        i_rms=i_rms, v_rms=220.0, p_real_w=p_real_w, power_factor=0.92,
        current_thd=0.05, vib_rms=0.3, vib_kurtosis=3.0, vib_dom_freq=60.0,
        vib_dom_amp=0.1, temp_mean=40.0, temp_slope=0.0,
        airflow_mean=airflow_mean, airflow_per_amp=airflow_mean / i_rms,
    )


# ── compute_efficiency ────────────────────────────────────────────────────────────
def test_three_phase_input_power_is_sqrt3_higher():
    feats = _features(p_real_w=1000.0)
    s1 = Settings(phase=1)
    s3 = Settings(phase=3)
    r1 = compute_efficiency(feats, s1, baseline_eta=0.5)
    r3 = compute_efficiency(feats, s3, baseline_eta=0.5)
    assert r3.p_in_w == pytest.approx(r1.p_in_w * np.sqrt(3.0))


def test_eta_clipped_to_unit_interval():
    # p_useful >> p_in -> eta должно зажаться в 1.0
    feats = _features(p_real_w=1.0, airflow_mean=1000.0)
    s = Settings(phase=1, useful_power_coeff=1.0)
    res = compute_efficiency(feats, s, baseline_eta=0.9)
    assert 0.0 <= res.eta <= 1.0
    assert res.eta == 1.0


def test_zero_input_power_does_not_crash():
    feats = _features(p_real_w=0.0)
    s = Settings(phase=1)
    res = compute_efficiency(feats, s, baseline_eta=0.9)
    assert res.eta == 0.0
    assert res.p_in_w == 0.0


def test_zero_baseline_does_not_crash():
    feats = _features()
    s = Settings(phase=1)
    res = compute_efficiency(feats, s, baseline_eta=0.0)
    assert res.deviation == 0.0


# ── BaselineModel ─────────────────────────────────────────────────────────────────
def _normal_set(settings: Settings) -> list[Features]:
    """Набор «нормальных» окон с лёгким разбросом потока/мощности."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(50):
        p = 1000.0 * rng.uniform(0.97, 1.03)
        air = 300.0 * rng.uniform(0.97, 1.03)  # airflow в тех же единицах прокси
        out.append(_features(p_real_w=p, airflow_mean=air))
    return out


def test_fit_yields_baseline_in_unit_interval():
    s = Settings(phase=1, useful_power_coeff=1.0)
    model = BaselineModel()
    model.fit(_normal_set(s), s)
    assert model.is_fitted
    assert 0.0 < model.baseline_eta <= 1.0


def test_degraded_window_has_lower_eta_and_positive_deviation():
    s = Settings(phase=1, useful_power_coeff=1.0)
    model = BaselineModel()
    model.fit(_normal_set(s), s)

    # деградация: тот же p_in, но поток воздуха заметно ниже
    degraded = _features(p_real_w=1000.0, airflow_mean=200.0)
    res = compute_efficiency(degraded, s, baseline_eta=model.baseline_eta)
    assert res.eta < model.baseline_eta
    assert res.deviation > 0.0


def test_baseline_before_fit_raises():
    model = BaselineModel()
    assert not model.is_fitted
    with pytest.raises(RuntimeError):
        _ = model.baseline_eta


def test_save_load_roundtrip(tmp_path):
    s = Settings(phase=1, useful_power_coeff=1.0)
    model = BaselineModel()
    model.fit(_normal_set(s), s)

    path = str(tmp_path / "baseline.joblib")
    model.save(path)
    loaded = BaselineModel.load(path)
    assert loaded.baseline_eta == model.baseline_eta
    assert loaded.lower_bound == model.lower_bound
