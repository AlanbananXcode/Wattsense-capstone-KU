"""Тесты общих контрактов WattSense. Детерминированы, без внешнего состояния."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import (
    FaultLabel, Window, Features, FEATURE_NAMES,
    EfficiencyResult, Diagnosis, Impact, Report,
)
from wattsense.config import Settings


def _make_window(n_current: int = 100, n_voltage: int = 100,
                 n_vibration: int = 100) -> Window:
    """Собрать Window с заданными длинами волновых каналов."""
    return Window(
        fs_hz=10000.0,
        current=np.ones(n_current),
        voltage=np.ones(n_voltage),
        vibration=np.ones(n_vibration),
        temp_c=40.0,
        airflow_cmm=12.0,
    )


def _make_features() -> Features:
    return Features(
        i_rms=5.0, v_rms=220.0, p_real_w=1000.0, power_factor=0.92,
        current_thd=0.05, vib_rms=0.3, vib_kurtosis=3.1, vib_dom_freq=60.0,
        vib_dom_amp=0.12, temp_mean=40.0, temp_slope=0.01,
        airflow_mean=12.0, airflow_per_amp=2.4,
    )


# ── Window.validate() ─────────────────────────────────────────────────────────────
def test_validate_passes_on_equal_lengths():
    _make_window().validate()  # не должно бросать


def test_validate_raises_on_length_mismatch():
    win = _make_window(n_current=100, n_voltage=99, n_vibration=100)
    with pytest.raises(ValueError):
        win.validate()


def test_validate_raises_on_empty_channels():
    win = _make_window(n_current=0, n_voltage=0, n_vibration=0)
    with pytest.raises(ValueError):
        win.validate()


# ── Features.to_vector() ──────────────────────────────────────────────────────────
def test_to_vector_length_matches_feature_names():
    vec = _make_features().to_vector()
    assert vec.shape == (len(FEATURE_NAMES),)


def test_to_vector_order_follows_feature_names():
    feats = _make_features()
    vec = feats.to_vector()
    for i, name in enumerate(FEATURE_NAMES):
        assert vec[i] == getattr(feats, name)


# ── Report.to_dict() ──────────────────────────────────────────────────────────────
def _make_report() -> Report:
    return Report(
        timestamp=1_700_000_000.0,
        features=_make_features(),
        efficiency=EfficiencyResult(eta=0.85, baseline_eta=0.90,
                                    deviation=-0.055, p_in_w=1000.0,
                                    p_useful_w=850.0),
        diagnosis=Diagnosis(is_anomaly=True, anomaly_score=-0.12,
                            fault=FaultLabel.FILTER_CLOG, confidence=0.81),
        impact=Impact(extra_power_w=50.0, annual_kwh=200.0, annual_cost=24000.0,
                      annual_co2_kg=91.8, currency="KRW"),
    )


def test_to_dict_returns_dict():
    assert isinstance(_make_report().to_dict(), dict)


def test_to_dict_serializes_fault_as_string():
    data = _make_report().to_dict()
    assert data["diagnosis"]["fault"] == "FILTER_CLOG"
    assert isinstance(data["diagnosis"]["fault"], str)


def test_to_dict_is_fully_nested_plain_types():
    data = _make_report().to_dict()
    # вложенные dataclass-ы развёрнуты в dict
    assert isinstance(data["features"], dict)
    assert isinstance(data["efficiency"], dict)
    assert isinstance(data["impact"], dict)
    assert data["features"]["i_rms"] == 5.0


# ── Settings ──────────────────────────────────────────────────────────────────────
def test_settings_defaults_construct():
    s = Settings()
    assert s.fs_hz == 10000.0
    assert s.phase == 1
    assert s.currency == "KRW"
    assert s.useful_power_coeff == 1.0
