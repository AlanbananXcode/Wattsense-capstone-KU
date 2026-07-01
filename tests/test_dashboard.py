"""Smoke-тесты чистых функций дашборда (без запуска Streamlit UI)."""

from __future__ import annotations

import pandas as pd

from wattsense.config import Settings
from wattsense.contracts import FaultLabel
from wattsense.synthetic import generate_dataset, generate_window
from wattsense.sources import SyntheticSource
from wattsense.pipeline import DiagnosticPipeline
from wattsense.dashboard.app import (
    deviation_series, impact_summary, diagnosis_summary, raw_channels,
)


def _settings() -> Settings:
    return Settings(fs_hz=2000.0, window_s=0.5)


def _pipeline(s: Settings) -> DiagnosticPipeline:
    return DiagnosticPipeline.train(generate_dataset(30, s, seed=1), s)


# ── deviation_series ──────────────────────────────────────────────────────────────
def test_deviation_series_from_stream():
    s = _settings()
    pipe = _pipeline(s)
    reports = pipe.run_stream(SyntheticSource([FaultLabel.NORMAL], s, seed=5), n=10)

    df = deviation_series(reports)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    assert {"deviation", "eta", "baseline_eta"}.issubset(df.columns)


def test_deviation_series_empty():
    df = deviation_series([])
    assert isinstance(df, pd.DataFrame)
    assert df.empty
    assert "deviation" in df.columns


# ── impact_summary ────────────────────────────────────────────────────────────────
def test_impact_summary_keys_and_types():
    s = _settings()
    pipe = _pipeline(s)
    report = pipe.run_once(generate_window(FaultLabel.FILTER_CLOG, s, seed=9))

    summary = impact_summary(report)
    assert set(summary) == {"annual_cost", "currency", "annual_co2_kg", "extra_power_w"}
    assert isinstance(summary["annual_cost"], float)
    assert isinstance(summary["currency"], str)
    assert summary["annual_cost"] > 0.0  # засор -> перерасход


# ── diagnosis_summary ─────────────────────────────────────────────────────────────
def test_diagnosis_summary_keys_and_types():
    s = _settings()
    pipe = _pipeline(s)
    report = pipe.run_once(generate_window(FaultLabel.COOLING_FAULT, s, seed=11))

    summary = diagnosis_summary(report)
    assert set(summary) == {"fault", "confidence", "is_anomaly", "anomaly_score"}
    assert isinstance(summary["fault"], str)  # строка, не Enum
    assert isinstance(summary["is_anomaly"], bool)
    assert 0.0 <= summary["confidence"] <= 1.0


# ── raw_channels ──────────────────────────────────────────────────────────────────
def test_raw_channels_shape():
    s = _settings()
    win = generate_window(FaultLabel.ROTOR_IMBALANCE, s, seed=3)
    n = int(s.fs_hz * s.window_s)

    df = raw_channels(win)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["current", "vibration"]
    assert len(df) == n
    assert df.index.name == "time_s"


# ── интеграция: полный отчёт проходит все функции ──────────────────────────────────
def test_all_prep_functions_on_single_report():
    s = _settings()
    pipe = _pipeline(s)
    win = generate_window(FaultLabel.NORMAL, s, seed=7)
    report = pipe.run_once(win)

    assert not deviation_series([report]).empty
    assert impact_summary(report)["currency"] == "KRW"
    assert diagnosis_summary(report)["fault"] in {f.value for f in FaultLabel}
    assert not raw_channels(win).empty
