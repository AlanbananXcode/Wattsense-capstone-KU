"""Тесты генератора синтетических окон. Детерминированы от фиксированных seed."""

from __future__ import annotations

import numpy as np

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_window, generate_dataset


def _settings() -> Settings:
    # Короткое окно ускоряет тесты, не влияя на сигнатуры.
    return Settings(fs_hz=2000.0, window_s=0.5)


def _vib_rms(win: Window) -> float:
    return float(np.sqrt(np.mean(win.vibration ** 2)))


# ── Детерминизм ───────────────────────────────────────────────────────────────────
def test_generate_window_is_deterministic():
    s = _settings()
    a = generate_window(FaultLabel.NORMAL, s, seed=123)
    b = generate_window(FaultLabel.NORMAL, s, seed=123)
    assert np.array_equal(a.current, b.current)
    assert np.array_equal(a.voltage, b.voltage)
    assert np.array_equal(a.vibration, b.vibration)


def test_different_seeds_differ():
    s = _settings()
    a = generate_window(FaultLabel.NORMAL, s, seed=1)
    b = generate_window(FaultLabel.NORMAL, s, seed=2)
    assert not np.array_equal(a.current, b.current)


# ── Корректность окон ─────────────────────────────────────────────────────────────
def test_all_labels_validate_and_are_labeled():
    s = _settings()
    for label in FaultLabel:
        win = generate_window(label, s, seed=7)
        win.validate()  # не должно бросать
        assert win.label == label


def test_channels_have_expected_length():
    s = _settings()
    n = int(s.fs_hz * s.window_s)
    win = generate_window(FaultLabel.NORMAL, s, seed=0)
    assert win.current.shape == (n,)
    assert win.voltage.shape == (n,)
    assert win.vibration.shape == (n,)


# ── Узнаваемость сигнатур ─────────────────────────────────────────────────────────
def test_rotor_imbalance_has_higher_vibration_than_normal():
    s = _settings()
    normal = generate_window(FaultLabel.NORMAL, s, seed=10)
    rotor = generate_window(FaultLabel.ROTOR_IMBALANCE, s, seed=10)
    assert _vib_rms(rotor) > _vib_rms(normal) * 2.0


def test_filter_clog_has_lower_airflow_than_normal():
    s = _settings()
    normal = generate_window(FaultLabel.NORMAL, s, seed=11)
    clog = generate_window(FaultLabel.FILTER_CLOG, s, seed=11)
    assert clog.airflow_cmm < normal.airflow_cmm


def test_cooling_fault_has_higher_temp_than_normal():
    s = _settings()
    normal = generate_window(FaultLabel.NORMAL, s, seed=12)
    cooling = generate_window(FaultLabel.COOLING_FAULT, s, seed=12)
    assert cooling.temp_c > normal.temp_c


# ── Набор данных ──────────────────────────────────────────────────────────────────
def test_generate_dataset_is_balanced():
    s = _settings()
    n = 5
    ds = generate_dataset(n, s, seed=42)
    assert len(ds) == 4 * n
    counts = {label: 0 for label in FaultLabel}
    for win in ds:
        counts[win.label] += 1
    assert all(c == n for c in counts.values())


def test_generate_dataset_is_reproducible():
    s = _settings()
    a = generate_dataset(3, s, seed=99)
    b = generate_dataset(3, s, seed=99)
    for wa, wb in zip(a, b):
        assert np.array_equal(wa.current, wb.current)
        assert wa.label == wb.label
