"""Тесты извлечения признаков. Сигналы строятся напрямую через numpy."""

from __future__ import annotations

import numpy as np

from wattsense.contracts import Window, FEATURE_NAMES
from wattsense.config import Settings
from wattsense.features import extract_features


FS = 10000.0
N = 10000          # ровно 1 с -> разрешение FFT = 1 Гц
LINE_F = 60.0


def _settings() -> Settings:
    return Settings(fs_hz=FS, window_s=1.0, line_freq_hz=LINE_F)


def _make_window(current: np.ndarray, voltage: np.ndarray,
                 vibration: np.ndarray, temp_c: float = 40.0,
                 airflow_cmm: float = 12.0) -> Window:
    return Window(
        fs_hz=FS,
        current=current,
        voltage=voltage,
        vibration=vibration,
        temp_c=temp_c,
        airflow_cmm=airflow_cmm,
    )


def _t() -> np.ndarray:
    return np.arange(N, dtype=float) / FS


# ── THD ───────────────────────────────────────────────────────────────────────────
def test_pure_sine_has_zero_thd():
    t = _t()
    current = 7.0 * np.sin(2 * np.pi * LINE_F * t)
    voltage = 220.0 * np.sin(2 * np.pi * LINE_F * t)
    vib = np.zeros(N)
    feats = extract_features(_make_window(current, voltage, vib), _settings())
    assert feats.current_thd < 1e-6


def test_known_third_harmonic_gives_expected_thd():
    t = _t()
    frac = 0.2  # 3-я гармоника = 20 % от основной
    current = (np.sin(2 * np.pi * LINE_F * t)
               + frac * np.sin(2 * np.pi * 3 * LINE_F * t))
    voltage = 220.0 * np.sin(2 * np.pi * LINE_F * t)
    vib = np.zeros(N)
    feats = extract_features(_make_window(current, voltage, vib), _settings())
    assert abs(feats.current_thd - frac) < 1e-3


# ── Коэффициент мощности ──────────────────────────────────────────────────────────
def test_resistive_load_power_factor_near_one():
    t = _t()
    # ток и напряжение в фазе -> чисто активная нагрузка
    current = 7.0 * np.sin(2 * np.pi * LINE_F * t)
    voltage = 220.0 * np.sin(2 * np.pi * LINE_F * t)
    vib = np.zeros(N)
    feats = extract_features(_make_window(current, voltage, vib), _settings())
    assert abs(feats.power_factor - 1.0) < 1e-3


def test_quadrature_load_power_factor_near_zero():
    t = _t()
    # сдвиг 90° -> реактивная нагрузка, PF ≈ 0
    current = 7.0 * np.sin(2 * np.pi * LINE_F * t)
    voltage = 220.0 * np.cos(2 * np.pi * LINE_F * t)
    vib = np.zeros(N)
    feats = extract_features(_make_window(current, voltage, vib), _settings())
    assert abs(feats.power_factor) < 1e-2


# ── Доминирующая частота вибрации ─────────────────────────────────────────────────
def test_vibration_dominant_frequency():
    t = _t()
    f_vib = 30.0
    current = 7.0 * np.sin(2 * np.pi * LINE_F * t)
    voltage = 220.0 * np.sin(2 * np.pi * LINE_F * t)
    vib = 0.5 * np.sin(2 * np.pi * f_vib * t)
    feats = extract_features(_make_window(current, voltage, vib), _settings())
    resolution = FS / N
    assert abs(feats.vib_dom_freq - f_vib) <= resolution


# ── Структура результата ──────────────────────────────────────────────────────────
def test_to_vector_length():
    t = _t()
    win = _make_window(np.sin(2 * np.pi * LINE_F * t),
                       np.sin(2 * np.pi * LINE_F * t),
                       np.zeros(N))
    feats = extract_features(win, _settings())
    assert feats.to_vector().shape == (len(FEATURE_NAMES),)


def test_temp_and_airflow_passthrough():
    t = _t()
    win = _make_window(7.0 * np.sin(2 * np.pi * LINE_F * t),
                       220.0 * np.sin(2 * np.pi * LINE_F * t),
                       np.zeros(N), temp_c=55.0, airflow_cmm=8.0)
    feats = extract_features(win, _settings())
    assert feats.temp_mean == 55.0
    assert feats.airflow_mean == 8.0
    assert feats.temp_slope == 0.0


# ── Защита от деления на ноль ──────────────────────────────────────────────────────
def test_zero_current_does_not_crash():
    win = _make_window(np.zeros(N), 220.0 * np.sin(2 * np.pi * LINE_F * _t()),
                       np.zeros(N))
    feats = extract_features(win, _settings())
    assert feats.i_rms == 0.0
    assert feats.power_factor == 0.0
    assert feats.airflow_per_amp == 0.0
