"""
wattsense.features
===================

Чистое извлечение скалярных признаков из окна :class:`Window`.

:func:`extract_features` не имеет побочных эффектов и не обращается к
оборудованию: принимает окно и конфигурацию, возвращает :class:`Features`
с полями строго в порядке :data:`~wattsense.contracts.FEATURE_NAMES`.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from wattsense.contracts import Window, Features
from wattsense.config import Settings


# малая величина для защиты от деления на ноль
_EPS = 1e-12


def _rms(x: np.ndarray) -> float:
    """Среднеквадратичное значение сигнала."""
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def _spectrum(x: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Односторонний амплитудный спектр сигнала.

    :returns: ``(freqs, amps)`` — частоты (Гц) и нормированные амплитуды.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    # нормировка к физической амплитуде гармоник
    amps = np.abs(spec) * (2.0 / n)
    return freqs, amps


def _current_thd(current: np.ndarray, fs_hz: float, line_freq_hz: float) -> float:
    """Суммарный коэффициент гармонических искажений тока.

    THD = sqrt(сумма квадратов амплитуд гармоник 2..N) / амплитуда основной.
    Защищён от нулевой основной составляющей.
    """
    freqs, amps = _spectrum(current, fs_hz)
    if freqs.size < 2:
        return 0.0

    # бин основной частоты
    fundamental_bin = int(np.argmin(np.abs(freqs - line_freq_hz)))
    if fundamental_bin == 0:
        return 0.0
    fundamental_amp = amps[fundamental_bin]
    if fundamental_amp < _EPS:
        return 0.0

    # гармоники 2..N, попадающие в диапазон спектра
    harmonic_sq_sum = 0.0
    k = 2
    while True:
        target = line_freq_hz * k
        if target > freqs[-1]:
            break
        h_bin = int(np.argmin(np.abs(freqs - target)))
        harmonic_sq_sum += amps[h_bin] ** 2
        k += 1

    return float(np.sqrt(harmonic_sq_sum) / fundamental_amp)


def _dominant_peak(signal: np.ndarray, fs_hz: float) -> tuple[float, float]:
    """Частота и амплитуда главного пика спектра (без DC-бина).

    :returns: ``(freq_hz, amplitude)``; при отсутствии данных — ``(0.0, 0.0)``.
    """
    freqs, amps = _spectrum(signal, fs_hz)
    if freqs.size < 2:
        return 0.0, 0.0
    # исключаем нулевой (DC) бин
    idx = int(np.argmax(amps[1:])) + 1
    return float(freqs[idx]), float(amps[idx])


def extract_features(window: Window, settings: Settings) -> Features:
    """Извлечь скалярные признаки из окна измерений.

    :param window: окно синхронных сигналов (волновые + медленные каналы).
    :param settings: конфигурация съёма (частота дискретизации, сеть).
    :returns: :class:`Features` с полями в порядке
        :data:`~wattsense.contracts.FEATURE_NAMES`.
    """
    current = np.asarray(window.current, dtype=float)
    voltage = np.asarray(window.voltage, dtype=float)
    vibration = np.asarray(window.vibration, dtype=float)

    # ── Электрические признаки ───────────────────────────────────────────────
    i_rms = _rms(current)
    v_rms = _rms(voltage)
    p_real_w = float(np.mean(voltage * current))
    denom = v_rms * i_rms
    power_factor = float(p_real_w / denom) if denom > _EPS else 0.0
    current_thd = _current_thd(current, window.fs_hz, settings.line_freq_hz)

    # ── Вибрационные признаки ────────────────────────────────────────────────
    vib_rms = _rms(vibration)
    # scipy: по умолчанию избыточный эксцесс (нормаль -> 0), bias=True
    vib_kurtosis = float(kurtosis(vibration))
    vib_dom_freq, vib_dom_amp = _dominant_peak(vibration, window.fs_hz)

    # ── Медленные каналы ─────────────────────────────────────────────────────
    temp_mean = float(window.temp_c)
    # для одиночного окна тренд не определён; считается на уровне пайплайна.
    temp_slope = 0.0
    airflow_mean = float(window.airflow_cmm)
    airflow_per_amp = float(airflow_mean / i_rms) if i_rms > _EPS else 0.0

    return Features(
        i_rms=i_rms,
        v_rms=v_rms,
        p_real_w=p_real_w,
        power_factor=power_factor,
        current_thd=current_thd,
        vib_rms=vib_rms,
        vib_kurtosis=vib_kurtosis,
        vib_dom_freq=vib_dom_freq,
        vib_dom_amp=vib_dom_amp,
        temp_mean=temp_mean,
        temp_slope=temp_slope,
        airflow_mean=airflow_mean,
        airflow_per_amp=airflow_per_amp,
    )
