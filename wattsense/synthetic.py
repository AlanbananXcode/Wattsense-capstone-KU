"""
wattsense.synthetic
====================

Генератор реалистичных окон :class:`Window` для четырёх сценариев
:class:`FaultLabel`. Позволяет разрабатывать и тестировать всю цепочку
диагностики до появления реального оборудования.

Сигнатуры физически упрощены, но узнаваемы:

* ток/напряжение — синусоиды на ``line_freq_hz`` с управляемым гауссовым шумом;
* вибрация — широкополосный шум (+ оборотный пик для дисбаланса ротора);
* температура и поток воздуха — скалярные медленные каналы.

Параметр ``seed`` делает результат полностью воспроизводимым.
"""

from __future__ import annotations

import numpy as np

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings


# ── Номинальные рабочие точки здорового оборудования ─────────────────────────────
_NOMINAL_CURRENT_PEAK = 7.0    # пиковый рабочий ток, А
_NOMINAL_TEMP_C = 40.0         # номинальная температура корпуса, °C
_NOMINAL_AIRFLOW_CMM = 12.0    # номинальный поток воздуха, м3/мин
_NOMINAL_VIB_NOISE = 0.05      # СКЗ широкополосного вибрационного шума, g


def _time_axis(n: int, fs_hz: float) -> np.ndarray:
    """Вектор времени длиной ``n`` при частоте дискретизации ``fs_hz``."""
    return np.arange(n, dtype=float) / fs_hz


def generate_window(label: FaultLabel, settings: Settings,
                    seed: int | None = None, rpm: float = 1800.0) -> Window:
    """Сгенерировать одно окно :class:`Window` для заданного сценария.

    :param label: моделируемый сценарий неисправности.
    :param settings: конфигурация съёма (частота, окно, сеть).
    :param seed: зерно ГСЧ; при заданном значении результат воспроизводим.
    :param rpm: обороты вала; оборотная частота ``f_rot = rpm / 60``.
    :returns: окно с проставленным ``label``, проходящее ``validate()``.
    """
    rng = np.random.default_rng(seed)

    n = int(settings.fs_hz * settings.window_s)
    t = _time_axis(n, settings.fs_hz)
    f_line = settings.line_freq_hz
    f_rot = rpm / 60.0

    # ── Базовые (нормальные) сигнатуры ───────────────────────────────────────
    current_peak = _NOMINAL_CURRENT_PEAK
    temp_c = _NOMINAL_TEMP_C
    airflow_cmm = _NOMINAL_AIRFLOW_CMM
    vib_noise = _NOMINAL_VIB_NOISE

    # амплитуда оборотного пика в вибрации (по умолчанию — почти отсутствует)
    rotor_vib_amp = 0.0
    # глубина боковых составляющих f_rot в токе
    current_sideband = 0.0

    # ── Модификации под конкретный сценарий ──────────────────────────────────
    if label == FaultLabel.NORMAL:
        pass

    elif label == FaultLabel.FILTER_CLOG:
        # засорение тракта: поток воздуха падает на 30–50 %,
        # мотор работает тяжелее (ток выше), температура умеренно растёт.
        reduction = rng.uniform(0.30, 0.50)
        airflow_cmm = _NOMINAL_AIRFLOW_CMM * (1.0 - reduction)
        current_peak = _NOMINAL_CURRENT_PEAK * rng.uniform(1.08, 1.18)
        temp_c = _NOMINAL_TEMP_C + rng.uniform(5.0, 12.0)

    elif label == FaultLabel.ROTOR_IMBALANCE:
        # дисбаланс ротора: выраженный пик вибрации на f_rot
        # + боковые составляющие f_rot вокруг сетевой частоты в токе.
        rotor_vib_amp = rng.uniform(0.35, 0.55)
        current_sideband = rng.uniform(0.06, 0.12)

    elif label == FaultLabel.COOLING_FAULT:
        # отказ охлаждения: заметный рост температуры корпуса,
        # ток и вибрация близки к норме.
        temp_c = _NOMINAL_TEMP_C + rng.uniform(20.0, 35.0)

    else:  # pragma: no cover - защита от расширения Enum
        raise ValueError(f"Неизвестный сценарий: {label!r}")

    # ── Волновой канал: ток ──────────────────────────────────────────────────
    current = current_peak * np.sin(2.0 * np.pi * f_line * t)
    if current_sideband > 0.0:
        # амплитудная модуляция оборотной частотой -> боковые полосы f_line ± f_rot
        current = current * (1.0 + current_sideband
                             * np.sin(2.0 * np.pi * f_rot * t))
    current += rng.normal(0.0, 0.02 * current_peak, size=n)

    # ── Волновой канал: напряжение ───────────────────────────────────────────
    v_peak = settings.nominal_voltage_v
    voltage = v_peak * np.sin(2.0 * np.pi * f_line * t)
    voltage += rng.normal(0.0, 0.005 * v_peak, size=n)

    # ── Волновой канал: вибрация ─────────────────────────────────────────────
    vibration = rng.normal(0.0, vib_noise, size=n)
    if rotor_vib_amp > 0.0:
        vibration += rotor_vib_amp * np.sin(2.0 * np.pi * f_rot * t)

    # ── Шум медленных датчиков ────────────────────────────────────────────────
    # Реальные датчики всегда шумят; уровни малы относительно сигнатур отказов
    # (COOLING: +20…35 °C, FILTER_CLOG: -30…50 % airflow), поэтому узнаваемость
    # сценариев сохраняется, но каналы перестают быть строго константными.
    temp_c += rng.normal(0.0, 0.3)                          # σ ≈ 0.3 °C
    airflow_cmm += rng.normal(0.0, 0.015 * _NOMINAL_AIRFLOW_CMM)  # σ ≈ 1.5 % номинала

    window = Window(
        fs_hz=settings.fs_hz,
        current=current,
        voltage=voltage,
        vibration=vibration,
        temp_c=float(temp_c),
        airflow_cmm=float(airflow_cmm),
        rpm=rpm,
        label=label,
    )
    return window


def generate_dataset(n_per_class: int, settings: Settings,
                     seed: int | None = None) -> list[Window]:
    """Сбалансированный размеченный набор окон по всем четырём классам.

    Каждое окно получает собственное зерно (производное от общего ``seed``),
    что даёт разнообразие при полной воспроизводимости от одного значения.

    :param n_per_class: число окон на каждый класс.
    :param settings: конфигурация съёма.
    :param seed: общий seed; при ``None`` используется недетерминированный ГСЧ.
    :returns: список из ``4 * n_per_class`` окон.
    """
    # Производим детерминированную последовательность зёрен для отдельных окон.
    seed_rng = np.random.default_rng(seed)
    labels = list(FaultLabel)

    windows: list[Window] = []
    for label in labels:
        for _ in range(n_per_class):
            window_seed = int(seed_rng.integers(0, 2**31 - 1))
            windows.append(generate_window(label, settings, seed=window_seed))
    return windows
