"""
wattsense.contracts
===================

Общие типы данных проекта WattSense. Все остальные модули зависят только от
этого файла и от :mod:`wattsense.config`.

Волновые каналы (ток, напряжение, вибрация) представлены массивами numpy;
медленные каналы (температура, поток воздуха, обороты) — скалярами.

Стиль соответствует существующему коду проекта: dataclass с типизированными
полями + Enum для категорий.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from enum import Enum

import numpy as np


# ── Категории неисправностей ─────────────────────────────────────────────────────
class FaultLabel(Enum):
    """Четыре диагностических сценария оборудования с электроприводом."""

    NORMAL = "NORMAL"                    # норма
    FILTER_CLOG = "FILTER_CLOG"          # засорение фильтра / тракта воздуха
    ROTOR_IMBALANCE = "ROTOR_IMBALANCE"  # дисбаланс ротора
    COOLING_FAULT = "COOLING_FAULT"      # отказ системы охлаждения


# ── Окно измерений ───────────────────────────────────────────────────────────────
@dataclass
class Window:
    """Окно синхронных измерений за заданный интервал времени.

    Волновые каналы (``current``, ``voltage``, ``vibration``) дискретизированы
    с частотой ``fs_hz`` и должны иметь одинаковую длину. Медленные каналы
    (``temp_c``, ``airflow_cmm``) — усреднённые скалярные значения за окно.
    """

    fs_hz: float                      # частота дискретизации волновых каналов, Гц
    current: np.ndarray               # ток, А (волновая форма)
    voltage: np.ndarray               # напряжение, В (волновая форма)
    vibration: np.ndarray             # виброускорение, g (волновая форма)
    temp_c: float                     # температура корпуса, °C (медленный канал)
    airflow_cmm: float                # поток воздуха, м3/мин (медленный канал)
    rpm: float | None = None          # обороты вала, об/мин (если измеряются)
    label: FaultLabel | None = None   # известна только для синтетики/обучения

    def validate(self) -> None:
        """Проверить целостность волновых каналов.

        :raises ValueError: если волновые массивы пустые или имеют разную длину.
        """
        waves = {
            "current": self.current,
            "voltage": self.voltage,
            "vibration": self.vibration,
        }
        lengths = {}
        for name, arr in waves.items():
            a = np.asarray(arr)
            if a.ndim != 1:
                raise ValueError(f"Канал '{name}' должен быть 1-D массивом, "
                                 f"получено ndim={a.ndim}")
            if a.size == 0:
                raise ValueError(f"Канал '{name}' пустой")
            lengths[name] = a.size

        unique_lengths = set(lengths.values())
        if len(unique_lengths) != 1:
            raise ValueError(
                f"Рассинхрон длин волновых каналов: {lengths}"
            )


# ── Признаки ─────────────────────────────────────────────────────────────────────
# Канонический порядок признаков. to_vector() обязан следовать ему.
FEATURE_NAMES: list[str] = [
    "i_rms",            # действующее значение тока, А
    "v_rms",            # действующее значение напряжения, В
    "p_real_w",         # активная мощность, Вт
    "power_factor",     # коэффициент мощности
    "current_thd",      # суммарный коэффициент гармоник тока
    "vib_rms",          # СКЗ виброускорения, g
    "vib_kurtosis",     # эксцесс вибросигнала
    "vib_dom_freq",     # доминирующая частота вибрации, Гц
    "vib_dom_amp",      # амплитуда на доминирующей частоте
    "temp_mean",        # средняя температура корпуса, °C
    "temp_slope",       # тренд температуры, °C/с
    "airflow_mean",     # средний поток воздуха, м3/мин
    "airflow_per_amp",  # поток воздуха на ампер тока (эффективность охлаждения)
]


@dataclass
class Features:
    """Скалярные признаки, извлечённые из :class:`Window`.

    Порядок полей совпадает с :data:`FEATURE_NAMES`, что гарантирует
    воспроизводимость :meth:`to_vector`.
    """

    i_rms: float
    v_rms: float
    p_real_w: float
    power_factor: float
    current_thd: float
    vib_rms: float
    vib_kurtosis: float
    vib_dom_freq: float
    vib_dom_amp: float
    temp_mean: float
    temp_slope: float
    airflow_mean: float
    airflow_per_amp: float

    def to_vector(self) -> np.ndarray:
        """Вернуть признаки как 1-D массив в порядке :data:`FEATURE_NAMES`."""
        return np.array([getattr(self, name) for name in FEATURE_NAMES],
                        dtype=float)


# ── Результат оценки КПД ──────────────────────────────────────────────────────────
@dataclass
class EfficiencyResult:
    """Оценка энергоэффективности относительно базовой линии."""

    eta: float           # текущий КПД (полезная / потреблённая)
    baseline_eta: float  # базовый КПД здорового оборудования
    deviation: float     # относительное отклонение от базовой линии
    p_in_w: float        # потреблённая (входная) мощность, Вт
    p_useful_w: float    # полезная мощность (прокси), Вт


# ── Диагноз ──────────────────────────────────────────────────────────────────────
@dataclass
class Diagnosis:
    """Результат детектора аномалий и классификатора неисправности."""

    is_anomaly: bool        # обнаружена ли аномалия
    anomaly_score: float    # ненормированная оценка аномальности
    fault: FaultLabel       # предсказанный сценарий
    confidence: float       # уверенность классификатора [0..1]


# ── Экономическая оценка ──────────────────────────────────────────────────────────
@dataclass
class Impact:
    """Денежная и экологическая оценка скрытых потерь энергии."""

    extra_power_w: float    # избыточная потребляемая мощность, Вт
    annual_kwh: float       # годовой перерасход, кВт·ч
    annual_cost: float      # годовая стоимость потерь
    annual_co2_kg: float    # годовой выброс CO2, кг
    currency: str           # код валюты, например "KRW"


# ── Итоговый отчёт ────────────────────────────────────────────────────────────────
@dataclass
class Report:
    """Полный отчёт диагностики за одно окно."""

    timestamp: float
    features: Features
    efficiency: EfficiencyResult
    diagnosis: Diagnosis
    impact: Impact

    def to_dict(self) -> dict:
        """Полная сериализация в простой dict (Enum -> str, dataclass -> dict).

        Пригодно для JSON: вложенные dataclass-ы разворачиваются,
        :class:`FaultLabel` сериализуется в строку.
        """
        data = asdict(self)
        # asdict оставляет Enum как объект — приводим к строке.
        data["diagnosis"]["fault"] = self.diagnosis.fault.value
        return data
