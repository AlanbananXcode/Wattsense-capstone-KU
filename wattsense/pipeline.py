"""
wattsense.pipeline
==================

Оркестратор диагностики: связывает все блоки в единый поток
``сигнал → признаки → КПД → аномалия → причина → деньги`` и собирает
:class:`~wattsense.contracts.Report`.

Здесь же — единственное место, где межоконный тренд температуры (``temp_slope``)
становится ненулевым: по серии окон он оценивается линейной аппроксимацией
буфера температур.
"""

from __future__ import annotations

import os
import time
import dataclasses

import numpy as np

from wattsense.contracts import (
    Window, Features, FaultLabel, Diagnosis, Report,
)
from wattsense.config import Settings
from wattsense.features import extract_features
from wattsense.efficiency import compute_efficiency, BaselineModel
from wattsense.impact import estimate_impact
from wattsense.anomaly import AnomalyDetector
from wattsense.classifier import FaultClassifier
from wattsense.sources import SensorSource


# имена файлов компонентов внутри каталога модели
_BASELINE_FILE = "baseline.joblib"
_DETECTOR_FILE = "detector.joblib"
_CLASSIFIER_FILE = "classifier.joblib"


class DiagnosticPipeline:
    """Единый конвейер диагностики энергоэффективности.

    Объединяет обученные :class:`BaselineModel`, :class:`AnomalyDetector` и
    :class:`FaultClassifier` и превращает окно измерений в :class:`Report`.
    """

    def __init__(self, settings: Settings, baseline: BaselineModel,
                 detector: AnomalyDetector, classifier: FaultClassifier) -> None:
        """:param settings: конфигурация проекта.
        :param baseline: обученная базовая линия КПД.
        :param detector: обученный детектор аномалий.
        :param classifier: обученный классификатор причин.
        """
        self._settings = settings
        self._baseline = baseline
        self._detector = detector
        self._classifier = classifier

    # ── Обучение ─────────────────────────────────────────────────────────────
    @classmethod
    def train(cls, dataset: list[Window], settings: Settings) -> "DiagnosticPipeline":
        """Обучить все компоненты на размеченном наборе окон.

        :param dataset: размеченные окна (с ``window.label``).
        :param settings: конфигурация проекта.
        :returns: собранный обученный конвейер.
        :raises ValueError: если в наборе нет окон NORMAL.
        """
        all_features = [extract_features(w, settings) for w in dataset]
        all_labels = [w.label for w in dataset]

        normal_features = [
            f for f, w in zip(all_features, dataset)
            if w.label == FaultLabel.NORMAL
        ]
        if not normal_features:
            raise ValueError(
                "DiagnosticPipeline.train: в наборе нет окон NORMAL"
            )

        baseline = BaselineModel()
        baseline.fit(normal_features, settings)

        detector = AnomalyDetector(settings)
        detector.fit(normal_features)

        classifier = FaultClassifier(settings)
        classifier.fit(all_features, all_labels)

        return cls(settings, baseline, detector, classifier)

    # ── Одно окно ────────────────────────────────────────────────────────────
    def run_once(self, window: Window, timestamp: float | None = None) -> Report:
        """Продиагностировать одно окно и собрать отчёт.

        :param window: окно измерений.
        :param timestamp: метка времени; при ``None`` берётся ``time.time()``.
        :returns: полный :class:`Report`.
        """
        features = extract_features(window, self._settings)
        return self._diagnose(features, timestamp)

    def _diagnose(self, features: Features,
                  timestamp: float | None) -> Report:
        """Общее ядро диагностики по уже извлечённым признакам.

        Замечание про ``temp_slope``. Детектор и классификатор обучены на
        пооконных признаках, где ``temp_slope`` всегда 0 (тренд по одиночному
        окну не определён). Поэтому модели оцениваются на признаках с
        обнулённым ``temp_slope`` — иначе межоконный наклон, проставленный в
        :meth:`run_stream`, оказался бы вне обучающего распределения и
        z-сторож новизны срабатывал бы на каждом окне. Сам наклон сохраняется
        в признаках отчёта как информативный кросс-оконный сигнал тренда.
        """
        efficiency = compute_efficiency(
            features, self._settings, self._baseline.baseline_eta)

        model_features = dataclasses.replace(features, temp_slope=0.0)
        is_anomaly, score = self._detector.score(model_features)
        if is_anomaly:
            fault, confidence = self._classifier.predict(model_features)
        else:
            fault, confidence = FaultLabel.NORMAL, 1.0

        diagnosis = Diagnosis(
            is_anomaly=is_anomaly, anomaly_score=score,
            fault=fault, confidence=confidence,
        )
        impact = estimate_impact(efficiency, self._settings)

        if timestamp is None:
            timestamp = time.time()
        return Report(
            timestamp=timestamp, features=features,
            efficiency=efficiency, diagnosis=diagnosis, impact=impact,
        )

    # ── Поток окон ───────────────────────────────────────────────────────────
    def run_stream(self, source: SensorSource, n: int) -> list[Report]:
        """Продиагностировать до ``n`` окон из источника как временной ряд.

        Между окнами ведётся буфер температур; перед диагностикой каждого окна
        ``temp_slope`` пересчитывается как наклон температуры по времени
        (линейная аппроксимация буфера, шаг = ``settings.window_s``, °C/с) и
        подменяется через :func:`dataclasses.replace`. Это единственное место,
        где ``temp_slope`` становится ненулевым.

        :param source: источник окон (контекст-менеджер).
        :param n: максимум окон для обработки; чтение прекращается на
            ``StopIteration`` раньше, если источник конечен.
        :returns: список отчётов в порядке чтения.
        """
        reports: list[Report] = []
        temp_buffer: list[float] = []
        dt = self._settings.window_s

        with source as src:
            for i in range(n):
                try:
                    window = src.read_window()
                except StopIteration:
                    break

                features = extract_features(window, self._settings)
                temp_buffer.append(features.temp_mean)
                slope = self._temp_slope(temp_buffer, dt)
                features = dataclasses.replace(features, temp_slope=slope)

                reports.append(self._diagnose(features, timestamp=i * dt))

        return reports

    @staticmethod
    def _temp_slope(temp_buffer: list[float], dt: float) -> float:
        """Наклон температуры по времени (°C/с) по буферу окон.

        :param temp_buffer: история средних температур по окнам.
        :param dt: шаг по времени между окнами, с.
        :returns: наклон линейной аппроксимации; 0.0 для одного окна.
        """
        if len(temp_buffer) < 2:
            return 0.0
        t = np.arange(len(temp_buffer), dtype=float) * dt
        # polyfit степени 1: коэффициент при t — наклon °C/с
        slope = float(np.polyfit(t, np.asarray(temp_buffer, dtype=float), 1)[0])
        return slope

    # ── Сериализация ─────────────────────────────────────────────────────────
    def save(self, dir_path: str) -> None:
        """Сохранить все компоненты в каталог (каждый своим save).

        :param dir_path: каталог назначения (создаётся при необходимости).
        """
        os.makedirs(dir_path, exist_ok=True)
        self._baseline.save(os.path.join(dir_path, _BASELINE_FILE))
        self._detector.save(os.path.join(dir_path, _DETECTOR_FILE))
        self._classifier.save(os.path.join(dir_path, _CLASSIFIER_FILE))

    @classmethod
    def load(cls, dir_path: str, settings: Settings) -> "DiagnosticPipeline":
        """Загрузить конвейер из каталога с сохранёнными компонентами.

        :param dir_path: каталог, созданный :meth:`save`.
        :param settings: конфигурация проекта.
        :returns: восстановленный конвейер.
        """
        baseline = BaselineModel.load(os.path.join(dir_path, _BASELINE_FILE))
        detector = AnomalyDetector.load(os.path.join(dir_path, _DETECTOR_FILE))
        classifier = FaultClassifier.load(os.path.join(dir_path, _CLASSIFIER_FILE))
        return cls(settings, baseline, detector, classifier)
