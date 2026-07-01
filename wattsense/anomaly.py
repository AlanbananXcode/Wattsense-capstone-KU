"""
wattsense.anomaly
=================

Детектор аномалий поверх sklearn :class:`~sklearn.ensemble.IsolationForest`.
Обучается ТОЛЬКО на нормальных окнах и помечает отклонения от штатного режима.

Замечание по архитектуре. IsolationForest хорошо ловит многомерные и
шумовые отклонения (FILTER_CLOG, ROTOR_IMBALANCE), но плохо экстраполирует:
чисто одномерный сдвиг далеко за пределы нормального разброса (COOLING_FAULT —
растёт только температура) теряется среди прочих признаков. Поэтому поверх леса
работает статистический «сторож новизны» по z-оценке, единообразно по всем
признакам: на ``fit`` запоминаются среднее ``mu`` и СКО ``sigma`` каждого
признака, а окно считается новым, если ``max_i |(x_i - mu_i) / sigma_i| > k``.
Каналы с естественным разбросом при этом почти не срабатывают сами по себе.

Итоговая метка ``is_anomaly`` — объединение двух сигналов: лес дал ``-1`` ИЛИ
сторож превысил порог. Непрерывная ``anomaly_score`` — комбинированная:
``max(score_IF, max|z| / k)``, где ``score_IF`` — инвертированная
``decision_function`` (больше = аномальнее). Так окно, пойманное только
сторожем, тоже получает высокий score, а не низкий лесной.
"""

from __future__ import annotations

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from wattsense.contracts import Features
from wattsense.config import Settings


_RANDOM_STATE = 42
# Малый джиттер в масштабированном пространстве убирает вырожденность признаков
# с нулевой дисперсией, давая IsolationForest рабочий диапазон для расщепления.
# Заодно моделирует шум реальных датчиков. Детерминирован — fit воспроизводим.
_FIT_JITTER = 1e-2
# Порог сторожа новизны в единицах σ нормального распределения признака.
# На норме max|z|≈4, у отказов ≥90 — порог 6 даёт нулевые ложные срабатывания.
_NOVELTY_K = 6.0
# Пол СКО: защита от деления на ноль для признаков без разброса в норме.
_SIGMA_FLOOR = 1e-9


class AnomalyDetector:
    """Обёртка над IsolationForest + статистический сторож новизны.

    Конвейер: :class:`StandardScaler` -> :class:`IsolationForest`. Параллельно
    по нормальным данным запоминаются ``mu``/``sigma`` каждого признака, и окно
    с z-отклонением выше ``k`` помечается новым. Доля аномалий леса берётся из
    ``settings.anomaly_contamination``. ``anomaly_score`` комбинированная и
    нормирована так, что большее значение = аномальнее.
    """

    def __init__(self, settings: Settings) -> None:
        """:param settings: конфигурация; используется ``anomaly_contamination``."""
        self._settings = settings
        self._scaler: StandardScaler | None = None
        self._model: IsolationForest | None = None
        # параметры сторожа новизны (по всем признакам единообразно)
        self._mu: np.ndarray | None = None      # средние признаков в норме
        self._sigma: np.ndarray | None = None    # СКО признаков в норме (с полом)
        self._k: float = _NOVELTY_K              # порог z в единицах σ

    # ── Обучение ─────────────────────────────────────────────────────────────
    def fit(self, normal: list[Features]) -> None:
        """Обучить детектор на нормальных окнах.

        :param normal: признаки окон в штатном режиме (только NORMAL).
        :raises ValueError: если список пуст.
        """
        if not normal:
            raise ValueError("AnomalyDetector.fit: пустой список нормальных окон")

        X = np.vstack([f.to_vector() for f in normal])
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        # снимаем вырожденность нулевой дисперсии детерминированным джиттером
        jitter = np.random.default_rng(_RANDOM_STATE).normal(
            0.0, _FIT_JITTER, size=Xs.shape)
        Xs = Xs + jitter
        self._model = IsolationForest(
            contamination=self._settings.anomaly_contamination,
            random_state=_RANDOM_STATE,
        ).fit(Xs)

        # параметры сторожа: среднее и СКО по каждому признаку (с защитой от 0)
        self._mu = X.mean(axis=0)
        sigma = X.std(axis=0)
        self._sigma = np.where(sigma < _SIGMA_FLOOR, _SIGMA_FLOOR, sigma)

    # ── Оценка ───────────────────────────────────────────────────────────────
    def score(self, features: Features) -> tuple[bool, float]:
        """Оценить окно на аномальность.

        ``is_anomaly`` = (IsolationForest дал ``-1``) ИЛИ (``max|z| > k``).
        ``anomaly_score`` = ``max(score_IF, max|z| / k)`` — больше = аномальнее.

        :param features: признаки окна.
        :returns: ``(is_anomaly, anomaly_score)``.
        :raises RuntimeError: если детектор ещё не обучен.
        """
        if self._model is None or self._scaler is None or self._mu is None:
            raise RuntimeError(
                "AnomalyDetector не обучен: вызовите fit() перед score()"
            )

        x = features.to_vector()
        xs = self._scaler.transform(x.reshape(1, -1))

        # IsolationForest: decision_function больше = нормальнее, инвертируем.
        score_if = float(-self._model.decision_function(xs)[0])
        forest_flag = bool(self._model.predict(xs)[0] == -1)

        # сторож новизны: единообразная z-оценка по всем признакам
        max_abs_z = float(np.max(np.abs((x - self._mu) / self._sigma)))
        novelty_flag = bool(max_abs_z > self._k)

        # комбинированная оценка: max|z| приводим к шкале порога делением на k
        anomaly_score = max(score_if, max_abs_z / self._k)

        return (forest_flag or novelty_flag), anomaly_score

    # ── Состояние ────────────────────────────────────────────────────────────
    @property
    def is_fitted(self) -> bool:
        """Обучён ли детектор."""
        return self._model is not None

    # ── Сериализация ─────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Сохранить scaler, IsolationForest и параметры сторожа через joblib."""
        joblib.dump({
            "scaler": self._scaler,
            "model": self._model,
            "settings": self._settings,
            "mu": self._mu,
            "sigma": self._sigma,
            "k": self._k,
        }, path)

    @staticmethod
    def load(path: str) -> "AnomalyDetector":
        """Загрузить детектор (scaler + лес + параметры сторожа) из файла."""
        data = joblib.load(path)
        det = AnomalyDetector(data["settings"])
        det._scaler = data["scaler"]
        det._model = data["model"]
        det._mu = data["mu"]
        det._sigma = data["sigma"]
        det._k = data["k"]
        return det
