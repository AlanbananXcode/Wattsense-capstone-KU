"""
wattsense.efficiency
====================

Центральная техническая часть проекта: расчёт КПД и установление базовой
линии «нормы» для конкретной машины.

КПД оценивается как отношение прокси полезной работы (поток воздуха для
вентиляционной нагрузки) к потреблённой электрической мощности.
:class:`BaselineModel` учит «что значит эффективно» по набору нормальных окон.
"""

from __future__ import annotations

import numpy as np
import joblib

from wattsense.contracts import Features, EfficiencyResult
from wattsense.config import Settings


_EPS = 1e-12


def compute_efficiency(features: Features, settings: Settings,
                       baseline_eta: float) -> EfficiencyResult:
    """Оценить КПД окна относительно базовой линии нормы.

    Допущения:

    * **Входная мощность.** При ``settings.phase == 1`` входной мощностью
      считается ``features.p_real_w`` напрямую. При ``settings.phase == 3``
      значение умножается на ``sqrt(3)`` — мы работаем с линейными величинами,
      и трёхфазная активная мощность по линейным замерам кратна ``sqrt(3)``.
    * **Полезная мощность.** Для вентиляционной нагрузки полезная работа
      пропорциональна потоку воздуха: ``airflow_mean * useful_power_coeff``.
      Коэффициент ``useful_power_coeff`` калибруется по данным со стенда и
      по умолчанию равен 1.0 (см. :class:`~wattsense.config.Settings`).

    :param features: признаки окна.
    :param settings: конфигурация (число фаз, калибровочный коэффициент).
    :param baseline_eta: базовый КПД здоровой машины (см. :class:`BaselineModel`).
    :returns: :class:`EfficiencyResult` с КПД, отклонением и мощностями.
    """
    p_in_w = features.p_real_w
    if settings.phase == 3:
        p_in_w *= float(np.sqrt(3.0))

    p_useful_w = features.airflow_mean * settings.useful_power_coeff

    if abs(p_in_w) > _EPS:
        eta = float(np.clip(p_useful_w / p_in_w, 0.0, 1.0))
    else:
        eta = 0.0

    if abs(baseline_eta) > _EPS:
        deviation = (baseline_eta - eta) / baseline_eta
    else:
        deviation = 0.0

    return EfficiencyResult(
        eta=eta,
        baseline_eta=baseline_eta,
        deviation=deviation,
        p_in_w=p_in_w,
        p_useful_w=p_useful_w,
    )


class BaselineModel:
    """Базовая линия «нормы» КПД для конкретной машины.

    Обучается по нормальным окнам: сырое ``eta = clip(p_useful / p_in)``
    собирается по всем окнам, медиана берётся как :attr:`baseline_eta`,
    нижний квантиль — как граница допустимой нормы (порог).
    """

    def __init__(self, low_quantile: float = 0.10) -> None:
        """:param low_quantile: квантиль нижней границы нормы (по умолчанию 10-й перцентиль)."""
        self.low_quantile = low_quantile
        self._baseline_eta: float | None = None
        self._lower_bound: float | None = None

    # ── Обучение ─────────────────────────────────────────────────────────────
    def fit(self, normal_features: list[Features], settings: Settings) -> None:
        """Оценить базовую линию по списку нормальных окон.

        Для каждого окна считается сырое ``eta`` (через временный
        ``baseline_eta = 1.0``), затем :attr:`baseline_eta` = медиана этих eta,
        а :attr:`lower_bound` = заданный квантиль.

        :param normal_features: признаки окон в состоянии «норма».
        :param settings: конфигурация расчёта КПД.
        :raises ValueError: если список пуст.
        """
        if not normal_features:
            raise ValueError("BaselineModel.fit: пустой список нормальных окон")

        etas = np.array([
            compute_efficiency(f, settings, baseline_eta=1.0).eta
            for f in normal_features
        ], dtype=float)

        self._baseline_eta = float(np.median(etas))
        self._lower_bound = float(np.quantile(etas, self.low_quantile))

    # ── Состояние ────────────────────────────────────────────────────────────
    @property
    def is_fitted(self) -> bool:
        """Обучена ли модель."""
        return self._baseline_eta is not None

    @property
    def baseline_eta(self) -> float:
        """Базовый КПД здоровой машины (медиана нормальных окон).

        :raises RuntimeError: если модель ещё не обучена.
        """
        if self._baseline_eta is None:
            raise RuntimeError(
                "BaselineModel не обучена: вызовите fit() перед обращением "
                "к baseline_eta"
            )
        return self._baseline_eta

    @property
    def lower_bound(self) -> float:
        """Нижняя граница нормы КПД (квантиль нормальных окон).

        :raises RuntimeError: если модель ещё не обучена.
        """
        if self._lower_bound is None:
            raise RuntimeError(
                "BaselineModel не обучена: вызовите fit() перед обращением "
                "к lower_bound"
            )
        return self._lower_bound

    # ── Сериализация ─────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Сохранить модель в файл через joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "BaselineModel":
        """Загрузить модель из файла через joblib."""
        model = joblib.load(path)
        if not isinstance(model, BaselineModel):
            raise TypeError(f"Файл {path!r} не содержит BaselineModel")
        return model
