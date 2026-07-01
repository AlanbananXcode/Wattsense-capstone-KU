"""
wattsense.sources.synthetic_source
==================================

Источник, генерирующий окна синтетически. Используется для разработки и
демонстрации до появления реального оборудования.
"""

from __future__ import annotations

import numpy as np

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_window

from .base import SensorSource


class SyntheticSource(SensorSource):
    """Источник окон поверх :func:`wattsense.synthetic.generate_window`.

    На каждый вызов :meth:`read_window` берётся следующая метка из ``labels``
    (циклически) и генерируется окно с производным от ``seed`` зерном —
    последовательность полностью воспроизводима.
    """

    def __init__(self, labels: list[FaultLabel], settings: Settings,
                 seed: int | None = None) -> None:
        """:param labels: метки сценариев, обходятся по кругу.
        :param settings: конфигурация съёма.
        :param seed: общий seed; при заданном значении выдача воспроизводима.
        :raises ValueError: если список меток пуст.
        """
        if not labels:
            raise ValueError("SyntheticSource: список labels пуст")
        self._labels = list(labels)
        self._settings = settings
        # Детерминированная последовательность зёрен для отдельных окон.
        self._seed_rng = np.random.default_rng(seed)
        self._index = 0

    def read_window(self) -> Window:
        """Сгенерировать очередное окно по циклической метке."""
        label = self._labels[self._index % len(self._labels)]
        self._index += 1
        window_seed = int(self._seed_rng.integers(0, 2**31 - 1))
        return generate_window(label, self._settings, seed=window_seed)
