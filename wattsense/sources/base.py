"""
wattsense.sources.base
======================

Абстракция источника измерений. Пайплайн работает с :class:`SensorSource`
и не зависит от происхождения данных (синтетика / запись / железо).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from wattsense.contracts import Window


class SensorSource(ABC):
    """Базовый интерфейс источника окон измерений.

    Источник может требовать инициализации ресурсов (файлы, шина датчиков);
    для этого предусмотрены :meth:`open`/:meth:`close` и протокол контекстного
    менеджера.
    """

    @abstractmethod
    def read_window(self) -> Window:
        """Прочитать следующее окно измерений.

        :raises StopIteration: если источник конечен и записи исчерпаны.
        """
        raise NotImplementedError

    def open(self) -> None:
        """Подготовить источник к чтению (по умолчанию — ничего)."""
        return None

    def close(self) -> None:
        """Освободить ресурсы источника (по умолчанию — ничего)."""
        return None

    def __enter__(self) -> "SensorSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
        return None
