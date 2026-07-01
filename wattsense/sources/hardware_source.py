"""
wattsense.sources.hardware_source
=================================

Каркас источника для реального оборудования (Raspberry Pi). Драйверы датчиков
будут добавлены, когда приедет железо; пока это точка стыковки интерфейса.
"""

from __future__ import annotations

from wattsense.contracts import Window
from wattsense.config import Settings

from .base import SensorSource


class HardwareSource(SensorSource):
    """Источник окон с физических датчиков Raspberry Pi (заготовка).

    Намеренно не импортирует железные библиотеки и не содержит драйверов —
    это контракт, который будет реализован при поступлении оборудования.
    """

    def __init__(self, settings: Settings) -> None:
        """:param settings: конфигурация съёма (частота, окно, число фаз)."""
        self._settings = settings

    def read_window(self) -> Window:
        """Прочитать окно с физических датчиков.

        :raises NotImplementedError: всегда — драйверы железа ещё не подключены.
        """
        # TODO: чтение АЦП тока (датчик тока / трансформатор) за окно
        #       длиной int(settings.fs_hz * settings.window_s).
        # TODO: чтение АЦП напряжения (делитель / трансформатор напряжения).
        # TODO: чтение вибрации с IMU/акселерометра (например, по I2C/SPI).
        # TODO: чтение температуры корпуса (термодатчик, медленный канал).
        # TODO: чтение потока воздуха (анемометр/датчик расхода, медленный канал).
        # TODO: при наличии тахометра — измерение rpm.
        # TODO: собрать и вернуть Window(...).
        raise NotImplementedError(
            "HardwareSource: драйверы датчиков Raspberry Pi будут добавлены "
            "при поступлении оборудования."
        )
