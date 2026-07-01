"""
wattsense.sources
=================

Взаимозаменяемые источники окон измерений за единым интерфейсом
:class:`SensorSource`: синтетика, воспроизведение записей, реальное железо.
"""

from .base import SensorSource
from .synthetic_source import SyntheticSource
from .replay_source import ReplaySource, save_windows
from .hardware_source import HardwareSource

__all__ = [
    "SensorSource",
    "SyntheticSource",
    "ReplaySource",
    "HardwareSource",
    "save_windows",
]
