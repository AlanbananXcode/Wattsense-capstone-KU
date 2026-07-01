"""
wattsense.sources.replay_source
===============================

Запись и воспроизведение окон через формат ``.npz`` (numpy). В отличие от CSV,
npz хранит волновые массивы нативно, поэтому round-trip окна точный.
"""

from __future__ import annotations

import os
import glob

import numpy as np

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings

from .base import SensorSource


# строка-заглушка для отсутствующей метки в npz
_NO_LABEL = ""


def save_windows(windows: list[Window], dir_path: str) -> None:
    """Сохранить окна в каталог по одному ``.npz`` на окно.

    Волновые каналы пишутся массивами, скаляры (``fs_hz``, ``temp_c``,
    ``airflow_cmm``, ``rpm``) — нулевыми массивами, ``label`` — строкой.
    Имена файлов с нулевым паддингом (``win_0000.npz``) сохраняют порядок.

    :param windows: окна для записи.
    :param dir_path: каталог назначения (создаётся при необходимости).
    """
    os.makedirs(dir_path, exist_ok=True)
    for i, win in enumerate(windows):
        rpm = np.nan if win.rpm is None else float(win.rpm)
        label = win.label.value if win.label is not None else _NO_LABEL
        path = os.path.join(dir_path, f"win_{i:04d}.npz")
        np.savez(
            path,
            current=np.asarray(win.current, dtype=float),
            voltage=np.asarray(win.voltage, dtype=float),
            vibration=np.asarray(win.vibration, dtype=float),
            fs_hz=np.asarray(win.fs_hz, dtype=float),
            temp_c=np.asarray(win.temp_c, dtype=float),
            airflow_cmm=np.asarray(win.airflow_cmm, dtype=float),
            rpm=np.asarray(rpm, dtype=float),
            label=np.asarray(label),
        )


class ReplaySource(SensorSource):
    """Источник, воспроизводящий ранее записанные окна из каталога ``.npz``."""

    def __init__(self, dir_path: str, settings: Settings) -> None:
        """:param dir_path: каталог с файлами ``win_*.npz``.
        :param settings: конфигурация (для совместимости интерфейса).
        """
        self._dir_path = dir_path
        self._settings = settings
        self._files: list[str] = []
        self._index = 0

    def open(self) -> None:
        """Считать и отсортировать список записей каталога."""
        pattern = os.path.join(self._dir_path, "win_*.npz")
        self._files = sorted(glob.glob(pattern))
        self._index = 0

    def read_window(self) -> Window:
        """Реконструировать следующее окно из записи.

        :raises StopIteration: когда записи каталога исчерпаны.
        """
        if self._index >= len(self._files):
            raise StopIteration("ReplaySource: записи исчерпаны")

        path = self._files[self._index]
        self._index += 1

        with np.load(path, allow_pickle=False) as data:
            rpm_val = float(data["rpm"])
            rpm = None if np.isnan(rpm_val) else rpm_val

            label_str = str(data["label"])
            label = FaultLabel(label_str) if label_str != _NO_LABEL else None

            return Window(
                fs_hz=float(data["fs_hz"]),
                current=np.asarray(data["current"], dtype=float),
                voltage=np.asarray(data["voltage"], dtype=float),
                vibration=np.asarray(data["vibration"], dtype=float),
                temp_c=float(data["temp_c"]),
                airflow_cmm=float(data["airflow_cmm"]),
                rpm=rpm,
                label=label,
            )
