"""Тесты источников сигнала. Данные — через synthetic; round-trip через npz."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_window
from wattsense.sources import (
    SyntheticSource, ReplaySource, HardwareSource, save_windows,
)


def _settings() -> Settings:
    return Settings(fs_hz=2000.0, window_s=0.5)


# ── SyntheticSource ───────────────────────────────────────────────────────────────
def test_synthetic_source_yields_valid_windows():
    s = _settings()
    n = int(s.fs_hz * s.window_s)
    with SyntheticSource([FaultLabel.NORMAL], s, seed=1) as src:
        for _ in range(3):
            win = src.read_window()
            win.validate()
            assert win.current.shape == (n,)
            assert win.voltage.shape == (n,)
            assert win.vibration.shape == (n,)


def test_synthetic_source_cycles_through_labels():
    s = _settings()
    labels = [FaultLabel.NORMAL, FaultLabel.FILTER_CLOG, FaultLabel.COOLING_FAULT]
    src = SyntheticSource(labels, s, seed=5)
    got = [src.read_window().label for _ in range(7)]
    expected = [labels[i % len(labels)] for i in range(7)]
    assert got == expected


def test_synthetic_source_is_reproducible():
    s = _settings()
    a = SyntheticSource([FaultLabel.NORMAL], s, seed=42).read_window()
    b = SyntheticSource([FaultLabel.NORMAL], s, seed=42).read_window()
    assert np.array_equal(a.current, b.current)


def test_empty_labels_raises():
    with pytest.raises(ValueError):
        SyntheticSource([], _settings(), seed=0)


# ── ReplaySource round-trip ───────────────────────────────────────────────────────
def test_save_replay_roundtrip(tmp_path):
    s = _settings()
    originals = [
        generate_window(FaultLabel.NORMAL, s, seed=1),
        generate_window(FaultLabel.FILTER_CLOG, s, seed=2),
        generate_window(FaultLabel.ROTOR_IMBALANCE, s, seed=3),
    ]
    dir_path = str(tmp_path / "rec")
    save_windows(originals, dir_path)

    replayed = []
    with ReplaySource(dir_path, s) as src:
        for _ in range(len(originals)):
            replayed.append(src.read_window())

    assert len(replayed) == len(originals)
    for orig, rep in zip(originals, replayed):
        assert np.array_equal(orig.current, rep.current)
        assert np.array_equal(orig.voltage, rep.voltage)
        assert np.array_equal(orig.vibration, rep.vibration)
        assert orig.fs_hz == rep.fs_hz
        assert orig.temp_c == rep.temp_c
        assert orig.airflow_cmm == rep.airflow_cmm
        assert orig.rpm == rep.rpm
        assert orig.label == rep.label


def test_replay_preserves_order(tmp_path):
    s = _settings()
    labels = [FaultLabel.NORMAL, FaultLabel.COOLING_FAULT, FaultLabel.FILTER_CLOG]
    originals = [generate_window(lbl, s, seed=i) for i, lbl in enumerate(labels)]
    dir_path = str(tmp_path / "rec")
    save_windows(originals, dir_path)

    with ReplaySource(dir_path, s) as src:
        got = [src.read_window().label for _ in range(len(labels))]
    assert got == labels


def test_replay_raises_stopiteration_when_exhausted(tmp_path):
    s = _settings()
    originals = [generate_window(FaultLabel.NORMAL, s, seed=0)]
    dir_path = str(tmp_path / "rec")
    save_windows(originals, dir_path)

    with ReplaySource(dir_path, s) as src:
        src.read_window()  # единственная запись
        with pytest.raises(StopIteration):
            src.read_window()


def test_replay_handles_missing_label(tmp_path):
    s = _settings()
    win = generate_window(FaultLabel.NORMAL, s, seed=0)
    win.label = None  # окно без метки
    dir_path = str(tmp_path / "rec")
    save_windows([win], dir_path)

    with ReplaySource(dir_path, s) as src:
        rep = src.read_window()
    assert rep.label is None


# ── HardwareSource ────────────────────────────────────────────────────────────────
def test_hardware_source_not_implemented():
    src = HardwareSource(_settings())
    with pytest.raises(NotImplementedError):
        src.read_window()
