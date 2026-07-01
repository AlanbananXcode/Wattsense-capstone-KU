"""Тесты оркестратора. Данные — synthetic.generate_dataset + SyntheticSource."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import Window, FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_dataset, generate_window
from wattsense.sources import SyntheticSource, SensorSource
from wattsense.pipeline import DiagnosticPipeline


def _settings() -> Settings:
    return Settings(fs_hz=2000.0, window_s=0.5)


def _trained(settings: Settings, n_per_class: int = 60, seed: int = 1):
    dataset = generate_dataset(n_per_class, settings, seed=seed)
    return DiagnosticPipeline.train(dataset, settings)


# вспомогательный источник: проигрывает заранее заданный список окон
class _ListSource(SensorSource):
    def __init__(self, windows: list[Window]):
        self._windows = windows
        self._i = 0

    def read_window(self) -> Window:
        if self._i >= len(self._windows):
            raise StopIteration
        w = self._windows[self._i]
        self._i += 1
        return w


# ── Обучение и поток нормы ─────────────────────────────────────────────────────────
def test_train_and_normal_stream_low_cost():
    s = _settings()
    pipe = _trained(s)

    normal_reports = pipe.run_stream(SyntheticSource([FaultLabel.NORMAL], s, seed=100), n=40)
    assert len(normal_reports) == 40

    anomaly_rate = np.mean([r.diagnosis.is_anomaly for r in normal_reports])
    assert anomaly_rate < 0.2

    # «Близкий к нулю» — относительно реального отказа: базовая линия берёт
    # медиану нормальных КПД, поэтому шум датчиков около медианы даёт лишь
    # пренебрежимый перерасход (на порядки меньше, чем у засора фильтра).
    fault_reports = pipe.run_stream(SyntheticSource([FaultLabel.FILTER_CLOG], s, seed=200), n=40)
    normal_cost = np.mean([r.impact.annual_cost for r in normal_reports])
    fault_cost = np.mean([r.impact.annual_cost for r in fault_reports])
    assert normal_cost < 0.1 * fault_cost


# ── Одно окно с засором ────────────────────────────────────────────────────────────
def test_run_once_filter_clog():
    s = _settings()
    pipe = _trained(s)

    correct = 0
    runs = 15
    for i in range(runs):
        win = generate_window(FaultLabel.FILTER_CLOG, s, seed=9000 + i)
        report = pipe.run_once(win)
        assert report.diagnosis.is_anomaly is True
        assert report.impact.annual_cost > 0.0
        if report.diagnosis.fault == FaultLabel.FILTER_CLOG:
            correct += 1
    assert correct / runs > 0.5


# ── Кросс-оконный тренд температуры ────────────────────────────────────────────────
def test_rising_temperature_yields_positive_slope():
    s = _settings()
    pipe = _trained(s)

    # серия окон с растущей температурой корпуса
    windows = []
    for i in range(6):
        w = generate_window(FaultLabel.NORMAL, s, seed=300 + i)
        w.temp_c = 40.0 + 3.0 * i  # монотонный рост
        windows.append(w)

    reports = pipe.run_stream(_ListSource(windows), n=6)
    slopes = [r.features.temp_slope for r in reports]
    assert any(sl > 0.0 for sl in slopes)
    # к концу ряда наклон уверенно положительный
    assert slopes[-1] > 0.0


# ── Сериализация Report ────────────────────────────────────────────────────────────
def test_report_to_dict_serializes():
    s = _settings()
    pipe = _trained(s)
    win = generate_window(FaultLabel.COOLING_FAULT, s, seed=555)
    report = pipe.run_once(win)
    data = report.to_dict()
    assert isinstance(data, dict)
    assert isinstance(data["diagnosis"]["fault"], str)


# ── save / load ────────────────────────────────────────────────────────────────────
def test_save_load_identical_predictions(tmp_path):
    s = _settings()
    pipe = _trained(s)

    probe = [generate_window(lbl, s, seed=4000 + i)
             for i, lbl in enumerate(
                 [FaultLabel.NORMAL, FaultLabel.FILTER_CLOG,
                  FaultLabel.ROTOR_IMBALANCE, FaultLabel.COOLING_FAULT] * 3)]
    before = [pipe.run_once(w, timestamp=0.0) for w in probe]

    dir_path = str(tmp_path / "model")
    pipe.save(dir_path)
    loaded = DiagnosticPipeline.load(dir_path, s)
    after = [loaded.run_once(w, timestamp=0.0) for w in probe]

    for b, a in zip(before, after):
        assert b.diagnosis.is_anomaly == a.diagnosis.is_anomaly
        assert b.diagnosis.fault == a.diagnosis.fault
        assert b.diagnosis.anomaly_score == pytest.approx(a.diagnosis.anomaly_score)
        assert b.efficiency.eta == pytest.approx(a.efficiency.eta)
        assert b.impact.annual_cost == pytest.approx(a.impact.annual_cost)


# ── Пустой NORMAL отбраковывается ──────────────────────────────────────────────────
def test_train_without_normal_raises():
    s = _settings()
    # набор без NORMAL
    dataset = [generate_window(FaultLabel.FILTER_CLOG, s, seed=i) for i in range(8)]
    with pytest.raises(ValueError):
        DiagnosticPipeline.train(dataset, s)
