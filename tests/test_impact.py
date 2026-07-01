"""Тесты экономической оценки. EfficiencyResult строится напрямую."""

from __future__ import annotations

import pytest

from wattsense.contracts import EfficiencyResult
from wattsense.config import Settings
from wattsense.impact import estimate_impact


def _eff(eta: float, baseline_eta: float, p_in_w: float = 1000.0) -> EfficiencyResult:
    deviation = ((baseline_eta - eta) / baseline_eta) if baseline_eta else 0.0
    return EfficiencyResult(
        eta=eta, baseline_eta=baseline_eta, deviation=deviation,
        p_in_w=p_in_w, p_useful_w=eta * p_in_w,
    )


# ── Нулевой эффект ────────────────────────────────────────────────────────────────
def test_eta_equals_baseline_yields_zero():
    s = Settings()
    imp = estimate_impact(_eff(0.9, 0.9), s)
    assert imp.extra_power_w == 0.0
    assert imp.annual_kwh == 0.0
    assert imp.annual_cost == 0.0
    assert imp.annual_co2_kg == 0.0


def test_eta_above_baseline_yields_zero_no_negatives():
    s = Settings()
    imp = estimate_impact(_eff(0.95, 0.9), s)
    assert imp.extra_power_w == 0.0
    assert imp.annual_kwh == 0.0
    assert imp.annual_cost == 0.0
    assert imp.annual_co2_kg == 0.0


# ── Точный ручной расчёт ──────────────────────────────────────────────────────────
def test_ten_percent_degradation_exact_numbers():
    # base=1.0, eta=0.9 -> degradation = 0.10
    # p_in=1000 Вт -> extra = 100 Вт
    # runtime=4000 ч -> annual_kwh = 100/1000 * 4000 = 400 кВт·ч
    s = Settings(runtime_hours_per_year=4000.0, tariff_per_kwh=120.0,
                 co2_kg_per_kwh=0.459)
    imp = estimate_impact(_eff(0.9, 1.0, p_in_w=1000.0), s)
    assert imp.extra_power_w == pytest.approx(100.0)
    assert imp.annual_kwh == pytest.approx(400.0)
    assert imp.annual_cost == pytest.approx(400.0 * 120.0)      # 48 000
    assert imp.annual_co2_kg == pytest.approx(400.0 * 0.459)    # 183.6


# ── Проброс валюты ────────────────────────────────────────────────────────────────
def test_currency_passthrough():
    s = Settings(currency="USD")
    imp = estimate_impact(_eff(0.8, 1.0), s)
    assert imp.currency == "USD"


# ── Защита от нулевой базы ─────────────────────────────────────────────────────────
def test_zero_baseline_does_not_crash():
    s = Settings()
    imp = estimate_impact(_eff(0.0, 0.0), s)
    assert imp.extra_power_w == 0.0
    assert imp.annual_kwh == 0.0
    assert imp.annual_cost == 0.0
    assert imp.annual_co2_kg == 0.0
