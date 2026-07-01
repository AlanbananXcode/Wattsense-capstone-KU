"""
wattsense.impact
================

Перевод просадки КПД в деньги и CO2. Чистая функция без побочных эффектов:
из :class:`EfficiencyResult` и конфигурации тарифов оценивает годовой
перерасход энергии, его стоимость и углеродный след.
"""

from __future__ import annotations

from wattsense.contracts import EfficiencyResult, Impact
from wattsense.config import Settings


_EPS = 1e-12


def estimate_impact(efficiency: EfficiencyResult, settings: Settings) -> Impact:
    """Оценить годовой эффект от деградации КПД относительно базовой линии.

    Деградация — относительная просадка КПД от базовой линии; избыточная
    мощность пропорциональна ей и потреблённой мощности. Если текущий КПД
    не хуже базового, эффект отсутствует (все величины строго 0.0).

    :param efficiency: результат расчёта КПД (КПД, база, входная мощность).
    :param settings: тарифы, фактор CO2 и годовая наработка.
    :returns: :class:`Impact` с перерасходом, стоимостью и выбросами CO2.
    """
    baseline = efficiency.baseline_eta
    if baseline > _EPS:
        degradation = max(0.0, (baseline - efficiency.eta) / baseline)
    else:
        # нулевая или отрицательная база -> деградацию посчитать нельзя
        degradation = 0.0

    extra_power_w = efficiency.p_in_w * degradation
    annual_kwh = extra_power_w / 1000.0 * settings.runtime_hours_per_year
    annual_cost = annual_kwh * settings.tariff_per_kwh
    annual_co2_kg = annual_kwh * settings.co2_kg_per_kwh

    return Impact(
        extra_power_w=extra_power_w,
        annual_kwh=annual_kwh,
        annual_cost=annual_cost,
        annual_co2_kg=annual_co2_kg,
        currency=settings.currency,
    )
