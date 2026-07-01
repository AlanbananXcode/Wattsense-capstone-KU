"""
wattsense.dashboard
===================

Streamlit-дашборд поверх :class:`~wattsense.pipeline.DiagnosticPipeline`.

Чистые функции подготовки данных (тестируемые, без Streamlit) вынесены в
:mod:`wattsense.dashboard.app` рядом с рендером.
"""

from .app import (
    deviation_series, impact_summary, diagnosis_summary, raw_channels,
)

__all__ = [
    "deviation_series", "impact_summary", "diagnosis_summary", "raw_channels",
]
