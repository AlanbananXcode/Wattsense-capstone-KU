"""
wattsense.dashboard.app
=======================

Streamlit-дашборд поверх :class:`~wattsense.pipeline.DiagnosticPipeline`.
Расчётная логика не дублируется — всё берётся из пайплайна; здесь только
подготовка данных для виджетов и рендер.

Запуск:
    streamlit run wattsense/dashboard/app.py

Модуль разделён на две части:

* чистые функции подготовки данных (``deviation_series``, ``impact_summary``,
  ``diagnosis_summary``, ``raw_channels``) — без вызовов Streamlit, тестируемые;
* функция :func:`main` и хелперы рендера — используют Streamlit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wattsense.contracts import Window, Report, FaultLabel
from wattsense.config import Settings
from wattsense.pipeline import DiagnosticPipeline
from wattsense.sources import SyntheticSource, ReplaySource
from wattsense.synthetic import generate_dataset, generate_window


# ── Чистые функции подготовки данных (без Streamlit) ─────────────────────────────
def deviation_series(reports: list[Report]) -> pd.DataFrame:
    """Временной ряд отклонения КПД и самого КПД по окнам.

    :param reports: последовательность отчётов (в порядке появления).
    :returns: DataFrame с индексом ``timestamp`` и столбцами ``deviation``,
        ``eta``, ``baseline_eta``. Для пустого входа — пустой DataFrame с этими
        столбцами.
    """
    cols = ["timestamp", "deviation", "eta", "baseline_eta"]
    if not reports:
        return pd.DataFrame(columns=cols).set_index("timestamp")

    rows = [{
        "timestamp": r.timestamp,
        "deviation": r.efficiency.deviation,
        "eta": r.efficiency.eta,
        "baseline_eta": r.efficiency.baseline_eta,
    } for r in reports]
    return pd.DataFrame(rows, columns=cols).set_index("timestamp")


def impact_summary(report: Report) -> dict:
    """Ключевые числа экономической оценки для метрик.

    :param report: отчёт диагностики.
    :returns: словарь с ``annual_cost``, ``currency``, ``annual_co2_kg``,
        ``extra_power_w``.
    """
    imp = report.impact
    return {
        "annual_cost": imp.annual_cost,
        "currency": imp.currency,
        "annual_co2_kg": imp.annual_co2_kg,
        "extra_power_w": imp.extra_power_w,
    }


def diagnosis_summary(report: Report) -> dict:
    """Краткая сводка диагноза для индикаторов.

    :param report: отчёт диагностики.
    :returns: словарь с ``fault`` (строка), ``confidence``, ``is_anomaly``,
        ``anomaly_score``.
    """
    diag = report.diagnosis
    return {
        "fault": diag.fault.value,
        "confidence": diag.confidence,
        "is_anomaly": diag.is_anomaly,
        "anomaly_score": diag.anomaly_score,
    }


def raw_channels(window: Window) -> pd.DataFrame:
    """Волновые каналы текущего окна для графиков сигналов.

    :param window: окно измерений.
    :returns: DataFrame с индексом ``time_s`` и столбцами ``current`` и
        ``vibration`` (одинаковой длины — гарантируется ``Window.validate``).
    """
    current = np.asarray(window.current, dtype=float)
    vibration = np.asarray(window.vibration, dtype=float)
    n = current.size
    time_s = np.arange(n, dtype=float) / window.fs_hz
    return pd.DataFrame(
        {"current": current, "vibration": vibration},
        index=pd.Index(time_s, name="time_s"),
    )


# ── Рендер (Streamlit) ────────────────────────────────────────────────────────────
_SCENARIOS = [
    FaultLabel.NORMAL, FaultLabel.FILTER_CLOG,
    FaultLabel.ROTOR_IMBALANCE, FaultLabel.COOLING_FAULT,
]


def _get_pipeline(st, settings: Settings) -> DiagnosticPipeline:
    """Вернуть обученный пайплайн из session_state, обучив при первом запуске."""
    if "pipeline" not in st.session_state:
        with st.spinner("Обучение пайплайна на синтетике…"):
            dataset = generate_dataset(n_per_class=80, settings=settings, seed=1)
            st.session_state.pipeline = DiagnosticPipeline.train(dataset, settings)
    return st.session_state.pipeline


def main() -> None:  # pragma: no cover - UI, проверяется отдельным запуском
    """Точка входа Streamlit-приложения."""
    import streamlit as st

    st.set_page_config(page_title="WattSense", layout="wide")
    settings = Settings()

    if "reports" not in st.session_state:
        st.session_state.reports = []
    if "last_window" not in st.session_state:
        st.session_state.last_window = None

    pipeline = _get_pipeline(st, settings)

    # ── Сайдбар: источник и управление ───────────────────────────────────────
    st.sidebar.title("WattSense")
    st.sidebar.caption("Диагностика энергоэффективности электропривода")

    source_kind = st.sidebar.radio("Источник данных", ["Synthetic", "Replay"])

    scenario = FaultLabel.NORMAL
    replay_dir = ""
    if source_kind == "Synthetic":
        scenario = st.sidebar.selectbox(
            "Сценарий", _SCENARIOS, format_func=lambda f: f.value)
    else:
        replay_dir = st.sidebar.text_input("Каталог записей (.npz)", value="")

    seed = int(st.sidebar.number_input("Seed", value=100, step=1))
    n_stream = int(st.sidebar.slider("Окон в потоке N", 5, 200, 40))

    col_a, col_b, col_c = st.sidebar.columns(3)
    do_step = col_a.button("Шаг")
    do_stream = col_b.button("Поток N")
    do_reset = col_c.button("Сброс")

    if do_reset:
        st.session_state.reports = []
        st.session_state.last_window = None

    # ── Обработка действий ────────────────────────────────────────────────────
    def _make_source():
        if source_kind == "Synthetic":
            return SyntheticSource([scenario], settings, seed=seed)
        return ReplaySource(replay_dir, settings)

    if do_step:
        if source_kind == "Synthetic":
            window = generate_window(scenario, settings, seed=seed + len(st.session_state.reports))
            report = pipeline.run_once(window, timestamp=len(st.session_state.reports) * settings.window_s)
            st.session_state.reports.append(report)
            st.session_state.last_window = window
        else:
            try:
                new_reports = pipeline.run_stream(_make_source(), n=1)
                st.session_state.reports.extend(new_reports)
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"Ошибка чтения записи: {exc}")

    if do_stream:
        try:
            new_reports = pipeline.run_stream(_make_source(), n=n_stream)
            st.session_state.reports.extend(new_reports)
            if source_kind == "Synthetic":
                st.session_state.last_window = generate_window(scenario, settings, seed=seed)
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Ошибка потока: {exc}")

    reports = st.session_state.reports

    # ── Основная область ─────────────────────────────────────────────────────
    st.title("Панель диагностики")
    if not reports:
        st.info("Выберите источник и нажмите «Шаг» или «Поток N».")
        return

    latest = reports[-1]
    diag = diagnosis_summary(latest)
    imp = impact_summary(latest)

    # индикаторы η vs baseline
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "КПД (η)", f"{latest.efficiency.eta:.3f}",
        delta=f"{(latest.efficiency.eta - latest.efficiency.baseline_eta):+.3f} vs baseline",
    )
    m2.metric("Диагноз", diag["fault"], delta=f"conf {diag['confidence']:.0%}")
    m3.metric(
        f"Годовой перерасход ({imp['currency']})", f"{imp['annual_cost']:,.0f}",
        delta="аномалия" if diag["is_anomaly"] else "норма",
        delta_color="inverse" if diag["is_anomaly"] else "normal",
    )
    m4.metric("Годовой CO₂ (кг)", f"{imp['annual_co2_kg']:,.1f}")

    # таймлайн отклонения
    st.subheader("Тренд отклонения КПД")
    dev_df = deviation_series(reports)
    st.line_chart(dev_df[["deviation", "eta"]])

    # текущий диагноз
    st.subheader("Текущий диагноз")
    if diag["is_anomaly"]:
        st.error(
            f"⚠ Аномалия: **{diag['fault']}** "
            f"(уверенность {diag['confidence']:.0%}, "
            f"anomaly_score {diag['anomaly_score']:.2f})"
        )
    else:
        st.success(
            f"✔ Норма (anomaly_score {diag['anomaly_score']:.2f})"
        )

    # сырые каналы
    if st.session_state.last_window is not None:
        st.subheader("Сырые каналы текущего окна")
        st.line_chart(raw_channels(st.session_state.last_window))


if __name__ == "__main__":  # pragma: no cover
    main()
