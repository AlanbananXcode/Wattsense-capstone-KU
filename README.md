# WattSense

**Edge-диагностика энергоэффективности оборудования с электроприводом** по сигналам датчиков (ток, напряжение, вибрация, температура, поток воздуха). Система обнаруживает скрытые потери энергии, определяет причину из четырёх сценариев и оценивает их в деньгах (₩, тариф KEPCO) и CO₂.

Капстоун-проект, Korea University.

## Идея

Оборудование с электроприводом (вентиляция, насосы) незаметно теряет КПД при типовых неисправностях. WattSense снимает сигнатуры с датчиков, сравнивает текущий КПД с индивидуальной базовой линией «здоровой» машины, находит аномалию, классифицирует причину и переводит просадку в годовой перерасход энергии, его стоимость и углеродный след.

## Конвейер

```
сигнал → признаки → КПД → аномалия → причина → воны и CO₂
Window  Features   Efficiency Diagnosis Fault   Impact
```

| Этап | Модуль | Что делает |
|------|--------|------------|
| Контракты | `contracts.py` | Типы данных: `Window`, `Features`, `EfficiencyResult`, `Diagnosis`, `Impact`, `Report`, `FaultLabel` |
| Конфиг | `config.py` | `Settings`: частота, окно, число фаз, тариф, фактор CO₂, пороги |
| Синтетика | `synthetic.py` | Генератор реалистичных окон для 4 сценариев (для разработки без железа) |
| Признаки | `features.py` | `extract_features`: RMS, коэффициент мощности, THD, эксцесс/пик вибрации и др. |
| КПД | `efficiency.py` | `compute_efficiency` + `BaselineModel` (базовая линия нормы для машины) |
| Экономика | `impact.py` | `estimate_impact`: просадка КПД → кВт·ч, ₩, кг CO₂ |
| Аномалии | `anomaly.py` | `AnomalyDetector`: IsolationForest + статистический z-сторож новизны |
| Причина | `classifier.py` | `FaultClassifier`: RandomForest по признакам |
| Источники | `sources/` | `SyntheticSource`, `ReplaySource` (.npz), `HardwareSource` (каркас Raspberry Pi) |
| Оркестратор | `pipeline.py` | `DiagnosticPipeline`: связывает всё, собирает `Report`, считает межоконный `temp_slope` |
| Дашборд | `dashboard/` | Streamlit-интерфейс поверх пайплайна |

## Сценарии неисправностей (`FaultLabel`)

- **NORMAL** — штатный режим.
- **FILTER_CLOG** — засорение тракта воздуха: поток падает, мотор работает тяжелее.
- **ROTOR_IMBALANCE** — дисбаланс ротора: пик вибрации на оборотной частоте.
- **COOLING_FAULT** — отказ охлаждения: рост температуры корпуса.

## Установка

```bash
python -m pip install -r requirements.txt   # Python 3.11+
```

## Тесты

```bash
pytest -q
```

## Дашборд

```bash
streamlit run wattsense/dashboard/app.py
```

В сайдбаре выберите источник (Synthetic / Replay) и сценарий, нажмите «Шаг» или «Поток N» — увидите текущий КПД vs baseline, тренд отклонения, диагноз, годовой перерасход в ₩ и CO₂, а также сырые каналы.

## Быстрый пример

```python
from wattsense.config import Settings
from wattsense.contracts import FaultLabel
from wattsense.synthetic import generate_dataset, generate_window
from wattsense.pipeline import DiagnosticPipeline

s = Settings()
pipe = DiagnosticPipeline.train(generate_dataset(80, s, seed=1), s)

report = pipe.run_once(generate_window(FaultLabel.FILTER_CLOG, s, seed=500))
print(report.diagnosis.fault.value, report.impact.annual_cost, report.impact.annual_co2_kg)
```

## Заметки по инженерии

- **Детектор аномалий** — гибрид: IsolationForest хорошо ловит многомерные отклонения (`FILTER_CLOG`, `ROTOR_IMBALANCE`), но не экстраполирует одноканальный сдвиг температуры (`COOLING_FAULT`). Поэтому поверх работает z-сторож новизны: окно аномально, если признак уходит дальше `k·σ` от нормы. Итоговый `anomaly_score` комбинированный.
- **`temp_slope`** определяется только на уровне пайплайна по серии окон (`run_stream`), т.к. по одиночному окну тренд не определён. Модели оцениваются на признаках с `temp_slope=0`, как обучались; наклон сохраняется в отчёте как информативный сигнал.
- **Калибровка:** `tariff_per_kwh` и `co2_kg_per_kwh` в `config.py` помечены `TODO` — подставить актуальные тариф KEPCO и фактор сети перед продакшеном.

## Разрешённые зависимости

numpy · scipy · scikit-learn · pandas · joblib · streamlit · pytest
