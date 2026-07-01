"""
wattsense.classifier
=====================

Классификатор причины неисправности поверх sklearn
:class:`~sklearn.ensemble.RandomForestClassifier`. По признакам окна определяет
:class:`~wattsense.contracts.FaultLabel`.
"""

from __future__ import annotations

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from wattsense.contracts import Features, FaultLabel
from wattsense.config import Settings


_RANDOM_STATE = 42


class FaultClassifier:
    """Обёртка над RandomForestClassifier для определения причины неисправности.

    Метки :class:`FaultLabel` кодируются в индексы для sklearn; обратное
    соответствие хранится, чтобы :meth:`predict` возвращал именно ``FaultLabel``.
    """

    def __init__(self, settings: Settings) -> None:
        """:param settings: конфигурация проекта (для совместимости интерфейса)."""
        self._settings = settings
        self._model: RandomForestClassifier | None = None
        self._classes: list[FaultLabel] | None = None

    # ── Обучение ─────────────────────────────────────────────────────────────
    def fit(self, X: list[Features], y: list[FaultLabel]) -> None:
        """Обучить классификатор.

        :param X: признаки окон.
        :param y: метки сценариев, соответствующие ``X``.
        :raises ValueError: при пустых или рассогласованных входах.
        """
        if not X or not y:
            raise ValueError("FaultClassifier.fit: пустой обучающий набор")
        if len(X) != len(y):
            raise ValueError("FaultClassifier.fit: len(X) != len(y)")

        # Стабильный порядок классов по объявлению Enum.
        self._classes = [lbl for lbl in FaultLabel if lbl in set(y)]
        index = {lbl: i for i, lbl in enumerate(self._classes)}

        Xm = np.vstack([f.to_vector() for f in X])
        ym = np.array([index[lbl] for lbl in y], dtype=int)

        self._model = RandomForestClassifier(
            n_estimators=200, random_state=_RANDOM_STATE,
        ).fit(Xm, ym)

    # ── Предсказание ─────────────────────────────────────────────────────────
    def predict(self, features: Features) -> tuple[FaultLabel, float]:
        """Определить причину неисправности по признакам окна.

        :param features: признаки окна.
        :returns: ``(label, confidence)``; confidence = максимум predict_proba.
        :raises RuntimeError: если классификатор ещё не обучен.
        """
        self._require_fitted()
        x = features.to_vector().reshape(1, -1)
        proba = self._model.predict_proba(x)[0]
        best = int(np.argmax(proba))
        # столбцы predict_proba идут в порядке model.classes_ (индексы классов)
        label = self._classes[self._model.classes_[best]]
        confidence = float(proba[best])
        return label, confidence

    # ── Оценка ───────────────────────────────────────────────────────────────
    def evaluate(self, X: list[Features], y: list[FaultLabel]) -> dict:
        """Оценить качество на размеченном наборе.

        :param X: признаки окон.
        :param y: истинные метки.
        :returns: словарь с ключами ``accuracy``, ``confusion_matrix``, ``labels``.
        :raises RuntimeError: если классификатор ещё не обучен.
        """
        self._require_fitted()
        index = {lbl: i for i, lbl in enumerate(self._classes)}
        Xm = np.vstack([f.to_vector() for f in X])
        y_true = np.array([index[lbl] for lbl in y], dtype=int)
        y_pred = self._model.predict(Xm)

        labels_idx = list(range(len(self._classes)))
        cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": cm,
            "labels": list(self._classes),
        }

    # ── Состояние ────────────────────────────────────────────────────────────
    @property
    def is_fitted(self) -> bool:
        """Обучён ли классификатор."""
        return self._model is not None

    def _require_fitted(self) -> None:
        if self._model is None or self._classes is None:
            raise RuntimeError(
                "FaultClassifier не обучен: вызовите fit() перед predict()/evaluate()"
            )

    # ── Сериализация ─────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Сохранить модель и соответствие классов через joblib."""
        joblib.dump({"model": self._model, "classes": self._classes,
                     "settings": self._settings}, path)

    @staticmethod
    def load(path: str) -> "FaultClassifier":
        """Загрузить классификатор из файла."""
        data = joblib.load(path)
        clf = FaultClassifier(data["settings"])
        clf._model = data["model"]
        clf._classes = data["classes"]
        return clf
