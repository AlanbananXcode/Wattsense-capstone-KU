"""Тесты классификатора неисправностей. Данные — synthetic + features."""

from __future__ import annotations

import numpy as np
import pytest

from wattsense.contracts import FaultLabel
from wattsense.config import Settings
from wattsense.synthetic import generate_dataset
from wattsense.features import extract_features
from wattsense.classifier import FaultClassifier


def _settings() -> Settings:
    return Settings(fs_hz=2000.0, window_s=0.5)


def _labeled_xy(settings: Settings, n_per_class: int, seed: int):
    """Сгенерировать (X: list[Features], y: list[FaultLabel])."""
    windows = generate_dataset(n_per_class, settings, seed=seed)
    X = [extract_features(w, settings) for w in windows]
    y = [w.label for w in windows]
    return X, y


def _split(X, y, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr = [X[i] for i in train_idx]
    ytr = [y[i] for i in train_idx]
    Xte = [X[i] for i in test_idx]
    yte = [y[i] for i in test_idx]
    return Xtr, ytr, Xte, yte


# ── Точность и confusion matrix ──────────────────────────────────────────────────
def test_accuracy_above_threshold():
    s = _settings()
    X, y = _labeled_xy(s, n_per_class=60, seed=1)
    Xtr, ytr, Xte, yte = _split(X, y, seed=1)

    clf = FaultClassifier(s)
    clf.fit(Xtr, ytr)
    metrics = clf.evaluate(Xte, yte)
    assert metrics["accuracy"] > 0.85


def test_confusion_matrix_mostly_diagonal():
    s = _settings()
    X, y = _labeled_xy(s, n_per_class=60, seed=2)
    Xtr, ytr, Xte, yte = _split(X, y, seed=2)

    clf = FaultClassifier(s)
    clf.fit(Xtr, ytr)
    cm = clf.evaluate(Xte, yte)["confusion_matrix"]
    diagonal = np.trace(cm)
    total = cm.sum()
    assert diagonal / total > 0.85


# ── Контракт predict ──────────────────────────────────────────────────────────────
def test_predict_returns_valid_label_and_confidence():
    s = _settings()
    X, y = _labeled_xy(s, n_per_class=40, seed=3)
    clf = FaultClassifier(s)
    clf.fit(X, y)

    label, conf = clf.predict(X[0])
    assert isinstance(label, FaultLabel)
    assert 0.0 <= conf <= 1.0


# ── Защита от вызова до fit ────────────────────────────────────────────────────────
def test_predict_before_fit_raises():
    s = _settings()
    clf = FaultClassifier(s)
    assert not clf.is_fitted
    X, _ = _labeled_xy(s, n_per_class=1, seed=0)
    with pytest.raises(RuntimeError):
        clf.predict(X[0])


# ── Сериализация ──────────────────────────────────────────────────────────────────
def test_save_load_preserves_predictions(tmp_path):
    s = _settings()
    X, y = _labeled_xy(s, n_per_class=40, seed=4)
    clf = FaultClassifier(s)
    clf.fit(X, y)

    before = [clf.predict(f) for f in X[:20]]

    path = str(tmp_path / "clf.joblib")
    clf.save(path)
    loaded = FaultClassifier.load(path)
    after = [loaded.predict(f) for f in X[:20]]

    for (b_lbl, b_conf), (a_lbl, a_conf) in zip(before, after):
        assert b_lbl == a_lbl
        assert b_conf == pytest.approx(a_conf)
