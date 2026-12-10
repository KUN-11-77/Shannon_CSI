"""Shared model/scaler utilities for the frozen robust SVM bundles."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


class ClipStandardScaler(BaseEstimator, TransformerMixin):
    """Standardize and clip, so one odd window cannot overflow a linear SVM."""

    def __init__(self, clip: float = 12.0):
        self.clip = clip

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        return self

    def transform(self, X):
        z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return np.clip(z, -self.clip, self.clip)


def make_model(kind: str, c: float, gamma: float, scaler: str = "clip"):
    def wrap(est):
        if scaler == "none":
            return est
        if scaler == "standard":
            return make_pipeline(StandardScaler(), est)
        return make_pipeline(ClipStandardScaler(), est)
    if kind == "rbf":
        return wrap(SVC(C=c, gamma=gamma, kernel="rbf", class_weight="balanced",
                       cache_size=1000, random_state=42, max_iter=50000))
    if kind == "linear":
        return wrap(LinearSVC(C=c, class_weight="balanced", dual="auto",
                              max_iter=50000, random_state=42))
    if kind == "logreg":
        return wrap(LogisticRegression(C=c, class_weight="balanced",
                                       max_iter=5000, random_state=42))
    raise ValueError(kind)


def choose_thresholds(empty: np.ndarray, person: np.ndarray,
                      target_fpr: float = 0.005):
    """Pick raw enter/exit thresholds with a hard cap on empty FPR."""
    candidates = np.unique(np.quantile(empty, np.linspace(0.90, 0.9999, 400)))
    best = None
    best_tpr = -1.0
    for t in candidates:
        fpr = float(np.mean(empty >= t))
        tpr = float(np.mean(person >= t))
        if fpr <= target_fpr and tpr > best_tpr:
            best, best_tpr = (float(t), tpr, fpr), tpr
    if best is None:
        t = float(np.quantile(empty, 0.9999))
        best = (t, float(np.mean(person >= t)), float(np.mean(empty >= t)))
    enter, tpr, fpr = best
    exit_raw = float(min(np.quantile(empty, 0.99), enter - 1e-6))
    return enter, exit_raw, tpr, fpr


def value_of(score: np.ndarray, center: float, scale: float) -> np.ndarray:
    z = np.clip((score - center) / max(scale, 1e-9), -40, 40)
    return 100.0 / (1.0 + np.exp(-z))
