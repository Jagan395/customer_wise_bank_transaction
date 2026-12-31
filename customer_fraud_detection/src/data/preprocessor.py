"""Scaling fitted on one customer's TRAINING rows only.
Isolation Forest needs no scaling (trees only use order), so it gets missing-value filling alone.
Distance, kernel and neural methods get: robust scaling for heavy-tailed columns, standard scaling for bounded ones, none for 0/1 flags."""
import numpy as np
from ..features.behavioural_features import FEATURES

FLAGS = {"is_weekend", "is_credit", "party_new", "party_missing"}
BOUNDED = {"hour_sin", "hour_cos", "log_amount", "party_familiarity", "party_days_since", "log_gap_minutes", "week_activity", "weekday_rarity", "hour_rarity"}


class Preprocessor:
    def __init__(self, scale=True, clip=8.0): self.scale, self.clip = scale, clip

    def fit(self, X):
        X = np.asarray(X, float); d = X.shape[1]; self.columns = list(FEATURES); assert d == len(FEATURES)
        self.fill = np.array([np.nanmedian(c) if np.isfinite(c).any() else 0.0 for c in X.T]); X = np.where(np.isnan(X), self.fill, X)
        self.constant = [f for f, s in zip(FEATURES, X.std(0)) if s == 0]          # kept: a first-ever change in them is informative
        self.centre, self.width = np.zeros(d), np.ones(d)
        if self.scale:
            for j, f in enumerate(FEATURES):
                if f in FLAGS: continue
                sd = X[:, j].std()
                if f in BOUNDED: self.centre[j], w = X[:, j].mean(), sd
                else:
                    q1, m, q3 = np.percentile(X[:, j], [25, 50, 75]); self.centre[j] = m; w = max((q3 - q1) / 1.349, 0.5 * sd)    # mostly-zero columns have no quartile range
                self.width[j] = w if w > 1e-9 else 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, float); X = np.where(np.isnan(X), self.fill, X)
        return np.clip((X - self.centre) / self.width, -self.clip, self.clip) if self.scale else X
