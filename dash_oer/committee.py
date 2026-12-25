"""Heterogeneous model committee with error-weighted consensus and disagreement.

Each member is tuned by exhaustive GridSearchCV (k-fold, neg-MAE) on the full table and
refit on all rows. Consensus = weighted mean with w_i = MAE_best / MAE_i; disagreement =
population variance of the raw member predictions (the exploration signal).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from . import config, models


@dataclass
class Committee:
    members: dict = field(default_factory=dict)       # name -> fitted estimator
    cv_mae: dict = field(default_factory=dict)        # name -> best CV MAE
    best_params: dict = field(default_factory=dict)
    features: list = field(default_factory=list)
    skipped: list = field(default_factory=list)       # members whose optional dependency is missing

    def member_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.features]
        return pd.DataFrame({n: np.ravel(m.predict(X)) for n, m in self.members.items()}, index=X.index)

    @property
    def weights(self) -> pd.Series:
        mae = pd.Series(self.cv_mae)
        return mae.min() / mae

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P = self.member_predictions(X)
        w = self.weights[P.columns]
        return (P.values * w.values).sum(1) / w.sum()

    def variance(self, X: pd.DataFrame) -> np.ndarray:
        return self.member_predictions(X).values.var(axis=1)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "Committee":
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_committee(X: pd.DataFrame, y: pd.Series, members=None, profile: str = "paper",
                  cv: int | None = None, n_jobs: int = -1, verbose: bool = True) -> Committee:
    """Tune and fit every member. profile='paper' uses the full published grids,
    profile='quick' tiny grids for smoke tests and interactive agent use."""
    members = members or config.AL_COMMITTEE
    grids = config.REGRESSOR_GRIDS if profile == "paper" else config.QUICK_GRIDS
    cv = cv or config.AL_CV_FOLDS
    com = Committee(features=list(X.columns))
    for name in members:
        est = models.make(name, "reg")
        if est is None:
            com.skipped.append(name)
            continue
        gs = GridSearchCV(est, models.modernize(name, grids[name]), scoring="neg_mean_absolute_error",
                          cv=cv, n_jobs=n_jobs, error_score=np.nan)
        gs.fit(X, y)
        com.members[name] = gs.best_estimator_
        com.cv_mae[name] = -gs.best_score_
        com.best_params[name] = gs.best_params_
        if verbose:
            print(f"{name:5s} CV-MAE {com.cv_mae[name]:8.3f}  {gs.best_params_}")
    if not com.members:
        raise RuntimeError(f"no committee member could be fitted (skipped: {com.skipped})")
    return com
