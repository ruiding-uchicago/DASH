"""Half-cell long-term stability projection for AL hits.

A stability regressor (literature HQ stability database) predicts log10 decay rate
(mV/h) under half-cell conditions; projected overpotential after t hours:
    eta(t) = eta10_measured + 10 ** log_rate * t
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from . import config, models
from .data import load_al_records, training_table
from .features import FEATURES


def fit_stability_model():
    """Members with fixed tuned hyper-parameters; consensus weighted by test R^2."""
    s = config.STABILITY
    X, y = training_table("stability", subset=s["subset"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=s["test_size"])
    fitted, r2 = {}, {}
    for name in s["members"]:
        est = models.make(name, "reg")
        est.set_params(**{k: v[0] for k, v in models.modernize(name, s["params"][name]).items()})
        est.fit(Xtr, ytr)
        fitted[name], r2[name] = est, r2_score(yte, est.predict(Xte))
    return fitted, r2


def _features(df: pd.DataFrame, hours: float) -> pd.DataFrame:
    p = config.STABILITY["protocol"]
    rows = df.copy()
    for k, v in p.items():
        rows[k] = v
    rows["stab_time"] = hours
    from .features import enrich
    return enrich(rows, "stability")[FEATURES["stability"]]


def project(hours: float = 1000, rnd: int = 5, candidates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Projected eta after `hours` for measured AL samples (default: final round)."""
    fitted, r2 = fit_stability_model()
    df = candidates if candidates is not None else load_al_records()
    if candidates is None:
        df = df[(df["round"] == rnd) & df["eta10"].notna()]
    X = _features(df, hours)
    w = np.array([max(r2[n], 0) for n in fitted])
    P = np.column_stack([fitted[n].predict(X) for n in fitted])
    log_rate = P @ w / w.sum() if w.sum() > 0 else P.mean(1)
    out = df[["sample", "D1", "D2", "D3", "D4", "D1_frac", "D2_frac", "D3_frac", "D4_frac",
              "anneal_T", "eta10"]].copy()
    out["log_decay_rate"] = log_rate
    out[f"eta_{int(hours)}h"] = out["eta10"] + 10 ** log_rate * hours
    return out.sort_values(f"eta_{int(hours)}h").reset_index(drop=True)
