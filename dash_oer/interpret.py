"""Supervised mining of the literature database: committees, LSE classifiers, black-box interpretation.

Regression: eta10 / log decay rate. LSE: binary "good" label = target < threshold.
Members are fit on a 90/10 split. Explanations (SHAP, 2-D PDP, Friedman H) are computed on
all rows and combined across the top-3 members, weighted by each member's test score.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split

from . import config, models
from .data import training_table


def dataset(task: str, subset: str, threshold=None):
    X, y = training_table(task, subset)
    if threshold is not None:
        y = (y < threshold).astype(int)
    return X, y


def _split(X, y, classify: bool):
    return train_test_split(X, y, test_size=config.LIT_TEST_SIZE, stratify=y if classify else None)


def _score(model, Xte, yte, classify: bool) -> float:
    p = model.predict(Xte)
    if not classify:
        return r2_score(yte, p)
    return float(np.mean([accuracy_score(yte, p), f1_score(yte, p), roc_auc_score(yte, p)]))


def committee_search(task: str, subset: str, threshold=None, profile: str = "paper", members=None, n_jobs=-1):
    """All-model GridSearch on the train split (regression: neg-MAE; LSE: F1). Returns fitted models + test scores."""
    classify = threshold is not None
    X, y = dataset(task, subset, threshold)
    Xtr, Xte, ytr, yte = _split(X, y, classify)
    if profile == "quick":
        grids = config.QUICK_GRIDS
    elif classify:
        grids = config.classifier_grids()
    else:
        grids = dict(config.REGRESSOR_GRIDS)
        if (task, subset) != ("activity", "full"):
            grids["XGB"] = {**grids["XGB"], "max_depth": config.LIT_XGB_DEPTH}
    names = members or [n for n in (models.CLASSIFIERS if classify else models.REGRESSORS)]
    fitted, scores = {}, {}
    for n in names:
        grid = grids.get(n) or grids.get("SVR" if n == "SVC" else n)
        if n == "SVC" and grid:
            grid = {k: v for k, v in grid.items() if k != "epsilon"}
        est = models.make(n, "clf" if classify else "reg")
        if est is None or grid is None:
            continue
        gs = GridSearchCV(est, models.modernize(n, grid, "clf" if classify else "reg"),
                          scoring="f1" if classify else "neg_mean_absolute_error",
                          cv=config.LIT_CV, n_jobs=n_jobs, error_score=np.nan).fit(Xtr, ytr)
        fitted[n], scores[n] = gs.best_estimator_, _score(gs.best_estimator_, Xte, yte, classify)
    if not fitted:
        raise RuntimeError(f"no committee member could be fitted from {names}")
    return fitted, scores


def committee_predict(fitted: dict, scores: dict, X) -> np.ndarray:
    """Regression committee: weights max(test R2, 0)."""
    w = np.array([max(scores[n], 0) for n in fitted])
    P = np.column_stack([fitted[n].predict(X) for n in fitted])
    return P @ w / w.sum() if w.sum() > 0 else P.mean(1)


def top_members(task: str, subset: str, threshold=None):
    """Refit the published top-3 members with their tuned hyper-parameters. Returns (models, scores, X, y)."""
    classify = threshold is not None
    spec = config.LSE[(task, threshold, subset)] if classify else config.LIT_REGRESSION[(task, subset)]
    X, y = dataset(task, subset, threshold)
    Xtr, Xte, ytr, yte = _split(X, y, classify)
    fitted, scores = {}, {}
    for n, params in spec.items():
        est = models.make(n, "clf" if classify else "reg")
        kind = "clf" if classify else "reg"
        est.set_params(**{k: v[0] for k, v in models.modernize(n, {k: [v] for k, v in params.items()}, kind).items()})
        fitted[n] = est.fit(Xtr, ytr)
        scores[n] = _score(est, Xte, yte, classify)
    return fitted, scores, X, y


# ---------------------------------------------------------------- explanations
def shap_weighted(fitted: dict, scores: dict, X: pd.DataFrame) -> dict:
    """Score-weighted SHAP ensemble -> {'all', 'element', 'synthesis'} shap.Explanation objects."""
    import shap
    parts = []
    for n, m in fitted.items():
        exp = shap.TreeExplainer(m) if n == "CAT" else (
            shap.Explainer(m.predict, X) if n == "ADA" else shap.TreeExplainer(m, X))
        e = exp(X, check_additivity=False) if n != "ADA" else exp(X)
        if e.values.ndim == 3:   # per-class output -> positive class
            e = e[:, :, 1]
        parts.append((scores[n], e))
    total = sum(s for s, _ in parts)
    W = sum((e * s for s, e in parts[1:]), parts[0][1] * parts[0][0]) / total
    return {"all": W, "element": W[:, config.ELEMENT_BLOCK], "synthesis": W[:, config.SYNTHESIS_BLOCK]}


def pdp2d(fitted: dict, X: pd.DataFrame, f1: str, f2: str):
    """Uniformly averaged 2-D partial dependence -> (grid_f1, grid_f2, values[len1, len2])."""
    from sklearn.inspection import partial_dependence
    c = config.INTERPRET
    res = [partial_dependence(m, X, [f1, f2], grid_resolution=c["pdp_grid"], percentiles=c["pdp_percentiles"])
           for m in fitted.values()]
    g = res[0]["grid_values"]
    return g[0], g[1], np.mean([r["average"][0] for r in res], axis=0)


def _pd(model, X, cols, grid):
    """Brute-force partial dependence of `model` over the Cartesian `grid` of `cols`."""
    out = []
    Xc = X.copy()
    pred = (lambda Z: model.predict_proba(Z)[:, 1]) if hasattr(model, "predict_proba") else model.predict
    for point in grid:
        for c, v in zip(cols, point):
            Xc[c] = v
        out.append(pred(Xc).mean())
    return np.array(out)


def h_statistic(fitted: dict, scores: dict, X: pd.DataFrame, features=None, sample: int | None = None) -> pd.DataFrame:
    """Score-weighted pairwise Friedman H, normalised to [0, 1] (percentile grid per feature)."""
    feats = list(features or X.columns)
    Xs = X if sample is None or sample >= len(X) else X.sample(sample)
    k = config.INTERPRET["h_grid_points"]
    grids = {f: np.unique(np.percentile(X[f], np.linspace(0, 100, k))) for f in feats}
    total = pd.DataFrame(0.0, index=feats, columns=feats)
    for n, m in fitted.items():
        one = {f: _pd(m, Xs, [f], [(v,) for v in grids[f]]) for f in feats}
        for a, b in itertools.combinations(feats, 2):
            ga, gb = grids[a], grids[b]
            fab = _pd(m, Xs, [a, b], list(itertools.product(ga, gb))).reshape(len(ga), len(gb))
            fab = fab - fab.mean()
            fa = (one[a] - one[a].mean())[:, None]
            fb = (one[b] - one[b].mean())[None, :]
            num, den = ((fab - fa - fb) ** 2).sum(), (fab ** 2).sum()
            h = np.sqrt(num / den) if 0 < den and num < den else 0.0
            total.loc[a, b] += h * scores[n]
            total.loc[b, a] += h * scores[n]
    W = total / sum(scores.values())
    return W / W.values.max() if W.values.max() > 0 else W
