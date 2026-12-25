"""Model zoo: estimator factories + scikit-learn 1.0 -> current parameter translation.

Search grids live in config.py (REGRESSOR_GRIDS / CLASSIFIER_GRIDS / QUICK_GRIDS).
"""
from __future__ import annotations

import warnings

from sklearn import ensemble, neighbors, svm, tree

LR = [0.001, 0.002, 0.004, 0.005, 0.006, 0.008, 0.01, 0.02, 0.04, 0.06, 0.05, 0.06, 0.08,
      0.1, 0.12, 0.14, 0.15, 0.16, 0.18, 0.2, 0.4, 0.5, 0.6, 0.8, 1]


def _xgb(kind, **kw):
    import xgboost
    return (xgboost.XGBRegressor if kind == "reg" else xgboost.XGBClassifier)(**kw)


def _lgbm(kind, **kw):
    import lightgbm
    return (lightgbm.LGBMRegressor if kind == "reg" else lightgbm.LGBMClassifier)(verbose=-1, **kw)


def _cat(kind, **kw):
    import catboost
    return (catboost.CatBoostRegressor if kind == "reg" else catboost.CatBoostClassifier)(verbose=0, allow_writing_files=False, **kw)


def _ann(depth: int, kind: str):
    """Keras MLP: `depth` hidden ReLU layers of 50 units, L2 1e-3, random-normal init, MAE loss."""
    try:
        import keras
        from scikeras.wrappers import KerasClassifier, KerasRegressor
    except ImportError as e:  # optional extra
        raise ImportError("ANN members need `pip install 'dash-oer[ann]'`") from e

    def build(meta, units=50, l2=1e-3, dropout=0.0):
        reg = keras.regularizers.l2(l2)
        m = keras.Sequential([keras.Input((meta["n_features_in_"],))])
        for _ in range(depth):
            m.add(keras.layers.Dense(units, activation="relu", kernel_initializer="random_normal",
                                     bias_initializer="random_normal", kernel_regularizer=reg))
            m.add(keras.layers.Dropout(dropout))
        if kind == "reg":
            m.add(keras.layers.Dense(1, activation="linear"))
        else:
            m.add(keras.layers.Dense(1, activation="sigmoid"))
        return m

    if kind == "reg":
        return KerasRegressor(model=build, loss="mae", verbose=0)
    return KerasClassifier(model=build, loss="binary_crossentropy", verbose=0)


REGRESSORS = {
    "SVR": lambda: svm.SVR(),
    "KNN": lambda: neighbors.KNeighborsRegressor(),
    "LGBM": lambda: _lgbm("reg"),
    "XGB": lambda: _xgb("reg"),
    "CAT": lambda: _cat("reg"),
    "GB": lambda: ensemble.GradientBoostingRegressor(),
    "RF": lambda: ensemble.RandomForestRegressor(),
    "DT": lambda: tree.DecisionTreeRegressor(),
    "ADA": lambda: ensemble.AdaBoostRegressor(),
    "ANN1": lambda: _ann(2, "reg"),   # 2 hidden layers
    "ANN2": lambda: _ann(3, "reg"),   # 3 hidden layers
}

CLASSIFIERS = {
    "SVC": lambda: svm.SVC(probability=True),
    "KNN": lambda: neighbors.KNeighborsClassifier(),
    "LGBM": lambda: _lgbm("clf"),
    "XGB": lambda: _xgb("clf"),
    "CAT": lambda: _cat("clf"),
    "GB": lambda: ensemble.GradientBoostingClassifier(),
    "RF": lambda: ensemble.RandomForestClassifier(),
    "DT": lambda: tree.DecisionTreeClassifier(),
    "ADA": lambda: ensemble.AdaBoostClassifier(),
    "ANN1": lambda: _ann(2, "clf"),
    "ANN2": lambda: _ann(3, "clf"),
}

# Grids in config.py are written with the scikit-learn 1.0 vocabulary used for the paper.
_RENAME = {
    "criterion": {"mse": "squared_error", "mae": "absolute_error"},
    "loss": {"ls": "squared_error", "lad": "absolute_error", "deviance": "log_loss"},
}


def modernize(name: str, grid: dict, kind: str = "reg") -> dict:
    """Translate scikit-learn 1.0 grid options to the current API."""
    g = {}
    for k, vals in grid.items():
        vals = list(vals)
        if k in _RENAME:
            vals = [_RENAME[k].get(v, v) for v in vals]
        if k == "max_features":
            vals = [(1.0 if kind == "reg" else "sqrt") if v == "auto" else v for v in vals]
        if name == "GB" and k == "criterion":
            vals = [v for v in vals if v in ("friedman_mse", "squared_error")]
        if name == "RF" and k == "n_estimators":
            vals = [v for v in vals if v is not None]
        if name == "XGB" and k == "max_depth":
            vals = [v for v in vals if v != -1]
        g[k] = list(dict.fromkeys(vals))                 # de-duplicate, keep order
    return g


def make(name: str, kind: str = "reg"):
    zoo = REGRESSORS if kind == "reg" else CLASSIFIERS
    try:
        return zoo[name]()
    except ImportError as e:
        warnings.warn(f"skipping {name}: {e}")
        return None
