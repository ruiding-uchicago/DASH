"""Every setting needed to reproduce the published workflow, in one place.

Sections: data rules | AL committee & grids | GA design space | stability projection |
literature committees, LSE, interpretation, mining | DFT domain adaptation.
"""
from .models import LR

# ---------------------------------------------------------------- data rules
HQ_RULE = {"min_impact_factor": 10, "min_cites_per_day": 0.025, "max_days_to_ref": 365}  # OR-combined

# ---------------------------------------------------------------- AL committee (activity, eta10)
AL_COMMITTEE = ["SVR", "KNN", "LGBM", "XGB", "CAT", "GB", "RF", "DT", "ADA", "ANN1", "ANN2"]
AL_CV_FOLDS = 10

REGRESSOR_GRIDS = {
    "SVR": {"kernel": ["linear", "poly", "rbf"],
            "max_iter": [100, 200, 300, 400, 500, 600, 700, 800, 1000, 1100, 1200, 1300, 1400, 1500],
            "degree": [2, 3, 4], "gamma": ["scale", "auto"],
            "epsilon": [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 1],
            "coef0": [100, 200, 300, 400, 500, 600, 700, 800, 1000, 1100, 1200, 1300, 1400, 1500]},
    "KNN": {"n_neighbors": list(range(1, 10)), "weights": ["uniform", "distance"],
            "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
            "leaf_size": [2, 10, 20, 30, 40, 50, 100], "p": list(range(1, 10))},
    "LGBM": {"boosting_type": ["gbdt", "rf"], "learning_rate": LR,
             "subsample": [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1],
             "n_estimators": [50, 100, 200, 400], "max_depth": [5, 7, 9, 11, 13, -1],
             "reg_alpha": [0, 0.001, 0.01, 0.0001, 0.00001], "reg_lambda": [0, 0.001, 0.01, 0.0001, 0.00001]},
    "XGB": {"booster": ["gbtree"], "learning_rate": LR, "n_estimators": [100, 200, 400],
            "max_depth": [3, 7, 9, 11, 13, -1],
            "subsample": [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1],
            "reg_alpha": [0, 0.001, 0.01, 0.0001, 0.00001], "reg_lambda": [0, 0.001, 0.01, 0.0001, 0.00001]},
    "CAT": {"learning_rate": LR[:20], "n_estimators": [100, 200, 400], "boosting_type": ["Plain"],
            "max_depth": [5, 7, 9, 11],
            "subsample": [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1],
            "reg_lambda": [0, 0.001, 0.01, 0.0001, 0.00001]},
    "GB": {"learning_rate": LR, "n_estimators": [50, 100, 200, 400], "max_depth": [3, 5, 7, 9, 11, 13, 16],
           "criterion": ["friedman_mse", "mae", "mse"], "max_features": ["auto", "sqrt", "log2"],
           "loss": ["ls", "lad", "huber", "quantile"]},
    "RF": {"n_estimators": [50, 100, 200, 400, None], "max_depth": [3, 5, 7, 9, 11, None],
           "criterion": ["mse", "mae"], "max_features": ["auto", "sqrt", "log2"]},
    "DT": {"max_depth": [5, 6, 7, 8, 9, 10, 11, None], "max_features": ["auto", "sqrt", "log2"],
           "criterion": ["mse", "friedman_mse", "mae"], "splitter": ["best", "random"]},
    "ADA": {"n_estimators": [50, 100, 200, 400, 800], "learning_rate": LR,
            "loss": ["linear", "square", "exponential"]},
    "ANN1": {"batch_size": [8, 16, 32], "epochs": list(range(10, 210, 10)),
             "optimizer": ["sgd", "rmsprop", "adam", "adagrad"]},
    "ANN2": {"batch_size": [8, 16, 32], "epochs": list(range(10, 210, 10)),
             "optimizer": ["sgd", "rmsprop", "adam", "adagrad"]},
}

QUICK_GRIDS = {  # small grids for smoke tests / interactive use (not the published setting)
    "SVR": {"kernel": ["rbf"], "epsilon": [0.1, 1]},
    "KNN": {"n_neighbors": [3, 5], "weights": ["distance"]},
    "LGBM": {"n_estimators": [200], "learning_rate": [0.05]},
    "XGB": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [7]},
    "CAT": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [5]},
    "GB": {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [5]},
    "RF": {"n_estimators": [200]},
    "DT": {"max_depth": [7]},
    "ADA": {"n_estimators": [100]},
    "ANN1": {"batch_size": [16], "epochs": [50], "optimizer": ["adam"]},
    "ANN2": {"batch_size": [16], "epochs": [50], "optimizer": ["adam"]},
}

# ---------------------------------------------------------------- GA design space
# Genome element index i (1-based) -> AL_ELEMENTS[i-1]; 0 = empty slot.
AL_ELEMENTS = ["Ru", "Ir", "Mn", "Ba", "Sr", "Na", "Ag", "La", "Zn", "K", "Al", "Au", "Pr", "Nb",
               "Li", "Ca", "Cr", "In", "Nd", "Mo", "Ti", "W", "Zr", "Ce", "Re", "Ta", "Gd", "F",
               "Sm", "N", "Er", "Sn", "Pd", "Ni"]
AL_HOST_ELEMENTS = ["Ru", "Ir", "Ba", "Sr", "Na", "K", "Li", "Ca"]  # allowed in slots 1-2

# Fixed synthesis/test protocol of the AL experiments.
AL_PROTOCOL = {
    "hydro_stirring": 1, "hydro_strong_reductant": 0,
    "anneal_time": 360, "anneal_stirring": 0, "anneal_inert": 0, "anneal_reductive": 0,
    "catalyst_loading": 0.5, "support_loading": 0, "support_not_carbon": 0, "electrode_cp_ti": 0,
    "lsv_scan_rate": 10, "proton_conc": 1,
}
AL_ANNEAL_T = [400, 500]
AL_ARMS_PER_ROUND = {  # candidates synthesized per arm (objective x subset x anneal_T)
    "rounds_1_4": {"exploit": 8, "explore": 8},
    "round_5": {"exploit": 16, "explore": 0},
}

GA = {  # scikit-opt GA, one arm
    "size_pop": 3000, "max_iter": 50, "prob_mut": 0.01, "runs": 48,
    "lb": [1, 0, 0, 0, 0, 0, 0, 0, 25, 120, 0, 0, 0],
    "ub": [34, 34, 34, 34, 100, 100, 100, 100, 60, 1440, 1, 1, 1],
    "precision": [1, 1, 1, 1, 1, 1, 1, 1, 1, 10, 1, 1, 1],
    "host_first_two": True,
}
GA_QUICK = {**GA, "size_pop": 1000, "max_iter": 30, "runs": 3}  # fast setting for interactive use

# ---------------------------------------------------------------- half-cell stability projection
STABILITY = {
    "subset": "hq", "test_size": 0.1,
    "members": ["CAT"],
    "params": {  # tuned on the published stability grids
        "CAT": {"boosting_type": ["Plain"], "learning_rate": [0.04], "max_depth": [5],
                "n_estimators": [400], "reg_lambda": [0.001], "subsample": [0.65]},
    },
    # half-cell test condition (Ti mesh / carbon paper, non-carbon support, 10 mA cm-2)
    "protocol": {"catalyst_loading": 0.5, "support_loading": 0, "support_not_carbon": 1,
                 "electrode_cp_ti": 1, "proton_conc": 1, "stab_current_density": 10},
}

# ---------------------------------------------------------------- DFT domain adaptation (dft.py)
DFT = {
    "mp_id": "mp-825",                       # rutile RuO2; fetched with $MP_API_KEY
    "slab": {"miller": (1, 1, 0), "max_index": 1, "min_slab": 12.0, "min_vacuum": 15.0,
             "center_slab": True, "supercell": [[2, 0, 0], [0, 2, 0], [0, 0, 1]]},   # Ru32O64
    # source domain A / target-only additions B (B samples from A + B_EXTRA)
    "elements_A": ["K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Rb", "Sr", "Y", "Zr",
                   "Nb", "Mo", "Tc", "Rh", "Cs", "Ba", "Os", "Re", "Ir"],
    "elements_B_extra": ["Ga", "In", "Sn", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
                         "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "Hg", "Tl", "Pb", "Bi", "Li", "Al"],
    "n_dopants": 2, "dopant_ratio": (0.05, 0.35),       # per dopant, fraction of the 32 Ru sites
    "n_structures": {"A": 6000, "B": 1500},
    "B_mixed_pair_prob": 0.5,                           # B: one A + one B_extra element, else two B_extra
    "adsorbates": {                                     # binding O first, at origin (Angstrom)
        "O": [("O", (0, 0, 0))],
        "OH": [("O", (0, 0, 0)), ("H", (-0.793, 0.384, 0.422))],
        "OOH": [("O", (0, 0, 0)), ("O", (-1.067, -0.403, 0.796)), ("H", (-0.696, -0.272, 1.706))],
    },
    "vasp": {  # dataset generation (slab | adsorbate where two values)
        "ENCUT": 500, "PREC": "Accurate", "ALGO": "VeryFast", "ISMEAR": 0, "SIGMA": 0.05,
        "NELM": 300, "NELMIN": 5, "IBRION": 2, "NSW": 300, "ISYM": 0, "LDAU": False, "KPOINTS": (1, 1, 1),
        "EDIFF": (1e-4, 1e-5), "EDIFFG": (-0.05, -0.01), "ISIF": (3, 2),
    },
    "thermo": {"E_H2": -6.8, "E_H2O": -14.22, "zpe_ts": {"O": 0.05, "OH": 0.34, "OOH": 0.37}},
    "eta_window": (0.32, 2.52),                         # keep 0.32 < eta <= 2.52 V
    "descriptor": {
        "n_atoms_max": 96, "r_cut": 6,
        "g2": [[1, 1], [1, 2], [1, 3]], "g4": [[1, 1, 1], [1, 2, 1], [1, 1, -1], [1, 2, -1]],
        "species": ["Na", "Mg", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Rb",
                    "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Rh", "Pd", "Ag", "Cd", "Cs", "Ba", "Os", "Re", "Ir",
                    "Pt", "Au", "Ga", "In", "Sn", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
                    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "Hg", "Tl", "Pb", "Bi", "Li", "Al", "Ru", "O"],
        "shape": (768, 969),                            # (96, 96+96+7560) reshaped C-order
    },
    "targets": ["SLAB", "O", "OH", "OOH"],             # raw total energies (eV)
    "scalers": {"O": ("minmax", "robust"), "OH": ("minmax", "standard"),
                "OOH": ("maxabs", "standard"), "SLAB": ("minmax", "standard")},   # (X, y)
    "committee": {"types": list(range(1, 11)), "folds": 10, "lr": 1e-3, "loss": "mse",
                  "epochs": 100, "batch": 128, "batch_type10": 64},
    "adapt": {"types": [1, 3, 5, 6, 7, 8, 9, 10], "lr": 1e-3, "loss": "mse", "epochs": 25, "batch": 32,
              "folds": 10, "retries": 20, "freeze": False},
    "ga_surrogate": {3: 0.9950695604822077, 5: 0.9965353226220658, 6: 0.996410743935558,
                     7: 0.9938711994655637, 9: 0.9973437346125353},   # adapted SLAB models, R2 weights
    "ga": {"cxpb": 0.5, "mutpb": 0.2, "ngen": 20, "tournsize": 3, "indpb": 0.05,
           "recipe": {"pop": 500, "runs": 25},
           "broad": {"pop": 2000, "runs": 240, "max_elements_init": 3, "max_sites": 16}},
}

# ---------------------------------------------------------------- literature committees & interpretation
def _lgbm(lr, d, n, a, l, ss): return {"boosting_type": "gbdt", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a, "reg_lambda": l, "subsample": ss}
def _xgb(lr, d, n, a, l, ss): return {"booster": "gbtree", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a, "reg_lambda": l, "subsample": ss}
def _cat(lr, d, n, l, ss): return {"boosting_type": "Plain", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_lambda": l, "subsample": ss}
def _rf(crit, d, mf, n): return {"criterion": crit, "max_depth": d, "max_features": mf, "n_estimators": n}
def _gb(crit, lr, loss, d, mf, n): return {"criterion": crit, "learning_rate": lr, "loss": loss, "max_depth": d, "max_features": mf, "n_estimators": n}
def _ada(lr, n): return {"learning_rate": lr, "n_estimators": n}

LIT_TEST_SIZE, LIT_CV = 0.1, 10
ELEMENT_BLOCK = slice(0, 36)      # 32 atomic properties + 4 fractions ("Element" features)
SYNTHESIS_BLOCK = slice(36, None)  # synthesis & test conditions

# Regression on literature data: 11-model GridSearch committee on a 90/10 split,
# committee weight = max(test R2, 0); top-3 members (with tuned params) for interpretation.
LIT_REGRESSION = {
    ("activity", "full"): {
        "LGBM": _lgbm(0.08, 7, 400, 0.01, 1e-4, 0.4), "GB": _gb("mse", 0.1, "huber", 7, "sqrt", 400),
        "RF": _rf("mse", None, "sqrt", 400)},
    ("activity", "hq"): {
        "LGBM": _lgbm(0.16, 13, 100, 0.001, 0, 0.7), "XGB": _xgb(0.02, 13, 400, 0, 1e-5, 0.7),
        "CAT": _cat(0.1, 7, 400, 0.001, 0.9)},
    ("stability", "full"): {
        "XGB": _xgb(0.05, 11, 100, 1e-5, 0, 0.45), "GB": _gb("friedman_mse", 0.05, "lad", 9, "auto", 100),
        "RF": _rf("mae", 11, "auto", 400)},
    ("stability", "hq"): {
        "XGB": _xgb(0.01, 13, 200, 0.001, 0.01, 0.5), "CAT": _cat(0.04, 5, 400, 0.001, 0.65),
        "RF": _rf("mae", 5, "auto", 100)},
}
LIT_XGB_DEPTH = [3, 5, 7, 9, 11, 13, -1]  # XGB depth grid for literature tasks except activity/full

# Level-set estimation: label = target < threshold (eta10 mV; stability log10 mV/h).
# GridSearch scoring f1 on a stratified 90/10 split; member score = mean(acc, F1, AUC of hard labels).
LSE = {
    ("activity", 200, "full"): {
        "CAT": _cat(0.18, 11, 100, 1e-4, 0.65), "LGBM": _lgbm(0.2, 7, 400, 1e-4, 1e-4, 0.4),
        "XGB": _xgb(0.08, 9, 400, 1e-5, 0.001, 0.55)},
    ("activity", 200, "hq"): {
        "LGBM": _lgbm(0.12, 5, 200, 0.001, 1e-5, 0.4), "XGB": _xgb(0.18, 11, 200, 1e-5, 1e-5, 0.65),
        "RF": _rf("entropy", None, "auto", 200)},
    ("activity", 250, "full"): {
        "LGBM": _lgbm(0.18, 11, 200, 1e-4, 0.001, 0.4), "XGB": _xgb(0.08, 11, 200, 1e-5, 0, 0.7),
        "RF": _rf("gini", None, "auto", 200)},
    ("activity", 250, "hq"): {
        "CAT": _cat(0.12, 5, 100, 1e-4, 0.75), "LGBM": _lgbm(0.08, 9, 200, 0, 0, 0.4),
        "XGB": _xgb(0.12, 7, 400, 1e-5, 1e-5, 0.9)},
    ("activity", 300, "full"): {
        "LGBM": _lgbm(0.16, 11, 200, 0, 0, 0.4), "XGB": _xgb(0.15, 11, 100, 0, 0.001, 0.6),
        "CAT": _cat(0.08, 11, 100, 0.01, 1)},
    ("activity", 300, "hq"): {
        "CAT": _cat(0.06, 5, 400, 0.001, 0.95), "GB": _gb("mse", 0.18, "exponential", 9, "auto", 100),
        "RF": _rf("entropy", None, "auto", 400)},
    ("stability", -1, "full"): {
        "CAT": _cat(0.16, 5, 100, 0.01, 0.9), "XGB": _xgb(0.18, 3, 400, 1e-4, 0.001, 0.75),
        "LGBM": _lgbm(0.14, 11, 100, 0, 0.001, 0.4)},
    ("stability", -1, "hq"): {
        "CAT": _cat(0.12, 5, 200, 0.01, 0.75), "LGBM": _lgbm(0.14, 9, 400, 1e-5, 0, 0.4),
        "ADA": _ada(0.15, 400)},
    ("stability", 0, "full"): {
        "CAT": _cat(0.14, 7, 400, 0.001, 0.55), "XGB": _xgb(0.8, 13, 100, 0, 1e-4, 0.85),
        "LGBM": _lgbm(0.08, 7, 50, 1e-4, 1e-4, 0.4)},
    ("stability", 0, "hq"): {
        "CAT": _cat(0.16, 5, 200, 0.01, 0.7), "LGBM": _lgbm(0.15, 9, 50, 0, 0.001, 0.4),
        "RF": _rf("gini", 9, "auto", 100)},
    ("stability", 1, "full"): {
        "CAT": _cat(0.16, 5, 100, 0.001, 0.95), "XGB": _xgb(0.2, 7, 100, 1e-4, 1e-4, 0.65),
        "RF": _rf("gini", None, "auto", 50)},
    ("stability", 1, "hq"): {
        "CAT": _cat(0.006, 9, 100, 1e-5, 0.65), "XGB": _xgb(0.18, 9, 100, 1e-4, 0.001, 0.75),
        "GB": _gb("friedman_mse", 0.12, "exponential", 5, "auto", 50)},
}


def classifier_grids():
    """Classification grids = regression grids with the classifier-specific changes."""
    g = {k: dict(v) for k, v in REGRESSOR_GRIDS.items()}
    g["SVC"] = {k: v for k, v in g.pop("SVR").items() if k != "epsilon"}
    g["XGB"]["max_depth"] = LIT_XGB_DEPTH
    g["GB"]["loss"] = ["deviance", "exponential"]
    g["RF"]["criterion"] = ["gini", "entropy"]
    g["DT"]["criterion"] = ["gini", "entropy"]
    g["ADA"] = {k: v for k, v in g["ADA"].items() if k != "loss"}
    return g


INTERPRET = {"pdp_grid": 100, "pdp_percentiles": (0.05, 0.95), "h_grid_points": 10}

# ---------------------------------------------------------------- unsupervised mining
QUALIFIED_BARS = {"activity": [200, 250, 300], "stability": [-1, 0, 1]}   # target <= bar
APRIORI = {"min_support": 0.004, "min_confidence": 0.2, "min_lift": 1.2, "max_len": (2, 3)}
TSNE = {"literature": {"n_components": 2},
        "al_failure": {"n_components": 2, "perplexity": 75, "learning_rate": 5000, "max_iter": 4250,
                       "early_exaggeration": 42, "metric": "manhattan"}}
DESIGN_SPACE = {"n_elements": 58, "slots": 4, "total": 100, "min_pct": 1, "max_pct": 97}  # broad 4-element composition space
