"""Feature construction: element-property enrichment and fixed-length catalyst vectors.

A catalyst = up to 4 metal precursors (symbol + molar % in precursor) + synthesis
conditions + test conditions. Each metal slot is expanded into 8 atomic properties;
empty slots are all-zero. Slot order is preserved (slot 1 = largest fraction by
convention in the AL design space).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ELEMENT_PROPS = ["mass", "Z", "period", "group", "IP", "EN", "d_electrons", "radius"]

# symbol: [relative atomic mass, atomic number, period, group, first ionization
#          potential (eV), Pauling electronegativity, number of d electrons, atomic radius (pm)]
ELEMENTS: dict[str, list[float]] = {
    "None": [0, 0, 0, 0, 0, 0, 0, 0],
    "Ru": [101.07, 44, 5, 8, 7.5, 2.2, 7, 134],
    "Ir": [192.217, 77, 6, 9, 9.1, 2.2, 7, 136],
    "Mn": [54.938, 25, 4, 7, 7.4, 1.56, 5, 127],
    "Ba": [137.327, 56, 6, 2, 5.19, 0.89, 10, 222],
    "Sr": [87.62, 38, 5, 2, 5.67, 0.95, 10, 215],
    "Na": [22.9897, 11, 3, 1, 5.12, 0.93, 0, 190],
    "Ag": [107.868, 47, 5, 11, 7.54, 1.93, 10, 144],
    "La": [138.905, 57, 6, 3, 5.5, 1.1, 1, 187],
    "Zn": [65.38, 30, 4, 12, 9.35, 1.65, 10, 138],
    "K": [39.0983, 19, 4, 1, 4.32, 0.82, 0, 235],
    "Al": [26.9815, 13, 3, 13, 5.95, 1.61, 0, 143],
    "Au": [196.966, 79, 6, 11, 9.19, 2.54, 10, 144],
    "Pr": [140.904, 59, 6, 3, 5.76, 1.13, 10, 182],
    "Nb": [92.906, 41, 5, 5, 6.76, 1.6, 4, 146],
    "Li": [6.941, 3, 2, 1, 5.37, 0.98, 0, 145],
    "Ca": [40.078, 20, 4, 2, 6.09, 1, 0, 197],
    "Cr": [51.996, 24, 4, 6, 6.74, 1.66, 4, 130],
    "In": [114.818, 49, 5, 13, 8.95, 1.78, 10, 166],
    "Nd": [144.242, 60, 6, 3, 6.31, 1.14, 10, 182],
    "Mo": [95.94, 42, 5, 6, 7.35, 2.16, 5, 139],
    "Ti": [47.867, 22, 4, 4, 6.81, 1.54, 2, 147],
    "W": [183.84, 74, 6, 6, 7.98, 2.36, 4, 141],
    "Zr": [91.224, 40, 5, 4, 6, 1.33, 2, 160],
    "Ce": [140.116, 58, 6, 3, 6.91, 1.12, 1, 181],
    "Re": [186.207, 75, 6, 7, 7.88, 1.9, 5, 137],
    "Ta": [180.947, 73, 6, 5, 7.89, 1.5, 3, 149],
    "Gd": [157.25, 64, 6, 3, 6.65, 1.2, 1, 179],
    "F": [18.9984, 9, 2, 17, 18.6, 3.98, 0, 73],
    "Sm": [150.36, 62, 6, 3, 6.55, 1.1, 10, 181],
    "N": [14.0067, 7, 2, 15, 14.48, 3.04, 0, 92],
    "Er": [167.529, 68, 6, 3, 6.108, 1.23, 10, 178],
    "Sn": [118.71, 50, 5, 14, 7.37, 1.96, 10, 162],
    "Pd": [106.42, 46, 5, 10, 8.3, 2.2, 10, 137],
    "Ni": [58.6934, 28, 4, 10, 7.61, 1.91, 8, 124],
    "Sc": [44.956, 21, 4, 3, 6.57, 1.36, 1, 162],
    "V": [50.942, 23, 4, 5, 6.76, 1.63, 3, 134],
    "Fe": [55.845, 26, 4, 8, 7.83, 1.83, 6, 126],
    "Co": [58.933, 27, 4, 9, 7.81, 1.88, 7, 125],
    "Cu": [63.546, 29, 4, 11, 7.69, 1.9, 10, 128],
    "Ga": [69.723, 31, 4, 13, 5.97, 1.81, 10, 141],
    "Y": [88.905, 39, 5, 3, 6.5, 1.22, 1, 178],
    "Tc": [98.906, 43, 5, 7, 7.28, 1.9, 5, 136],
    "Rh": [102.905, 45, 5, 9, 7.7, 2.28, 8, 134],
    "Cd": [112.411, 48, 5, 12, 8.95, 1.69, 10, 154],
    "Pm": [144.912, 61, 6, 3, 5.55, 1.13, 10, 183],
    "Eu": [151.964, 63, 6, 3, 5.67, 1.2, 10, 199],
    "Tb": [158.925, 65, 6, 3, 6.74, 1.2, 10, 180],
    "Dy": [162.5, 66, 6, 3, 6.82, 1.22, 10, 180],
    "Ho": [164.93, 67, 6, 3, 6.022, 1.23, 10, 179],
    "Tm": [168.934, 69, 6, 3, 6.184, 1.25, 10, 177],
    "Yb": [173.04, 70, 6, 3, 7.06, 1.1, 10, 176],
    "Lu": [174.967, 71, 6, 3, 5.4259, 1.27, 1, 175],
    "Hf": [178.49, 72, 6, 4, 6.8251, 1.3, 2, 167],
    "Os": [190.23, 76, 6, 8, 8.7, 2.2, 6, 135],
    "Pt": [195.084, 78, 6, 10, 8.9, 2.28, 9, 139],
    "Hg": [200.59, 80, 6, 12, 10.39, 2, 10, 157],
    "Tl": [204.383, 81, 6, 13, 6.08, 1.62, 10, 171],
    "Pb": [207.2, 82, 6, 14, 7.38, 2.33, 10, 175],
    "Bi": [208.98, 83, 6, 15, 7.25, 2.02, 10, 170],
    "Mg": [24.3050, 12, 3, 2, 7.61, 1.31, 0, 160],
    "C": [12.0107, 6, 2, 14, 11.22, 2.56, 0, 77],
    "B": [10.811, 5, 2, 13, 8.33, 2.04, 0, 98],
    "P": [30.9737, 15, 3, 15, 10.3, 2.19, 0, 128],
    "S": [32.065, 16, 3, 16, 10.31, 2.58, 0, 127],
    "Sb": [121.760, 51, 5, 15, 8.35, 2.05, 10, 159],
    "Te": [127.6, 52, 5, 16, 9.0096, 2.1, 10, 160],
    "Br": [79.904, 35, 4, 17, 11.8, 2.96, 10, 115],
    "Cl": [35.453, 17, 3, 17, 12.96, 3.16, 0, 99],
    "Si": [28.0855, 14, 3, 14, 8.12, 1.9, 0, 132],
    "Se": [78.96, 34, 4, 16, 9.5, 2.55, 10, 140],
}

SLOTS = 4
ELEMENT_FEATURES = [f"D{k}_{p}" for k in range(1, SLOTS + 1) for p in ELEMENT_PROPS]
FRACTION_FEATURES = [f"D{k}_frac" for k in range(1, SLOTS + 1)]
HYDRO_FEATURES = ["hydro_T", "hydro_time", "hydro_stirring",
                  "hydro_strong_reductant", "hydro_weak_reductant", "hydro_solid_mixing"]
ANNEAL_FEATURES = ["anneal_T", "anneal_time", "anneal_stirring",
                   "anneal_inert", "anneal_reductive", "post_acid_wash"]
ACTIVITY_TEST_FEATURES = ["catalyst_loading", "support_loading", "support_not_carbon",
                          "electrode_cp_ti", "lsv_scan_rate", "proton_conc"]
STABILITY_TEST_FEATURES = ["catalyst_loading", "support_loading", "support_not_carbon",
                           "electrode_cp_ti", "proton_conc", "stab_current_density", "stab_time"]

PROCESS_FEATURES = FRACTION_FEATURES + HYDRO_FEATURES + ANNEAL_FEATURES
FEATURES = {
    "activity": ELEMENT_FEATURES + PROCESS_FEATURES + ACTIVITY_TEST_FEATURES,    # 54
    "stability": ELEMENT_FEATURES + PROCESS_FEATURES + STABILITY_TEST_FEATURES,  # 55
}
TARGET = {"activity": "eta10", "stability": "log_decay_rate"}


def normalize_symbol(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip().lower() in {"", "none", "nan"}:
        return "None"
    return str(s).strip()


def element_block(symbols) -> list[float]:
    """4 symbols -> 32 atomic-property features (empty slot -> zeros)."""
    out: list[float] = []
    for s in symbols:
        out += ELEMENTS[normalize_symbol(s)]
    return out


def enrich(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Canonical table (dopant symbols + process/test columns) -> model feature matrix."""
    sym = df[[f"D{k}" for k in range(1, SLOTS + 1)]].map(normalize_symbol)
    unknown = set(sym.values.ravel()) - set(ELEMENTS)
    if unknown:
        raise KeyError(f"no atomic properties for {sorted(unknown)}")
    elem = pd.DataFrame([element_block(r) for r in sym.values], columns=ELEMENT_FEATURES, index=df.index)
    rest = [c for c in FEATURES[task] if c not in ELEMENT_FEATURES]
    return pd.concat([elem, df[rest].astype(float)], axis=1)[FEATURES[task]]


def catalyst_vector(symbols, fractions, hydro, anneal, test, task: str = "activity") -> pd.DataFrame:
    """Single fixed-length row from parts (used by the GA objective and ad-hoc queries)."""
    row = element_block(symbols) + list(fractions) + list(hydro) + list(anneal) + list(test)
    return pd.DataFrame([row], columns=FEATURES[task])
