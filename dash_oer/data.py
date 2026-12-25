"""Load the three data files into one canonical schema and build training tables.

data/OER_activity.csv                 literature, 1847 rows, target eta10 (mV @ 10 mA cm-2)
data/OER_stability.csv                literature, 453 rows, target log10 decay rate (mV/h)
data/AL_Full_Experimental_Records.xlsx  5 active-learning rounds (sheets 1st..5th_final), target eta10

Column meanings/units: references/data.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, TARGET, enrich, normalize_symbol

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
ACTIVITY_CSV = DATA_DIR / "OER_activity.csv"
STABILITY_CSV = DATA_DIR / "OER_stability.csv"
AL_XLSX = DATA_DIR / "AL_Full_Experimental_Records.xlsx"

_META = {
    "DOI": "doi", "Country": "country", "Facility": "facility", "Journal": "journal",
    "Impact Factor": "impact_factor", "Published Date": "published", "Cited Times": "cited",
    "Number of days until 01/20/2023": "days_to_ref", "Average cited times per day": "cites_per_day",
    "Sample Name": "sample",
}
_LIT = {
    **{f"Metal_Dopant_{k}": f"D{k}" for k in range(1, 5)},
    **{f"Metal_Dopant_{k} Proportion in Precursor ": f"D{k}_frac" for k in range(1, 5)},
    "Hydrothermal Temperature (Celcius degree)": "hydro_T",
    "Hydrothermal Time (min)": "hydro_time",
    "Hydrothermal Still/Strring (0/1)": "hydro_stirring",
    "Hydrothermal Strong Reductant in Liquid (0/1)": "hydro_strong_reductant",
    "Hydrothermal Weak Reductant in Liquid (0/1)": "hydro_weak_reductant",
    "Mixed in Solid or Liquid (0/1)": "hydro_solid_mixing",
    "Annealing Temperature (Celcius Degree)": "anneal_T",
    "Annealing Temerature Rising Rate (Celcius Degree min-1)": "anneal_ramp",
    "Annealing Time (min)": "anneal_time",
    "Annealing Still/Strring (0/1)": "anneal_stirring",
    "Annealing Atomosphere Inert (0/1)": "anneal_inert",
    "Annealing Atomosphere Reductive (0/1)": "anneal_reductive",
    "Post-processing Acid Wash etc. (0/1)": "post_acid_wash",
    "Catalyst Loading (mg cm -2)": "catalyst_loading",
    "Support Material Loading (mg cm -2)": "support_loading",
    "Support is not Carbon (0/1)": "support_not_carbon",
    "Electrode Type_Glassy Carbon/Carbon Paper or Ti Mesh (0/1)": "electrode_cp_ti",
    "Electrolyte Proton Concentration (M)": "proton_conc",
    # activity only
    "LSV Scanning Speed (mV s-1)": "lsv_scan_rate",
    "Electrolyte O2 Saturated (0/1)": "o2_saturated",
    "Overpotential (mV @10 mA cm-2)": "eta10",
    # stability only
    "Stability Current Density (mA cm-2)": "stab_current_density",
    "Stability Test Time (h)": "stab_time",
    "Log (Decay Rate) (mV/h)": "log_decay_rate",
}
_AL = {
    **{f"Metal_Dopant_{k}": f"D{k}" for k in range(1, 5)},
    "Sample Name": "sample", "Category_Label": "arm",
    **{f"Metal_Dopant_{k}_Proportion_Precursor": f"D{k}_frac" for k in range(1, 5)},
    "Hydrothermal/Mixing Temperature (degree)": "hydro_T",
    "Hydrothermal/Mixing Time (min)": "hydro_time",
    "Hydrothermal/Mixing Strring/Ultrasonication": "hydro_stirring",
    "Hydrothermal/Mixing Strong Reductant in Liquid": "hydro_strong_reductant",
    "Hydrothermal/Mixing Weak Reductant in Liquid": "hydro_weak_reductant",
    "Hydrothermal/Mixing Mixed in Solid or Liquired": "hydro_solid_mixing",
    "Annealing Temperature (degree)": "anneal_T",
    "Annealing Rising Rate degree min-1": "anneal_ramp",
    "Annealing Time (min)": "anneal_time",
    "Annealing Stirring": "anneal_stirring",
    "Annealing Inert Atmosphere": "anneal_inert",
    "Annealing Reductive Atmosphere": "anneal_reductive",
    "Post ProcessingAcid Wash/Leaching/Quenching/Ultrasonication": "post_acid_wash",
    "Catalyst Loading (mg cm -2)": "catalyst_loading",
    "Support Material Loading (mg cm -2)": "support_loading",
    "Support not Carbon": "support_not_carbon",
    "Electrode type Glassy Carbon/Carbon Paper (Ti Mesh)": "electrode_cp_ti",
    "LSV Scanning Speed mV s-1": "lsv_scan_rate",
    "Electrolyte Proton Concentration (M)": "proton_conc",
    "O2 saturated/1 for yes": "o2_saturated",
    "Overpotential mV @10 mA cm-2": "eta10",
}


def _symbols(df: pd.DataFrame) -> pd.DataFrame:
    for k in range(1, 5):
        df[f"D{k}"] = df[f"D{k}"].map(normalize_symbol)
    return df


def load_literature(task: str = "activity") -> pd.DataFrame:
    """Literature database in canonical column names ('activity' or 'stability')."""
    path = ACTIVITY_CSV if task == "activity" else STABILITY_CSV
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df = df.rename(columns={**_META, **_LIT})
    return _symbols(df)


def high_quality(df: pd.DataFrame, rule: dict | None = None) -> pd.Series:
    """High-quality literature subset: high-impact OR highly cited OR recent."""
    from .config import HQ_RULE
    r = rule or HQ_RULE
    return ((df["impact_factor"] >= r["min_impact_factor"])
            | (df["cites_per_day"] >= r["min_cites_per_day"])
            | (df["days_to_ref"] <= r["max_days_to_ref"]))


def load_al_records() -> pd.DataFrame:
    """All AL syntheses (5 rounds x 64). eta10 is NaN for failed syntheses."""
    sheets = pd.read_excel(AL_XLSX, sheet_name=None)
    out = []
    for rnd, (name, df) in enumerate(sheets.items(), start=1):
        df = df.rename(columns=_AL)
        df.insert(0, "round", rnd)
        out.append(df)
    df = _symbols(pd.concat(out, ignore_index=True))
    df["eta10"] = pd.to_numeric(df["eta10"], errors="coerce")
    arm = df["arm"].str.lower()
    df["objective"] = np.where(arm.str.startswith("best"), "exploit", "explore")
    df["subset"] = np.where(arm.str.contains("full"), "full", "hq")
    return df


def training_table(task: str = "activity", subset: str = "full", al_rounds: int = 0):
    """(X, y) for a committee.

    Literature rows (optionally HQ-filtered) + AL rows from rounds 1..al_rounds with a
    measured eta10 (activity only). The model that proposed round k was trained with
    al_rounds = k-1. Missing values are median-imputed over the assembled table.
    """
    lit = load_literature(task)
    if subset == "hq":
        lit = lit[high_quality(lit)]
    parts = [lit]
    if task == "activity" and al_rounds > 0:
        al = load_al_records()
        parts.append(al[(al["round"] <= al_rounds) & al["eta10"].notna()])
    df = pd.concat(parts, ignore_index=True)
    X = enrich(df, task)
    y = df[TARGET[task]].astype(float)
    X = X.fillna(X.median(numeric_only=True))
    return X, y


def summary() -> dict:
    """Compact JSON-able overview of the shipped data."""
    act, st, al = load_literature("activity"), load_literature("stability"), load_al_records()
    per_round = (al.groupby("round")
                   .agg(n=("eta10", "size"), measured=("eta10", "count"), best_eta10=("eta10", "min"))
                   .reset_index().to_dict("records"))
    return {
        "literature_activity": {"rows": len(act), "hq_rows": int(high_quality(act).sum()),
                                "features": len(FEATURES["activity"]), "target": "eta10 (mV)"},
        "literature_stability": {"rows": len(st), "hq_rows": int(high_quality(st).sum()),
                                 "features": len(FEATURES["stability"]), "target": "log10 decay rate (mV/h)"},
        "al_rounds": per_round,
    }
