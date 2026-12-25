"""Constrained genetic-algorithm search over the AL design space.

Genome (13 genes):
  0-3  element index per slot (1..N into config.AL_ELEMENTS; 0 = empty; slot 1 never empty)
  4-7  precursor molar % per slot
  8    hydrothermal/mixing temperature (C)     9  hydrothermal/mixing time (min)
  10   weak reductant (0/1)  11  solid-state mixing (0/1)  12  post acid wash (0/1)
Everything else (annealing time/atmosphere, electrode, loading, electrolyte...) is fixed
by config.AL_PROTOCOL; annealing temperature is an arm parameter (400 or 500 C).

Arms: objective in {exploit: min consensus eta10, explore: max committee variance}
      x training subset {full, hq} x annealing T {400, 500}.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config
from .committee import Committee
from .features import FEATURES, element_block

GENES = ["e1", "e2", "e3", "e4", "f1", "f2", "f3", "f4",
         "hydro_T", "hydro_time", "hydro_weak_reductant", "hydro_solid_mixing", "post_acid_wash"]


def _sym(i) -> str:
    i = int(i)
    return "None" if i == 0 else config.AL_ELEMENTS[i - 1]


def genomes_to_features(G: np.ndarray, anneal_T: float, protocol: dict | None = None) -> pd.DataFrame:
    p = protocol or config.AL_PROTOCOL
    rows = []
    for g in np.atleast_2d(G):
        hydro = [g[8], g[9], p["hydro_stirring"], p["hydro_strong_reductant"], g[10], g[11]]
        anneal = [anneal_T, p["anneal_time"], p["anneal_stirring"], p["anneal_inert"], p["anneal_reductive"], g[12]]
        test = [p["catalyst_loading"], p["support_loading"], p["support_not_carbon"],
                p["electrode_cp_ti"], p["lsv_scan_rate"], p["proton_conc"]]
        rows.append(element_block([_sym(i) for i in g[:4]]) + list(g[4:8]) + hydro + anneal + test)
    return pd.DataFrame(rows, columns=FEATURES["activity"])


# ---- constraints (sko convention: equality -> 0 when satisfied; inequality -> <= 0) ----
def _host_ids():
    return {config.AL_ELEMENTS.index(s) + 1 for s in config.AL_HOST_ELEMENTS}


def constraints(host_first_two: bool = True):
    def empty_iff_zero(k):
        return lambda x: float((x[k] == 0 and x[k + 4] == 0) or (x[k] != 0 and x[k + 4] != 0)) - 1

    def distinct(k):
        others = [j for j in range(4) if j != k]
        def c(x):
            ok = all(x[k] != x[j] for j in others) or (x[1] == x[2] == x[3] == 0)
            if k >= 2:
                ok = ok or (x[2] == x[3] == 0)
            return float(ok) - 1
        return c

    ru, ir = config.AL_ELEMENTS.index("Ru") + 1, config.AL_ELEMENTS.index("Ir") + 1
    eq = [lambda x: 100 - x[4] - x[5] - x[6] - x[7],
          empty_iff_zero(1), empty_iff_zero(2), empty_iff_zero(3),
          distinct(1), distinct(2), distinct(3),
          lambda x: float(ru in x[:4] or ir in x[:4]) - 1]
    if host_first_two:
        host = _host_ids()
        eq.append(lambda x: float(x[0] in host and x[1] in host) - 1)
    ueq = [lambda x: x[7] - x[6], lambda x: x[6] - x[5], lambda x: x[5] - x[4],
           lambda x: x[10] + x[11] - 1.9]
    return eq, ueq


def feasible(g, host_first_two: bool = True) -> bool:
    eq, ueq = constraints(host_first_two)
    return all(abs(c(g)) < 1e-9 for c in eq) and all(c(g) <= 0 for c in ueq)


def _import_sko():
    import multiprocessing as mp
    orig = mp.set_start_method
    mp.set_start_method = lambda *a, **k: None  # scikit-opt forces 'fork' at import on macOS
    try:
        from sko.GA import GA
        from sko.tools import set_run_mode
    finally:
        mp.set_start_method = orig
    return GA, set_run_mode


def objective(committee: Committee, kind: str, anneal_T: float):
    def f(G):
        X = genomes_to_features(G, anneal_T)
        return committee.predict(X) if kind == "exploit" else -committee.variance(X)
    return f


def run_ga(committee: Committee, kind: str = "exploit", anneal_T: float = 400,
           profile: str = "paper", verbose: bool = False) -> pd.DataFrame:
    """Independent GA runs for one arm -> every feasible genome reached (generation bests and
    final populations of all runs), decoded."""
    if anneal_T not in config.AL_ANNEAL_T:
        raise ValueError(f"anneal_T must be one of {config.AL_ANNEAL_T} (the AL protocol)")
    GA, set_run_mode = _import_sko()
    s = config.GA if profile == "paper" else config.GA_QUICK
    f = objective(committee, kind, anneal_T)
    set_run_mode(f, "vectorization")
    eq, ueq = constraints(s["host_first_two"])
    pool = []
    for r in range(s["runs"]):
        ga = GA(func=f, n_dim=len(GENES), size_pop=s["size_pop"], max_iter=s["max_iter"],
                prob_mut=s["prob_mut"], lb=s["lb"], ub=s["ub"], precision=s["precision"],
                constraint_eq=eq, constraint_ueq=ueq)
        x, _ = ga.run()
        pool += [np.asarray(ga.generation_best_X, float), np.asarray(ga.X, float)]
        if verbose:
            print(f"run {r + 1}/{s['runs']}: {x}")
    G = np.unique(np.vstack(pool), axis=0)
    G = G[[feasible(g, s["host_first_two"]) for g in G]]
    if not len(G):
        raise RuntimeError("GA reached no feasible candidate; use profile='paper'")
    return decode(G, committee, anneal_T, kind, s["host_first_two"])


def decode(G: np.ndarray, committee: Committee, anneal_T: float, kind: str = "exploit",
           host_first_two: bool = True) -> pd.DataFrame:
    X = genomes_to_features(G, anneal_T)
    df = pd.DataFrame(G, columns=GENES)
    for k in range(4):
        df[f"D{k + 1}"] = [_sym(i) for i in G[:, k]]
    df["anneal_T"] = anneal_T
    df["pred_eta10"] = committee.predict(X)
    df["committee_var"] = committee.variance(X)
    df["feasible"] = [feasible(g, host_first_two) for g in G]
    df["objective"] = kind
    cols = ["D1", "D2", "D3", "D4", "f1", "f2", "f3", "f4", "hydro_T", "hydro_time",
            "hydro_weak_reductant", "hydro_solid_mixing", "post_acid_wash", "anneal_T",
            "pred_eta10", "committee_var", "feasible", "objective"]
    return df[cols]


def propose(committee: Committee, kind: str = "exploit", anneal_T: float = 400, n: int = 8,
            profile: str = "paper") -> pd.DataFrame:
    """One arm of an AL batch: feasible GA genomes, ranked, one per composition -> top n."""
    df = run_ga(committee, kind, anneal_T, profile)
    key, asc = ("pred_eta10", True) if kind == "exploit" else ("committee_var", False)
    df = (df.sort_values(key, ascending=asc)
            .drop_duplicates(["D1", "D2", "D3", "D4", "f1", "f2", "f3", "f4"])
            .head(n).reset_index(drop=True))
    if len(df) < n:
        warnings.warn(f"only {len(df)} distinct feasible candidates; use profile='paper'")
    return df
