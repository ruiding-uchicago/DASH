"""Unsupervised mining of the literature database and size of the candidate space.

correlations | association rules (Apriori) | element co-occurrence network | PCA / t-SNE |
t-SNE of the AL rounds (where failed syntheses fall) | combinatorial design-space size.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import pandas as pd

from . import config
from .data import high_quality, load_al_records, load_literature, training_table
from .features import FEATURES, enrich


def _lit(task, subset):
    df = load_literature(task)
    return df[high_quality(df)].reset_index(drop=True) if subset == "hq" else df


def correlations(task: str = "activity", subset: str = "full") -> dict:
    """Pearson / Kendall / Spearman matrices over the model features."""
    X, _ = training_table(task, subset)
    return {m: X.corr(method=m) for m in ("pearson", "kendall", "spearman")}


# ---------------------------------------------------------------- association rules
# value bins: [lo, hi) edges; "zero" = separate bin for exactly 0; "exact" = named point values
_BINS = {
    "D1_frac": dict(edges=[25, 50, 75, 100]),
    "D2_frac": dict(edges=[0, 10, 20, 30, 40, 51], zero=True),
    "D3_frac": dict(edges=[0, 5, 15, 25, 34], zero=True),
    "D4_frac": dict(edges=[0, 5, 15, 25], zero=True),
    "hydro_T": dict(edges=[25, 50, 100, 150, 200, 250, 300, 350], exact={25: "RT"}),
    "hydro_time": dict(edges=[0, 60, 180, 360, 720, 1440, 2880]),
    "anneal_T": dict(edges=[25, 200, 300, 400, 500, 600, 800, 1000, 1200], exact={25: "RT"}),
    "anneal_time": dict(edges=[0, 60, 120, 180, 360, 720, 1440], zero=True),
    "catalyst_loading": dict(edges=[0.05, 0.1, 0.2, 0.3, 0.6, 1, 5]),
    "support_loading": dict(edges=[0, 0.1, 0.2, 0.5, 1, 5], zero=True),
    "lsv_scan_rate": dict(edges=[0, 5, 10]),
    "proton_conc": dict(edges=[0, 0.1, 1]),
    "stab_current_density": dict(edges=[0, 10, 50, 100]),
    "stab_time": dict(edges=[0, 10, 25, 50, 100, 500]),
}
_FLAGS = ["hydro_stirring", "hydro_strong_reductant", "hydro_weak_reductant", "hydro_solid_mixing",
          "anneal_stirring", "anneal_inert", "anneal_reductive", "post_acid_wash",
          "support_not_carbon", "electrode_cp_ti"]


def _bin(v, edges, zero=False, exact=None):
    if exact and v in exact:
        return exact[v]
    if zero and v == 0:
        return "0"
    if v < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= v < hi:
            return f"{lo}-{hi}"
    return f">={edges[-1]}"


def transactions(task: str = "activity", subset: str = "full", bar: float = 250) -> list[list[str]]:
    """One item list per literature row: dopants, binned conditions, flags, and Qualified / Not_Qualified."""
    df = _lit(task, subset)
    target = "eta10" if task == "activity" else "log_decay_rate"
    cols = [c for c in _BINS if c in df.columns]
    num = df[cols].astype(float)
    num = num.fillna(num.median())
    out = []
    for i in range(len(df)):
        row = [f"D{k}={df.at[i, f'D{k}']}" for k in range(1, 5)]
        row += [f"{c}:{_bin(num.at[i, c], **_BINS[c])}" for c in cols]
        row += [f"{c}={int(df.at[i, c])}" for c in _FLAGS]
        row.append("Qualified" if df.at[i, target] <= bar else "Not_Qualified")
        out.append(row)
    return out


def association_rules(task: str = "activity", subset: str = "full", bar: float = 250, max_len: int = 2) -> pd.DataFrame:
    """Rules with 'Qualified' on either side, ranked by lift (mlxtend Apriori)."""
    from mlxtend.frequent_patterns import apriori, association_rules as rules
    from mlxtend.preprocessing import TransactionEncoder
    a = config.APRIORI
    T = transactions(task, subset, bar)
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(T).transform(T), columns=te.columns_)
    freq = apriori(onehot, min_support=a["min_support"], use_colnames=True, max_len=max_len)
    r = rules(freq, metric="lift", min_threshold=a["min_lift"])
    r = r[r["confidence"] >= a["min_confidence"]]
    q = frozenset({"Qualified"})
    r = r[(r["consequents"] == q) | (r["antecedents"] == q)]
    return (r[["antecedents", "consequents", "support", "confidence", "lift"]]
            .sort_values("lift", ascending=False).reset_index(drop=True))


# ---------------------------------------------------------------- co-occurrence network
def cooccurrence(task: str = "activity", subset: str = "full", bar: float = 250):
    """-> nodes (element, occurrence, qualified ratio), edges (a, b, co-occurrence, qualified ratio)."""
    df = _lit(task, subset)
    target = "eta10" if task == "activity" else "log_decay_rate"
    sets = [set(s for s in r if s != "None") for r in df[["D1", "D2", "D3", "D4"]].values]
    ok = (df[target] <= bar).values
    occ = Counter(e for s in sets for e in s)
    nodes = pd.DataFrame([(e, n, ok[[e in s for s in sets]].mean()) for e, n in occ.most_common()],
                         columns=["element", "occurrence", "qualified_ratio"])
    edges = []
    for a, b in itertools.combinations(nodes["element"], 2):
        m = np.array([a in s and b in s for s in sets])
        edges.append((a, b, int(m.sum()), ok[m].mean() if m.any() else 0.0))
    edges = pd.DataFrame(edges, columns=["a", "b", "cooccurrence", "qualified_ratio"])
    return nodes, edges


def draw_network(nodes: pd.DataFrame, edges: pd.DataFrame, path: str | None = None, size_scale=50, width_div=10):
    """Spring layout; node size ~ ln(occurrence)^2, colour = qualified ratio; edge width ~ co-occurrence."""
    import matplotlib.pyplot as plt
    import networkx as nx
    E = edges[edges["cooccurrence"] > 0]
    G = nx.from_pandas_edgelist(E, "a", "b", edge_attr=True)
    info = nodes.set_index("element")
    order = list(G.nodes)
    fig = plt.figure(figsize=(15, 8))
    nx.draw_spring(G, with_labels=True, font_size=25, style="dashed",
                   node_size=[np.log(info.at[n, "occurrence"]) ** 2 * size_scale for n in order],
                   node_color=[plt.cm.magma_r(info.at[n, "qualified_ratio"]) for n in order],
                   edge_color=[d["qualified_ratio"] for *_, d in G.edges(data=True)], edge_cmap=plt.cm.magma_r,
                   width=[d["cooccurrence"] / width_div for *_, d in G.edges(data=True)])
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- dimensionality reduction
def embed(task: str = "activity", subset: str = "full", threshold: float = 250) -> dict:
    """PCA and t-SNE of the (unscaled) feature matrix; separability of target < threshold."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    X, y = training_table(task, subset)
    lab = (y < threshold).astype(int).values
    out = {"label": lab}
    for name, model in (("pca", PCA(n_components=2)), ("tsne", TSNE(**config.TSNE["literature"]))):
        Z = model.fit_transform(X.values)
        out[name] = Z
        out[f"{name}_silhouette"] = silhouette_score(Z, lab)
        out[f"{name}_dbi"] = davies_bouldin_score(Z, lab)
    return out


def al_failure_tsne() -> tuple[pd.DataFrame, float]:
    """t-SNE of all AL syntheses (standardised features) -> coordinates + failed/successful silhouette."""
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    al = load_al_records()
    X = StandardScaler().fit_transform(enrich(al, "activity")[FEATURES["activity"]])
    Z = TSNE(**config.TSNE["al_failure"]).fit_transform(X)
    df = al[["round", "sample", "arm", "objective", "eta10"]].assign(failed=al["eta10"].isna(), x=Z[:, 0], y=Z[:, 1])
    return df, silhouette_score(Z, df["failed"].astype(int))


# ---------------------------------------------------------------- design-space size
def _count(slots, total, lo, hi, ordered: bool, floor=None):
    if slots == 0:
        return int(total == 0)
    start = lo if ordered or floor is None else max(lo, floor)
    return sum(_count(slots - 1, total - v, lo, hi, ordered, v) for v in range(start, min(hi, total) + 1))


def design_space_size(**kw) -> dict:
    """Candidate count: C(n_elements, slots) x integer % splits (each slot in [min_pct, max_pct], sum = total)."""
    p = {**config.DESIGN_SPACE, **kw}
    elem = math.comb(p["n_elements"], p["slots"])
    parts = _count(p["slots"], p["total"], p["min_pct"], p["max_pct"], ordered=False)
    ordered = _count(p["slots"], p["total"], p["min_pct"], p["max_pct"], ordered=True)
    return {"element_combinations": elem, "fraction_partitions": parts, "fraction_assignments": ordered,
            "candidates": elem * parts, "candidates_with_assignment": elem * ordered}
