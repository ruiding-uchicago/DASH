"""DFT surrogate committee, domain adaptation (A -> B) and GA doping search on RuO2(110).

Pipeline: random multi-doped Ru32O64 slabs -> VASP (slab, O*, OH*, OOH*) -> eta filter ->
SM+Ewald+ACSF descriptor -> 10-architecture committee on domain A -> fine-tune on domain B
-> cross-domain check -> GA over dopant sites with the adapted SLAB committee as energy.
All settings: config.DFT.  Extras: pip install 'dash-oer[dft]'.  Labels come from VASP runs with config.DFT['vasp'].
"""
from __future__ import annotations

import os
import random

import numpy as np

from . import config

C = config.DFT


# ------------------------------------------------------------------ 1. structures
def base_slab(bulk=None):
    """RuO2(110) 2x2 slab (Ru32O64). `bulk`: pymatgen Structure; default = MP entry via $MP_API_KEY."""
    from pymatgen.analysis.adsorption import reorient_z
    from pymatgen.core.surface import generate_all_slabs
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    if bulk is None:
        from mp_api.client import MPRester
        with MPRester(os.environ["MP_API_KEY"]) as mpr:
            bulk = mpr.get_structure_by_material_id(C["mp_id"])
    s = reorient_z(SpacegroupAnalyzer(bulk).get_conventional_standard_structure())
    p = C["slab"]
    slabs = {sl.miller_index: sl for sl in generate_all_slabs(
        s, p["max_index"], p["min_slab"], p["min_vacuum"], center_slab=p["center_slab"])}
    slab = slabs[p["miller"]]
    slab.make_supercell(p["supercell"])
    return slab


def ru_sites(slab) -> list[int]:
    return [i for i, site in enumerate(slab) if site.specie.symbol == "Ru"]


def doped_slab(slab, domain: str = "A"):
    """One random 2-dopant configuration; returns the species-sorted structure."""
    A, Bx = C["elements_A"], C["elements_B_extra"]
    if domain == "A":
        dop = random.sample(A, C["n_dopants"])
    else:
        dop = ([random.choice(A), random.choice(Bx)] if random.random() < C["B_mixed_pair_prob"]
               else random.sample(Bx, C["n_dopants"]))
    target = ru_sites(slab)
    order = list(range(len(target)))
    random.shuffle(order)
    lo, hi = C["dopant_ratio"]
    r = [random.uniform(lo, hi) for _ in dop]
    cuts = [int(c * len(target)) for c in np.cumsum(r)]
    s = slab.copy()
    start = 0
    for el, end in zip(dop, cuts):
        for j in order[start:end]:
            s.replace(target[j], el)
        start = end
    return s.get_sorted_structure()


def adsorbate_structures(relaxed_slab, metal: str = "Ru") -> dict:
    """O*/OH*/OOH* on the top-surface site whose binding O is closest to `metal` relative to lattice O."""
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.core import Molecule

    out = {}
    for name, atoms in C["adsorbates"].items():
        mol = Molecule([a for a, _ in atoms], [xyz for _, xyz in atoms])
        n = len(atoms)
        best = (np.inf, None)
        for st in AdsorbateSiteFinder(relaxed_slab).generate_adsorption_structures(mol, repeat=[1, 1, 1]):
            o = st[len(st) - n]
            sub = st[: len(st) - n]
            d = [(o.distance(x), x.specie.symbol) for x in sub]
            dm, sm = min((t for t in d if t[1] not in ("O", "F", "I", "Br")), key=lambda t: t[0])
            dx = min(t[0] for t in d if t[1] in ("O", "F", "I", "Br"))
            if sm == metal and dm / dx < best[0]:
                best = (dm / dx, st)
        out[name] = best[1]
    return out


# ------------------------------------------------------------------ 2. energetics
def free_energies(E_slab, E_O, E_OH, E_OOH) -> dict:
    """AEM free energies (eV) and theoretical overpotential (V) from VASP total energies."""
    t = C["thermo"]
    H2, H2O, z = t["E_H2"], t["E_H2O"], t["zpe_ts"]
    gO = E_O + z["O"] + H2 - E_slab - H2O
    gOH = E_OH + z["OH"] + 0.5 * H2 - E_slab - H2O
    gOOH = E_OOH + z["OOH"] + 1.5 * H2 - E_slab - 2 * H2O
    steps = [gOH, gO - gOH, gOOH - gO, 4.92 - gOOH]
    eta = max(steps) - 1.23
    lo, hi = C["eta_window"]
    return {"dG_O": gO, "dG_OH": gOH, "dG_OOH": gOOH, "steps": steps, "eta": eta, "keep": lo < eta <= hi}


# ------------------------------------------------------------------ 3. descriptor
def featurizer():
    """atoms (ase) -> (768, 969) array: [SineMatrix | EwaldSumMatrix | ACSF] rows, reshaped."""
    from dscribe.descriptors import ACSF, EwaldSumMatrix, SineMatrix

    d = C["descriptor"]
    n = d["n_atoms_max"]
    sm = SineMatrix(n_atoms_max=n, permutation="sorted_l2", sparse=False)
    ew = EwaldSumMatrix(n_atoms_max=n, permutation="none", sparse=False)
    acsf = ACSF(species=d["species"], r_cut=d["r_cut"], periodic=True, g2_params=d["g2"], g4_params=d["g4"])

    def f(atoms):
        x = np.concatenate([sm.create(atoms).reshape(n, n), ew.create(atoms).reshape(n, n),
                            acsf.create(atoms)], axis=1)
        return np.around(x.reshape(d["shape"]), 8)
    return f


def featurize_structure(structure, f=None):
    from pymatgen.io.ase import AseAtomsAdaptor
    f = f or featurizer()
    return f(AseAtomsAdaptor.get_atoms(structure.get_sorted_structure()))


# ------------------------------------------------------------------ 4. committee / adaptation
def build(kind: int, shape=None):
    """Committee member architectures 1-10 (single regression output)."""
    import keras
    from keras import layers as L

    shape = tuple(shape or C["descriptor"]["shape"])
    tcn = dict(nb_filters=64, kernel_size=2, nb_stacks=1, dilations=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
               padding="causal", use_skip_connections=True, dropout_rate=0.0, activation="relu",
               kernel_initializer="he_normal", use_batch_norm=False, use_layer_norm=False)
    if kind in (7, 8):
        from tcn import TCN
    stacks = {
        1: lambda: [L.Bidirectional(L.LSTM(100))],
        2: lambda: [L.SimpleRNN(100, return_sequences=True, activation="relu"), L.SimpleRNN(100)],
        3: lambda: [L.GRU(100, return_sequences=True, activation="relu"), L.GRU(100)],
        4: lambda: [L.Conv1D(32, 3, activation="relu"), L.MaxPooling1D(2), L.Flatten(), L.Dense(10, activation="relu")],
        5: lambda: [L.Conv1D(64, 3, activation="relu"), L.Conv1D(32, 3, activation="relu"), L.MaxPooling1D(2),
                    L.Conv1D(16, 3, activation="relu"), L.MaxPooling1D(2), L.Flatten(),
                    L.Dense(100, activation="relu"), L.Dense(50, activation="relu")],
        6: lambda: [L.Conv1D(64, 3, activation="relu"), L.Conv1D(64, 3, activation="relu"), L.MaxPooling1D(2),
                    L.Flatten(), L.RepeatVector(1), L.LSTM(200, activation="relu", return_sequences=True),
                    L.TimeDistributed(L.Dense(100, activation="relu")), L.TimeDistributed(L.Dense(1)), L.Flatten()],
        7: lambda: [TCN(return_sequences=False, **tcn)],
        8: lambda: [TCN(return_sequences=True, **tcn), TCN(return_sequences=False)],
        9: lambda: [L.Conv1D(128, 2, activation="relu"), L.Conv1D(64, 2, activation="relu"), L.MaxPooling1D(2),
                    L.Conv1D(32, 2, activation="relu"), L.MaxPooling1D(2), L.Flatten(), L.Dense(100, activation="relu")],
        10: lambda: [L.Reshape(shape + (1,)), L.Conv2D(32, 2, activation="relu"), L.MaxPooling2D(2),
                     L.Conv2D(16, 2, activation="relu"), L.MaxPooling2D(2), L.Flatten(), L.Dense(100, activation="relu")],
    }
    head = [] if kind == 6 else [L.Dense(1, activation="linear")]
    return keras.Sequential([keras.Input(shape)] + stacks[kind]() + head)


def scalers(target: str):
    from sklearn import preprocessing as P
    make = {"minmax": lambda: P.MinMaxScaler((0, 1)), "standard": P.StandardScaler,
            "robust": P.RobustScaler, "maxabs": P.MaxAbsScaler}
    xs, ys = C["scalers"][target]
    return make[xs](), make[ys]()


def _scale(X, y, target):
    sx, sy = scalers(target)
    w = X.shape[-1]
    Xs = sx.fit_transform(X.reshape(-1, w)).reshape(X.shape).astype("float32")
    ys = sy.fit_transform(np.asarray(y, float).reshape(-1, 1))
    return Xs, ys, sx, sy


def _metrics(sy, pred, true):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    p = sy.inverse_transform(np.asarray(pred).reshape(-1, 1)).ravel()
    t = sy.inverse_transform(np.asarray(true).reshape(-1, 1)).ravel()
    mse = mean_squared_error(t, p)
    return {"mse": mse, "rmse": mse ** 0.5, "mae": mean_absolute_error(t, p), "r2": r2_score(t, p),
            "frac_within_0.05eV": float(np.mean(np.abs(p - t) < 0.05))}


def _cv_best(make_model, Xs, ys, sy, folds, epochs, batch, lr, loss, repeats=1):
    import keras
    from sklearn.model_selection import KFold
    best, best_m, scores = None, {"r2": -np.inf}, []
    for _ in range(repeats):
        for tr, te in KFold(folds, shuffle=True).split(Xs):
            m = make_model()
            m.compile(optimizer=keras.optimizers.Adam(lr), loss=loss)
            m.fit(Xs[tr], ys[tr], batch_size=batch, epochs=epochs, validation_data=(Xs[te], ys[te]), verbose=0)
            met = _metrics(sy, m.predict(Xs[te], verbose=0), ys[te])
            scores.append(met)
            if met["r2"] > best_m["r2"]:
                best, best_m = m, met
    return best, best_m, scores


def train_committee(X, y, target: str, types=None, domain: str = "A") -> dict:
    """10-fold CV per architecture; keep the best-fold model. Returns {type: (model, metrics, x_scaler, y_scaler)}."""
    p = C["committee"]
    Xs, ys, sx, sy = _scale(X, y, target)
    out = {}
    for k in types or p["types"]:
        batch = p["batch_type10"] if (k == 10 and domain == "A") else p["batch"]
        m, met, _ = _cv_best(lambda: build(k, X.shape[1:]), Xs, ys, sy, p["folds"],
                             p["epochs"], batch, p["lr"], p["loss"])
        out[k] = (m, met, sx, sy)
    return out


def _model_of(entry):
    """Model inside a committee entry: train_committee stores (model, metrics, x_scaler, y_scaler)."""
    return entry[0] if isinstance(entry, tuple) else entry


def adapt(pretrained: dict, X_B, y_B, target: str, types=None) -> dict:
    """Fine-tune committee-A models on domain B (all layers trainable, restarts from A weights)."""
    import keras
    p = C["adapt"]
    Xs, ys, sx, sy = _scale(X_B, y_B, target)
    out = {}
    for k in types or p["types"]:
        src = _model_of(pretrained[k])

        def make():
            m = keras.models.clone_model(src)
            m.set_weights(src.get_weights())
            for layer in m.layers:
                layer.trainable = not p["freeze"]
            return m
        m, met, _ = _cv_best(make, Xs, ys, sy, p["folds"], p["epochs"], p["batch"],
                             p["lr"], p["loss"], repeats=p["retries"])
        out[k] = (m, met, sx, sy)
    return out


def cross_domain(models: dict, X, y, target: str) -> dict:
    """Evaluate trained members on another domain (inference only, 10 KFold test folds)."""
    from sklearn.model_selection import KFold
    Xs, ys, sx, sy = _scale(X, y, target)
    res = {}
    for k, entry in models.items():
        m = _model_of(entry)
        s = [_metrics(sy, m.predict(Xs[te], verbose=0), ys[te])
             for _, te in KFold(10, shuffle=True).split(Xs)]
        res[k] = {key: (float(np.mean([d[key] for d in s])), float(np.std([d[key] for d in s]))) for key in s[0]}
    return res


# ------------------------------------------------------------------ 5. GA doping search
def surrogate(adapted_slab_models: dict):
    """structure -> R2-weighted mean predicted slab energy (eV) of the selected adapted SLAB members."""
    f = featurizer()
    w = C["ga_surrogate"]

    def energy(structure):
        x = featurize_structure(structure, f)
        e = []
        for k in w:
            m, _, sx, sy = adapted_slab_models[k]
            xs = sx.transform(x.reshape(-1, x.shape[-1])).reshape((1,) + x.shape).astype("float32")
            e.append(sy.inverse_transform(m.predict(xs, verbose=0).reshape(-1, 1))[0, 0])
        return float(np.dot(e, list(w.values())) / sum(w.values()))
    return energy


def _deap():
    from deap import base, creator, tools
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)
    return base, creator, tools


def ga_recipe(slab, recipe: list[str], energy, pop: int | None = None):
    """Best placement of a fixed dopant recipe (e.g. ['Ca','Ca','Ca','Mn','Mn','Pr']) on distinct sites."""
    from deap import algorithms
    base, creator, tools = _deap()
    g = C["ga"]
    pool = ru_sites(slab)

    def decode(ind):
        s = slab.copy()
        for site, el in zip(ind, recipe):
            s.replace(site, el)
        return s

    def fix(ind):
        seen = set()
        for i, v in enumerate(ind):
            if v in seen:
                ind[i] = random.choice([p for p in pool if p not in ind])
            seen.add(ind[i])
        return ind

    tb = base.Toolbox()
    tb.register("individual", lambda: creator.Individual(random.sample(pool, len(recipe))))
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", lambda ind: (energy(decode(ind)),))
    tb.register("mate", lambda a, b: tuple(fix(x) for x in tools.cxTwoPoint(a, b)))
    tb.register("mutate", lambda a: (fix(tools.mutShuffleIndexes(a, indpb=g["indpb"])[0]),))
    tb.register("select", tools.selTournament, tournsize=g["tournsize"])
    hof = tools.HallOfFame(1)
    algorithms.eaSimple(tb.population(pop or g["recipe"]["pop"]), tb, cxpb=g["cxpb"], mutpb=g["mutpb"],
                        ngen=g["ngen"], halloffame=hof, verbose=False)
    return list(zip(hof[0], recipe)), hof[0].fitness.values[0]


def ga_broad(slab, energy, elements=None, pop: int | None = None):
    """Free search: which elements on which sites (<= max_sites substitutions) minimize the energy."""
    from deap import algorithms
    base, creator, tools = _deap()
    g, b = C["ga"], C["ga"]["broad"]
    elements = elements or C["elements_A"] + C["elements_B_extra"]
    pool = ru_sites(slab)

    def new():
        els = random.sample(elements, random.randint(1, b["max_elements_init"]))
        sites = random.sample(pool, random.randint(1, b["max_sites"]))
        return creator.Individual([(s, random.choice(els)) for s in sites])

    def fix(ind):
        used = set()
        for i, (s, el) in enumerate(ind):
            if s in used:
                s = random.choice([p for p in pool if p not in used])
                ind[i] = (s, el)
            used.add(s)
        return ind

    def mate(a, b_):
        cut = random.randint(0, min(len(a), len(b_)))
        a[cut:], b_[cut:] = b_[cut:], a[cut:]
        return fix(a), fix(b_)

    def mutate(ind):
        for i, (s, el) in enumerate(ind):
            if random.random() < g["indpb"]:
                ind[i] = (random.choice(pool), el) if random.random() < 0.5 else (s, random.choice(elements))
        return (fix(ind),)

    def decode(ind):
        s = slab.copy()
        for site, el in ind:
            s.replace(site, el)
        return s

    tb = base.Toolbox()
    tb.register("population", tools.initRepeat, list, new)
    tb.register("evaluate", lambda ind: (energy(decode(ind)),))
    tb.register("mate", mate)
    tb.register("mutate", mutate)
    tb.register("select", tools.selTournament, tournsize=g["tournsize"])
    hof = tools.HallOfFame(1)
    algorithms.eaSimple(tb.population(pop or b["pop"]), tb, cxpb=g["cxpb"], mutpb=g["mutpb"],
                        ngen=g["ngen"], halloffame=hof, verbose=False)
    return list(hof[0]), hof[0].fitness.values[0]
