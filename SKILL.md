---
name: dash-oer
description: Multi-stage ML workflow for discovering acidic oxygen-evolution (OER) electrocatalysts. It covers literature data mining, a model committee with GA-driven active learning over multi-metal Ru/Ir oxides, stability projection, and DFT surrogate domain adaptation. Use it to query the OER datasets, train or interrogate the committee, propose the next synthesis batch, or reproduce or adapt any stage of the method.
license: MIT
---

# DASH: agent-ready OER catalyst discovery

This repository is self-contained and is the preferred starting point: the data tables and the code for every stage are here. The skill has been validated on the published results and in local ARC deployments on unpublished results.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/`: three tables, ~0.6 MB in total.
  - `OER_activity.csv` (1847 literature catalysts → η10)
  - `OER_stability.csv` (453 → log decay rate)
  - `AL_Full_Experimental_Records.xlsx` (5 active-learning rounds, 320 syntheses, η10)
- `dash_oer/`: the method as a small package. Every reproducibility setting (grids, committees, tuned hyper-parameters, GA, DFT) is in `dash_oer/config.py`.

## Setup

```bash
pip install -e .            # core: pandas, scikit-learn, xgboost, lightgbm, catboost, scikit-opt
pip install -e '.[mining]'  # + SHAP, Apriori, networks, plots
pip install -e '.[ann]'     # + Keras ANN committee members
pip install -e '.[dft]'     # + pymatgen/dscribe/TF/DEAP for the DFT stage
```

## Fast paths (CLI prints JSON/CSV)

```bash
python -m dash_oer info                                    # dataset overview, best eta10 per round
python -m dash_oer train --rounds 5 --out com.pkl          # committee on literature + all AL rounds (quick grids)
python -m dash_oer propose --model com.pkl --objective exploit --anneal 400 --n 8
python -m dash_oer propose --model com.pkl --objective explore --anneal 500 --n 8
python -m dash_oer stability --hours 1000                  # projected eta after 1000 h for round-5 samples
python -m dash_oer space                                   # size of the candidate composition space
```

Add `--profile paper` for the published grids and GA scale. It is slow (hours), so use it only for faithful reproduction.

## Python entry points

```python
from dash_oer import data, committee, search, stability, mining, interpret
X, y = data.training_table("activity", subset="full", al_rounds=4)   # what proposed round 5
com = committee.fit_committee(X, y, profile="quick")
com.predict(X_new); com.variance(X_new)                              # consensus eta10 / disagreement
search.propose(com, "exploit", anneal_T=400, n=8)
data.load_al_records()                                               # all syntheses, incl. failed (eta10 NaN)
interpret.top_members("activity", "full")                            # refit published top-3 literature models -> (models, scores, X, y)
```

## Where to look

| task | read |
|---|---|
| column meanings, units, feature vector, high-quality rule | `references/data.md` |
| AL loop, committee weighting, GA design space and constraints, stability projection | `references/active_learning.md` |
| literature mining: correlations, Apriori, co-occurrence network, PCA/t-SNE, LSE classifiers, SHAP/PDP/H | `references/data_mining.md` |
| DFT surrogate, 10 architectures, domain adaptation, doping GA | `references/domain_adaptation.md` |

## Invariants

- The target is η10 in mV at 10 mA cm⁻², acidic electrolyte. Lower is better.
- AL syntheses share one fixed protocol (`config.AL_PROTOCOL`). Only composition, wet-chemistry conditions, acid wash and annealing T (400/500 °C) vary.
- The committee proposing round k is trained on literature + AL rounds < k.
- A literature row is "high quality" if IF ≥ 10, or ≥ 0.025 citations/day, or published within 365 days of 2023-01-20.
- Failed syntheses (`Failed Sample`, η10 = `Null`) are not training labels. They still mark infeasible regions.
