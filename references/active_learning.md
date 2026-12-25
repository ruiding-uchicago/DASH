# Active learning loop (literature prior → 5 experimental rounds)

Code: `committee.py`, `search.py`, `stability.py`. Settings: `config.py` (`AL_*`, `REGRESSOR_GRIDS`, `GA`, `STABILITY`).

## One round k (k = 1..5)

1. **Training table**: `data.training_table("activity", subset, al_rounds=k-1)` combines the literature rows (full or HQ) with every measured AL row from earlier rounds, then median-imputes. Failed syntheses carry no label and are excluded.
2. **Committee**: `fit_committee(X, y)` builds 11 heterogeneous regressors (`AL_COMMITTEE`).
   - Each member is tuned by exhaustive `GridSearchCV` (10-fold, neg-MAE) over `REGRESSOR_GRIDS` and then refit on all rows.
   - Consensus: weighted mean with `w_i = MAE_best / MAE_i`.
   - Disagreement: population variance of the 11 raw predictions.
3. **Arms**: objective {exploit, explore} × subset {full, hq} × annealing T {400, 500 °C}.
   - exploit: minimise the consensus η10.
   - explore: maximise the committee variance.
4. **Search**: `search.propose(committee, objective, anneal_T, n)` performs `GA["runs"]` independent scikit-opt GA runs. It pools the feasible genomes they reach, ranks them, keeps one per composition and returns the top n (`AL_ARMS_PER_ROUND`).
5. **Synthesis and test**: run them with the fixed protocol (`AL_PROTOCOL`), record η10 in the workbook as a new sheet, and repeat.

Round 5 used exploitation only (16 per arm).

## Design space (13-gene genome; see `search.py` docstring)

- Up to 4 elements drawn from `AL_ELEMENTS` (34). Slot 1 is always filled.
- Molar fractions are integers from 0 to 100.
- Hydrothermal/mixing T is 25–60 °C and time is 120–1440 min in steps of 10.
- Three flags: weak reductant, solid-state mixing, post acid wash. The strong-reductant flag is held at 0 (`AL_PROTOCOL`).

Constraints (penalty method, `search.constraints`):
- Fractions sum to 100.
- A slot is empty exactly when its fraction is 0.
- Elements in a candidate are distinct.
- Ru or Ir is present.
- Slots 1–2 come from `AL_HOST_ELEMENTS` (Ru, Ir and alkali/alkaline-earth metals).
- Fractions are non-increasing from slot 1 to slot 4.
- Weak reductant and solid mixing are not both used.

`mining.design_space_size()` counts the broader composition space (58 elements, 4 slots, 1–97 %): about 3 × 10⁹ candidates, which is why the search uses active learning instead of a grid.

## Stability projection of hits

`stability.project(hours)` takes the measured samples of the final round and predicts each one's log10 decay rate with the stability regressor (`STABILITY`). That regressor is trained on the HQ literature stability table and evaluated under half-cell conditions. The projected overpotential is `η(t) = η10 + 10**rate · t`, which ranks candidates for long-term testing.

## Practical use

- `profile="quick"` (default in the CLI) uses `QUICK_GRIDS` / `GA_QUICK`: about 20 s to fit and about 5 s per GA run.
- `profile="paper"` uses the published grids. The full SVR/LGBM grids are very large (hours on many cores), so use it for faithful reproduction.
- ANN members need the `[ann]` extra. Without it they are skipped with a warning.
- Proposing a new round from your own results: append a sheet with the same columns to the workbook. `load_al_records` treats sheet order as round order.
