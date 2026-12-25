# Data

Three files in `data/`. Load them through `dash_oer.data`, which renames every column to the canonical names below.

| file | rows | content | target |
|---|---|---|---|
| `OER_activity.csv` | 1847 | acidic-OER catalysts curated from the literature | `eta10`: overpotential at 10 mA cm⁻² (mV) |
| `OER_stability.csv` | 453 | literature stability tests | `log_decay_rate`: log10 of the overpotential decay rate (mV/h) |
| `AL_Full_Experimental_Records.xlsx` | 5 sheets × 64 | in-house active-learning syntheses, sheets `1st_final` … `5th_final` = rounds 1–5 | `eta10` (mV); `Null` = failed synthesis |

## Literature columns

| CSV column | canonical | meaning / unit |
|---|---|---|
| DOI, Country, Facility, Journal | doi, country, facility, journal | provenance |
| Impact Factor, Cited Times | impact_factor, cited | journal IF; citations at collection |
| Published Date, Number of days until 01/20/2023 | published, days_to_ref | age relative to 2023-01-20 |
| Average cited times per day | cites_per_day | citations / day |
| Sample Name | sample | catalyst label in the source paper |
| Metal_Dopant_1..4 | D1..D4 | metal symbols of the precursors (`None` = empty slot) |
| Metal_Dopant_k Proportion in Precursor | Dk_frac | molar % of metal k in the precursor (sums to 100) |
| Hydrothermal Temperature / Time | hydro_T (°C), hydro_time (min) | wet-chemistry step |
| Hydrothermal Still/Strring (0/1) | hydro_stirring | 1 = stirred/ultrasonicated |
| Hydrothermal Strong / Weak Reductant in Liquid (0/1) | hydro_strong_reductant, hydro_weak_reductant | e.g. NaBH4 vs. mild reductants |
| Mixed in Solid or Liquid (0/1) | hydro_solid_mixing | 1 = solid-state/ball-mill mixing |
| Annealing Temperature / Time | anneal_T (°C), anneal_time (min) | |
| Annealing Temerature Rising Rate | anneal_ramp (°C/min) | kept for reference; not a model feature |
| Annealing Still/Strring, Atomosphere Inert, Atomosphere Reductive (0/1) | anneal_stirring, anneal_inert, anneal_reductive | air annealing = 0/0 |
| Post-processing Acid Wash etc. (0/1) | post_acid_wash | acid wash/leaching/quench |
| Catalyst Loading, Support Material Loading | catalyst_loading, support_loading (mg cm⁻²) | |
| Support is not Carbon (0/1) | support_not_carbon | |
| Electrode Type_Glassy Carbon/Carbon Paper or Ti Mesh (0/1) | electrode_cp_ti | 0 = glassy carbon, 1 = carbon paper / Ti mesh |
| Electrolyte Proton Concentration | proton_conc (M) | |
| LSV Scanning Speed (activity) | lsv_scan_rate (mV/s) | |
| Electrolyte O2 Saturated (activity) | o2_saturated | kept for reference; not a model feature |
| Stability Current Density, Stability Test Time (stability) | stab_current_density (mA cm⁻²), stab_time (h) | |

## AL workbook

The columns follow the same order and meaning as the literature columns, without provenance. Two extra columns:
- `Sample Name`: for example `B4_400_BEST_#1_Full`, which encodes round, annealing T, objective and training subset. Failed syntheses are named `Failed Sample`.
- `Category_Label` (→ `arm`): objective (`best` / `variance`), training subset (full / high quality) and annealing T. The loader derives `objective` (best→exploit, variance→explore), `subset` and `round`.

Each of rounds 1–4 has 8 arms × 8 samples. Round 5 is pure exploitation: 4 arms × 16 samples.

Protocol columns are constant across all rows: annealing 360 min in air at 1.67 °C/min, 0.5 mg cm⁻² on glassy carbon, LSV at 10 mV/s, 1 M H⁺, O₂-saturated. These are `config.AL_PROTOCOL`.

## Model feature vector

`features.FEATURES["activity"]` has 54 columns. `features.FEATURES["stability"]` has 55.

| block | columns |
|---|---|
| element properties, 4 slots × 8 | `D{k}_{mass, Z, period, group, IP, EN, d_electrons, radius}`; empty slot = 0 |
| composition | `D1_frac … D4_frac` |
| hydrothermal/mixing | `hydro_T, hydro_time, hydro_stirring, hydro_strong_reductant, hydro_weak_reductant, hydro_solid_mixing` |
| annealing | `anneal_T, anneal_time, anneal_stirring, anneal_inert, anneal_reductive, post_acid_wash` |
| test, activity | `catalyst_loading, support_loading, support_not_carbon, electrode_cp_ti, lsv_scan_rate, proton_conc` |
| test, stability | `catalyst_loading, support_loading, support_not_carbon, electrode_cp_ti, proton_conc, stab_current_density, stab_time` |

Atomic properties are in `features.ELEMENTS` (70 symbols). Missing numeric values are filled with the column median of the assembled table, computed separately for full/HQ and for each round.

## High-quality subset

A row is high quality if any of these holds: `impact_factor ≥ 10`, `cites_per_day ≥ 0.025`, or `days_to_ref ≤ 365` (`config.HQ_RULE`).
- Activity: 1358 / 1847 rows.
- Stability: 345 / 453 rows.

AL rows count as high quality and enter both subsets.
