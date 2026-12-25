# Literature data mining (what pointed the search to Ru-based multi-metal oxides)

Code: `mining.py` (unsupervised) and `interpret.py` (supervised + interpretation). Settings: `config.py` (`APRIORI`, `QUALIFIED_BARS`, `TSNE`, `DESIGN_SPACE`, `LIT_REGRESSION`, `LSE`, `INTERPRET`). Extras: `pip install -e '.[mining]'`.

"Qualified" bars: η10 ≤ 200 / 250 / 300 mV (activity) and log10 decay rate ≤ −1 / 0 / +1 (stability, i.e. ≤ 0.1 / 1 / 10 mV/h). Every analysis runs on the full table and on the high-quality subset.

## Unsupervised

| analysis | call | notes |
|---|---|---|
| correlation | `mining.correlations(task, subset)` | Pearson, Kendall and Spearman over the 54/55 features. Atomic properties correlate strongly with each other; the rest correlate weakly, except annealing time vs temperature. |
| association rules | `mining.association_rules(task, subset, bar, max_len=2 or 3)` | Each row becomes a transaction: dopant symbols, binned conditions (`mining._BINS`), 0/1 flags and a Qualified / Not_Qualified item. Apriori uses support ≥ 0.004, confidence ≥ 0.2 and lift ≥ 1.2. Only rules with "Qualified" on either side are kept, ranked by lift. |
| co-occurrence network | `mining.cooccurrence(task, subset, bar)` → `draw_network(nodes, edges)` | Nodes are elements: size ~ ln(occurrence)², colour = share of qualified records containing the element. Edges are co-occurring pairs: width ~ count, colour = qualified share of the pair. |
| PCA / t-SNE | `mining.embed(task, subset, threshold)` | 2-D embeddings of the unscaled features. Silhouette and Davies–Bouldin scores show that the good-vs-bad label is not separable by simple projection. |
| AL map | `mining.al_failure_tsne()` | t-SNE of all 320 AL syntheses (standardised features), showing where failed syntheses cluster across rounds. |
| search-space size | `mining.design_space_size()` / CLI `space` | C(58, 4) element sets × 7,153 integer % partitions (1–97 %, sum 100) = 3,034,803,310 candidates. Counting the % assignment to each element gives 66,546,325,230. |

## Supervised

- **Regression committees** (`interpret.committee_search(task, subset)`):
  - All model families are grid-searched (neg-MAE, 10-fold) on a 90/10 split.
  - Each member is scored by test R². The committee is the weighted mean with weights max(R², 0) (`committee_predict`).
- **Level-set estimation** (`committee_search(task, subset, threshold=...)`):
  - The binary label is target < threshold.
  - Classifiers are grid-searched with F1 on a stratified split.
  - Member score = mean of accuracy, F1 and AUC (hard labels).
- **Published top-3 members**: `interpret.top_members(task, subset[, threshold])` refits the three best members per task with their tuned hyper-parameters (`LIT_REGRESSION`, `LSE`) and returns models, scores and data.

## Interpretation (score-weighted across the top-3 members, computed on all rows)

- `shap_weighted(models, scores, X)` builds TreeSHAP per member (model-agnostic for AdaBoost) and combines them with score weights.
  - It returns `all`, `element` (32 atomic properties + 4 fractions) and `synthesis` (synthesis and test conditions) Explanations.
  - Use `shap.plots.*` for summary, cohort bar, clustered bar, heatmap and dependence views.
- `pdp2d(models, X, f1, f2)` gives 2-D partial dependence (100-point grid, 5–95th percentiles), averaged over members.
- `h_statistic(models, scores, X, features=None, sample=None)` gives pairwise Friedman H on a 10-point percentile grid per feature.
  - Values are weighted by member score and normalised to [0, 1].
  - The cost scales with pairs × 100 grid points × rows, so pass `features` / `sample` for quick looks.

## Takeaways used downstream

**Activity (full table, ≤ 250 mV)**
- Ir is the most reported element, but Ru has by far the highest qualified share (51.1 % vs 12.8 %).
- Group-1/2 elements (Na, Sr) come close to Ru.
- Paired with another transition metal, Ru raises the qualified share more often than Ir does.
- Rules favour Ru both as primary and as secondary metal, with Sr and Zn as co-dopants. Mn is favoured in the high-quality set, and Co appears among the 3-item rules.

**Stability**
- Ru and Ir have comparable qualified shares by decay rate.
- Longer annealing, annealing at ≥ 500 °C and carbon-paper / Ti-mesh substrates are associated with slower decay.
- Among the 3-item rules, loading > 1 mg cm⁻² is favoured.

**Consequences**
- Every AL candidate must contain a platinum-group host, Ru or Ir (`search.constraints`), drawn from the mined element set (`config.AL_ELEMENTS`, `AL_HOST_ELEMENTS`; see `active_learning.md`).
- RuO2(110) was chosen as the host for the DFT stage (`domain_adaptation.md`).
