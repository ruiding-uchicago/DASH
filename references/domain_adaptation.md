# DFT surrogate with domain adaptation (RuO2(110) doping)

Code: `dft.py`. Settings: `config.DFT`. Extras: `pip install 'dash-oer[dft]'`. Labels come from VASP (`DFT["vasp"]`).

The aim is to find stable dopant arrangements in Ru-based oxides that contain elements, such as rare earths, Ta and Hf, for which DFT data is scarce. A surrogate is pretrained on a large, cheap source domain and then fine-tuned on a small target domain.

## Pipeline

1. **Slab**: `base_slab()` builds rutile RuO2 (Materials Project `mp-825`, read via `$MP_API_KEY`, or pass a bulk `Structure`). It takes the conventional cell, the (110) slab (≥12 Å slab, ≥15 Å vacuum) and a 2×2 supercell, giving Ru32O64.
2. **Configurations**: `doped_slab(slab, domain)` substitutes 2 random dopants, each on 5–35 % of the 32 Ru sites.
   - Domain A: 6000 configurations from 23 dopants (`elements_A`).
   - Domain B: 1500 configurations. With p = 0.5 the pair is one A element + one `elements_B_extra` element; otherwise both are B-extra.
3. **DFT**: VASP settings are in `DFT["vasp"]`. Relax the clean slab first.
   - Then `adsorbate_structures(relaxed)` places O*, OH* and OOH* on the top-surface site whose binding O is closest to Ru relative to lattice O.
4. **Labels**: `free_energies(E_slab, E_O, E_OH, E_OOH)` gives AEM ΔG values and η.
   - Constants are in `DFT["thermo"]`.
   - Keep a structure only if 0.32 < η ≤ 2.52 V. 3,973 A and 963 B structures pass this filter.
   - Targets are the 4 raw total energies (SLAB, O, OH, OOH), each predicted from the unrelaxed doped slab.
5. **Descriptor**: `featurizer()` concatenates per atom [SineMatrix | EwaldSumMatrix | ACSF(60 species, r_cut 6)] into (96, 7752), reshaped to (768, 969).
6. **Committee A**: `train_committee(X_A, y_A, target)` trains 10 Keras architectures (`build(1..10)`).
   - Architectures: BiLSTM, SimpleRNN, GRU, 1-layer CNN, multi-layer CNN, CNN-LSTM, TCN, 2×TCN, wide CNN, Conv2D.
   - Each target has its own scaler pair (`DFT["scalers"]`).
   - Training uses 10-fold CV, Adam, MSE, and keeps the best fold per architecture.
7. **Adaptation**: `adapt(committee_A_models, X_B, y_B, target)` restarts from the A weights with all layers trainable. It fine-tunes on B with a short schedule, repeats the CV `retries` times and keeps the best fold. The adapted committee uses types 1, 3, 5–10.
8. **Cross-domain check**: `cross_domain(models, X_other, y_other, target)`.
   - A→B and B→A models do not transfer directly (negative R²), which motivates fine-tuning.
   - Adapted models stay usable on A (R² ≈ 0.8–0.9), so forgetting is limited.
9. **GA**: `surrogate(adapted_SLAB_models)` is the R²-weighted mean slab energy of adapted SLAB types 3, 5, 6, 7 and 9 (`ga_surrogate`).
   - `ga_recipe(slab, ['Ca','Ca','Ca','Mn','Mn','Pr'], energy)` places a fixed experimental composition on distinct Ru sites.
   - `ga_broad(slab, energy)` searches freely over 49 elements with ≤ 16 substitutions. Statistics over repeated runs show which dopants and layers are preferred.
   - Winners are re-checked by DFT: denser k-mesh, coverage-dependent AEM/LOM, dissolution and vacancy descriptors, implicit (VASPsol) and explicit (AIMD) water.

## Notes

- Descriptor arrays are large: (768 × 969) floats per structure, about 3 GB per 1000 structures in float32. Stream to disk for domain A.
- Structures are species-sorted before featurisation, both in training and in the GA.
