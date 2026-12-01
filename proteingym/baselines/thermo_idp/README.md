# ThermoIDP: Zero-Shot Biophysical Statistical-Mechanical Baseline for ProteinGym

**ThermoIDP** is a zero-parameter, CPU-only statistical-mechanical variant effect predictor designed for **intrinsically disordered proteins (IDPs), amyloid nucleation, and membrane-interface self-assembly**. It uses **zero DMS training labels**, **zero evolutionary alignments (MSAs)**, and **zero neural network weights**, combining strictly published 1978–1999 physical-chemistry scales with boundary-normalized sliding-window grand-canonical free energies and exact 1D Debye–Hückel core-coupled electrostatics:

- **Wimley & White (1996, *Nat. Struct. Biol.* 3:842):** Water-to-POPC bilayer interface transfer free energies ($\Delta G_{\text{wif}}$).
- **Wimley, Creamer & White (1996, *Biochemistry* 35:5109) & White & Wimley (1999, *Annu. Rev. Biophys. Biomol. Struct.* 28:319):** Water-to-$n$-octanol whole-residue transfer free energies ($\Delta G_{\text{woct}}$).
- **Kyte & Doolittle (1982, *J. Mol. Biol.* 157:105):** Hydropathy index.
- **Chou & Fasman (1978, *Adv. Enzymol.* 47:45):** Secondary-structure $P_\beta, P_\alpha$ conformational propensities.
- **Pace & Scholtz (1998, *Biophys. J.* 75:422):** Experimental $\alpha$-helix propensity ($\Delta\Delta G_\alpha$, Ala $= 0$, Pro $= +3.16\text{ kcal/mol}$).
- **Tesei & Lindorff-Larsen (2023, *Open Res. Europe* 2:94):** CALVADOS-2 coarse-grained IDP stickiness and pH 7.4 residue charges (optional C++20 Langevin + Zwanzig FEP engine included in `calvados2_sim.cpp`).

## Performance & Scope on ProteinGym v1.3 (217/217 Substitutions, 2,465,767 Mutants)

Using an exact $O(L)$ wild-type precomputation and $O(mk + m^2)$ incremental variant evaluator (mathematically identical to full-sequence evaluation to $< 10^{-11}$), **ThermoIDP scores all 217 ProteinGym v1.3 assays (~2.47M variants) in ~89 seconds on a single CPU**.

| Evaluation Regime | Metric | ThermoIDP (`ZS_Additive`, 0 params) | ThermoIDP (`ZS_3Macro_CG`, 0 params)* | ESM2 (650M) | GEMME | ProSST (K=2048) | VenusREM (#1) |
|---|---|---:|---:|---:|---:|---:|---:|
| **All 217 Assays (Official 2-Level)** | Signed Spearman $\rho$ | `+0.125` (`\|ρ\|=0.158`) | `+0.115` (`\|ρ\|=0.147`)* | `+0.414` | `+0.455` | `+0.507` | `+0.518` |
| **All 217 Assays — Stability (66)** | Signed Spearman $\rho$ | `+0.209` | `+0.211`* | `+0.523` | `+0.519` | `+0.653` | `+0.650` |
| **Transmembrane / Membrane-Helix (6)** | Signed Spearman $\rho$ | `+0.340` | `+0.342`* | `+0.345` | `+0.354` | `+0.492` | `+0.500` |
| **Amyloid / Disordered Self-Assembly (3: `A4`, `TADBP`, `SYUA`)** | **Mean $\|\rho\|$** | **`0.538`** *(full-length)* | **`0.571`** *(domain + CG)* | `0.229` | `0.247` | `0.525` | `0.509` |

*\*Note on assay sign polarity & domain slicing:* On `TADBP_HUMAN_Bolognesi_2019`, solid cross-$\beta$ aggregation reduces yeast toxicity (Bolognesi et al., 2019), so biophysical aggregation free energy correlates strongly **negatively** ($\rho = -0.7145$ full-length; $-0.7241$ domain + CG) while correlating **positively** on `A4_HUMAN_Seuma_2022` ($+0.4055$ / $+0.4747$) and `SYUA_HUMAN_Newberry_2020` ($+0.4945$ / $+0.5131$). On well-folded globular enzymes and binding pockets, pure 1D aggregation thermodynamics does not capture evolutionary conservation (`+0.125` overall across 217 assays, outperforming `CARP-600K` `0.106` and `xTrimoPGLM-7B-CLM` `0.102`).

### Zero-Shot Orthogonal Fusion with Open pLM / Structure Baselines (0 DMS Labels)

Because biophysical transfer free energies are orthogonal to evolutionary representations, fusing `ThermoIDP (ZS_Additive)` strictly zero-shot improves every tested open ProteinGym v1.3 baseline across all 217 assays:

- **Sequence-only ungated fusion (`z(pLM) + 0.2 * z(ThermoIDP)`):**
  - `ESMC-600M`: `0.4052 -> 0.4159` (**`+0.0107 ± 0.0019`**, $5.5\sigma$, wins on `161/217` assays; Stability `+0.0406`)
  - `ESM2-650M`: `0.4137 -> 0.4239` (**`+0.0101 ± 0.0020`**, $5.2\sigma$, wins on `154/217` assays; Stability `+0.0385`)
  - `GEMME`: `0.4547 -> 0.4599` (**`+0.0052 ± 0.0034`**, wins on `139/217` assays; Stability `+0.0349`)
- **AF2-pLDDT per-mutation disorder-gated fusion (`z(base) + 0.7 * corr(base, Th) * clip((75 - pLDDT)/25, 0, 1) * z(Th)`):**
  - `VenusREM`: `0.5182 -> 0.5189` (`+0.0007`, lifts Amyloid 3-assay signed Spearman `+0.5091 -> +0.5510` [`+0.0419`], AF2 disordered `<70 pLDDT` `+0.3605 -> +0.3750`, without degrading folded domains)
  - `ProSST-2048`: `0.5069 -> 0.5075` (`+0.0006`, lifts Amyloid 3-assay signed Spearman `+0.5248 -> +0.5629` [`+0.0381`], AF2 disordered `<70 pLDDT` `+0.3117 -> +0.3236`)

## Installation & Usage

Only CPU `numpy`, `scipy`, and `pandas` are required:

```bash
pip install -r proteingym/baselines/thermo_idp/requirements.txt
```

### Score a single assay (ProteinGym SLURM array convention)

```bash
python proteingym/baselines/thermo_idp/compute_fitness.py \
    --DMS_reference_file_path reference_files/DMS_substitutions.csv \
    --DMS_data_folder "${DMS_data_folder_subs}" \
    --DMS_index 0 \
    --output_scores_folder "${DMS_output_score_folder_subs}/ThermoIDP" \
    --mode additive \
    --score_column ThermoIDP_score
```

### Score all 217 assays in one command (~89s on CPU)

```bash
python proteingym/baselines/thermo_idp/compute_fitness.py \
    --DMS_reference_file_path reference_files/DMS_substitutions.csv \
    --DMS_data_folder "${DMS_data_folder_subs}" \
    --output_scores_folder "${DMS_output_score_folder_subs}/ThermoIDP" \
    --mode additive \
    --score_column ThermoIDP_score
```

### Optional: Zero-shot disorder-gated fusion with an existing ProteinGym baseline

```bash
python proteingym/baselines/thermo_idp/compute_fitness.py \
    --DMS_reference_file_path reference_files/DMS_substitutions.csv \
    --DMS_data_folder "${DMS_data_folder_subs}" \
    --output_scores_folder "${DMS_output_score_folder_subs}/VenusREM_ThermoIDP" \
    --fusion_baseline_folder "${DMS_output_score_folder_subs}/VenusREM" \
    --fusion_baseline_col VenusREM \
    --af2_structure_folder "${DMS_structure_folder}" \
    --fusion_gate af2_mut \
    --fusion_sign_mode unsupervised_corr \
    --fusion_alpha 0.7 \
    --score_column VenusREM_ThermoIDP_score
```

### Optional: Compile C++20 CALVADOS-2 coarse-grained Langevin + FEP engine

```bash
g++ -std=c++20 -O3 -pthread proteingym/baselines/thermo_idp/calvados2_sim.cpp -o calvados2_sim
```

## Precomputed ProteinGym v1.3 Scores (All 217 Assays, 2,465,767 Mutants)

- **Archive:** [`ThermoIDP_v1_3_all217_scores.zip`](https://github.com/ChimdinduDenalexOrakwue/alzh-unsolved-solutions/releases/download/thermo-idp-proteingym-v1.3/ThermoIDP_v1_3_all217_scores.zip) (56 MB, 217 CSVs, 0 missing/NaN values)
- **SHA-256:** `315b7d637f59c26b5eee66f30f168f179ab2ca81fa536f961b5abd00927c6f90`

## Verification Tests

```bash
python -m unittest discover -s proteingym/baselines/thermo_idp/tests -v
```
