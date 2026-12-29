# PyPEF hybrid

[PyPEF](https://github.com/niklases/PyPEF) (Pythonic Protein Engineering Framework) builds
hybrid models that combine unsupervised variant-effect predictors with supervised regression
on the measured variants. For the ProteinGym supervised substitution benchmark it is run as
an ensemble of

- **GREMLIN DCA** -- couplings inferred from the assay's ProteinGym MSA, used as a zero-shot
  score. Deep alignments are subsampled to the first 10,000 sequences (`max_msa_seqs`, PyPEF's
  default), which caps the inference cost on the largest MSAs,
- **ESM-2 650M** (`facebook/esm2_t33_650M_UR50D`) -- masked-marginal zero-shot score and embeddings,
- **ProSST-2048** (`AI4Protein/ProSST-2048`) -- structure-conditioned zero-shot score and embeddings,
  with structure tokens from the assay's AlphaFold2 model,
- **ProteinMPNN** (`v_48_020`, bundled with PyPEF) -- conditional amino acid probabilities from
  the same structure,
- **Gaussian processes** -- four, each with the composite kernel described below: one on the
  ESM-2 embeddings, one on the ProSST embeddings, one on their concatenation, and one on
  ProteinMPNN's per-position log-probabilities, with all zero-shot scores in the linear mean
  function.

The ensemble members are combined per training fold; their weights are fitted on internal
random splits of the training folds with a listMLE ranking loss. No model weights are
fine-tuned: scoring one assay and CV scheme takes a few minutes on a single GPU for most
assays and up to about an hour for the largest ones, dominated by the DCA inference and the
embedding passes rather than by the supervised fits.

The Gaussian process components are adapted from Kermut, the previous best supervised
baseline, whose implementation PyPEF reuses under its MIT license (SPDX headers in
`pypef/gaussian_process/kermut/`). Each PLM GP uses Kermut's composite kernel: a structure
kernel over Hellinger distances between site-wise amino acid probability distributions together
with inter-residue distances from the AlphaFold2 coordinates, plus an RBF sequence kernel on
the embeddings, with the zero-shot scores in the mean function. The hybrid model differs in
feeding that structure kernel the PLM's own amino acid probabilities rather than ProteinMPNN's
(`gp_pmpnn_probs=false`), in fitting four such GPs -- one per PLM embedding set, one on their
concatenation, and one on ProteinMPNN's log-probabilities -- and in combining those GPs with GREMLIN DCA, the PLM zero-shot scores and
ProteinMPNN as weighted ensemble members rather than relying on a single GP.

## Benchmark results

Official aggregation over all 217 substitution assays
(`proteingym/performance_DMS_supervised_benchmarks.py`, 10,000 bootstrap resamples):

| | Spearman | MSE |
|---|---|---|
| PyPEF hybrid | 0.684 | 0.558 |
| Kermut | 0.657 | 0.605 |
| ProteinNPT | 0.619 | 0.687 |

Per CV scheme (Spearman): 0.759 random, 0.661 modulo, 0.632 contiguous.

Both metrics are computed per assay and CV scheme over the pooled out-of-fold predictions and
against the benchmark's own target column, the same one `proteingym/merge_supervised.py`
compares every model against; see [Target scale and aggregation](#target-scale-and-aggregation).

The per-assay numbers are in
[results/pypef_hybrid_scores.csv](results/pypef_hybrid_scores.csv) (217 assays x 3 CV schemes).

The 651 per-mutant prediction files behind them (`fold`, `mutant`, `y`, `y_pred`), both as
produced and standardized per test fold, are archived at
[doi:10.5281/zenodo.25745322](https://doi.org/10.5281/zenodo.25745322).

## Installation

PyPEF is on PyPI; `hydra-core` is only needed for the benchmark script in this folder.

```bash
bash proteingym/baselines/pypef/example_scripts/install_pypef.sh
conda activate pypef_env
```

The install script runs in its own shell and so cannot leave the environment active in
yours; activate it before any of the commands below. Python 3.13 is not incidental:
`hydra-core` 1.3.8 is the current release and does not import on Python 3.14.

The submitted scores were produced with PyPEF 0.5.1-dev, in runs dated 2026-11-19 to
2026-12-06, on Python 3.13 with torch 2.7.1+cu128 and Triton 3.3.1. The released 0.6.1
installed above reproduces them; see [Reproducibility](#reproducibility) for how closely.
PyPEF is GPL-3.0-or-later, see [LICENSE](LICENSE).

### Model checkpoints

ESM-2 and ProSST are downloaded from the Hugging Face Hub on first use and cached under
`HF_HOME`; ProteinMPNN's weights ship with the PyPEF package. These are the checkpoints the
submitted scores were computed with:

| Model | Repository | Revision | Requested |
|---|---|---|---|
| ProSST-2048 | `AI4Protein/ProSST-2048` | `e94ffee7846d7f55c1bf5efa8ec7372a336ac4b8` | yes, `PROSST_REVISION` |
| ESM-2 650M | `facebook/esm2_t33_650M_UR50D` | `08e4846e537177426273712802403f7ba8261b6c` | no, served as `main` at run time |

`pgym_cv_benchmark.py` requests the ProSST revision explicitly, which matters because ProSST
is loaded with `trust_remote_code=True`: the revision fixes the modeling code that is
executed, not only the weights. ESM-2 is loaded without a revision, so the Hub serves whatever
`main` points at; the commit above is what it resolved to during the scoring runs. Set
`ESM_REVISION` to it if the repository has moved since and you need the identical checkpoint.

## Data

`reference_files/DMS_substitutions.csv` ships with this repository. The CV fold files, MSAs
and AlphaFold2 structures are downloaded into `$PROTEINGYM_CACHE`
(`$HOME/.cache/ProteinGym` by default, as in `scripts/zero_shot_config.sh`):

```bash
bash proteingym/baselines/pypef/example_scripts/download_data.sh
```

## Scoring

The `python` commands below are run from the ProteinGym repository root; the scripts in
`example_scripts/` change to it themselves, so they can be called from anywhere.
`DMS_idx` is the row index in the
reference file, `split_method` one of `fold_random_5`, `fold_modulo_5`, `fold_contiguous_5`:

```bash
python proteingym/baselines/pypef/benchmark_runs/pgym_cv_benchmark.py \
    DMS_idx=0 split_method=fold_random_5 llm=prosst+esm+pmpnn
```

Every setting in [configs/proteingym_data_setup.yaml](configs/proteingym_data_setup.yaml) can be
overridden on the command line. Its defaults are the ones the submitted scores were produced
with. Predictions are written to
`model_scores/supervised_substitutions/<split_method>/pypef_hybrid/<llm>/<DMS_id>.csv`
with the columns `fold,mutant,y,y_pred`, one row per variant of the assay's fold file.

All assays of one CV scheme (on the order of a day on one GPU; the three schemes are
independent and can run in parallel):

```bash
bash proteingym/baselines/pypef/example_scripts/benchmark_all_datasets.sh fold_random_5
```

## Target scale and aggregation

The published baselines store **standardized** targets and predictions: Kermut, for example,
standardizes `y_train` and `y_test` with the training folds' mean and standard deviation
before fitting (`standardize: true`) and writes the predictions on that scale, and
`proteingym/merge_supervised.py` then computes both metrics over the pooled out-of-fold rows.
PyPEF writes the assay's raw `DMS_score` instead, so the predictions have to be put on the
same scale before they are compared. That matters for both metrics: for the MSE because it
sets the unit, and for the Spearman correlation because the folds are pooled after the
per-fold transformation.

```bash
bash proteingym/baselines/pypef/example_scripts/process_results.sh
```

This writes two things: prediction files standardized per test fold, to be placed in
`<DMS_output_score_folder_subs>` for `merge_supervised.py`, and the long-format table of
pooled Spearman and MSE per assay and CV scheme that
`performance_DMS_supervised_benchmarks.py` consumes. `aggregate_scores.py` standardizes
internally, so running it on the raw predictions and on the converted ones gives the same
table.

Which targets the metrics are computed against matters as well. `merge_supervised.py` takes
them from the first model in `config.json` that has score files on disk and compares every
model against those, so `aggregate_scores.py` reads the same `normalized_targets` column from
`DMS_supervised_substitutions_scores.zip` (`--benchmark_scores`, downloaded by
`download_data.sh` and read without unzipping) and matches it to PyPEF's predictions on
`mutant`. PyPEF's own per-fold standardized targets are an almost identical column -- the two
agree to a Spearman of 0.9998 or better on every assay -- but not an interchangeable one: the
ensemble's final OLS alignment is fitted on PyPEF's targets, so scoring against them lowers
the MSE on all 651 assay/CV-scheme pairs and the aggregate from 0.558 to 0.556. The Spearman
correlation is unaffected to three decimals.

## Reproducibility

PyPEF seeds every stochastic step from `seed` (2026 for the submitted scores). Set

```bash
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_DEFAULT_FP_FUSION=1
```

before scoring. The last one matters because ProSST's structure quantizer is `torch.compile`d.
Triton still enables floating point fusion by default, but 3.9 warns that the default will
become disabled in Triton 3.10, so setting it explicitly keeps the behaviour the submitted
scores were produced with rather than relying on a default that is about to change.

Reruns on the same machine and environment are bit-identical. Across GPUs, torch or Triton
versions, per-assay Spearman values typically move by less than 0.01: rerunning 23 of the 217
assays on all three CV schemes (69 assay/scheme pairs) with PyPEF 0.6.1, torch 2.16.0+cu132 and
Triton 3.9.0 reproduced 68 of the 69 pairs to within 0.01 and left the aggregated benchmark
Spearman unchanged at 0.684.

Assays with very shallow MSAs are more sensitive, and mostly under the contiguous split, where
the DCA couplings are inferred from few sequences and fitted on few training variants. For
`SPG1_STRSG_Olson_2014` (44 MSA sequences, the shallowest in the benchmark) the
contiguous-split Spearman spans 0.701-0.744 (sd 0.018) across seeds 2026-2029, a wider spread
than any environment effect observed here. Single-assay deviations of that size are expected
on such assays; the aggregation over 217 assays is insensitive to them.

## Citation

> Siedhoff, N. E., Illig, A.-M., Schwaneberg, U., & Davari, M. D. (2021). PyPEF - An Integrated
> Framework for Data-Driven Protein Engineering. *Journal of Chemical Information and Modeling*,
> 61(7), 3463-3476. https://doi.org/10.1021/acs.jcim.1c00099

> Illig, A.-M., Siedhoff, N. E., Schwaneberg, U., & Davari, M. D. (2024). Evolutionary Probability
> and Stacked Regressions Enable Data-Driven Protein Engineering with Minimized Experimental
> Effort. *Journal of Chemical Information and Modeling*, 64(16), 6350-6360.
> https://doi.org/10.1021/acs.jcim.4c00704
