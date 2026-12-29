"""
Aggregate PyPEF's per-assay prediction files into the long-format table that
proteingym/performance_DMS_supervised_benchmarks.py consumes.

Input:  <scores_dir>/<cv_scheme>/pypef_hybrid/<llm>/<DMS_id>.csv with the columns
        fold, mutant, y, y_pred (one row per variant of the assay's CV fold file).
Output: one row per (DMS_id, model_name, fold_variable_name) with Spearman and MSE.

Both metrics are computed over the pooled out-of-fold predictions, exactly as
proteingym/merge_supervised.py does it. That script takes the targets from the first model in
config.json that has score files on disk and compares every other model against them, so the
targets of record are the `normalized_targets` column of the benchmark's own supervised score
files (DMS_supervised_substitutions_scores.zip), not a model's own. Pass that archive, or the
folder it unzips to, as --benchmark_scores and the targets are read from there; the targets are
matched to PyPEF's predictions on `mutant`.

Without --benchmark_scores the targets are PyPEF's own `y`, standardized per test fold with the
mean and standard deviation of that fold's training folds. That is the same scale -- the two
target columns agree to a Spearman of 0.9998 or better on every assay -- but not the same
numbers, and the difference is not symmetric: the hybrid ensemble's final OLS alignment is
fitted on PyPEF's own targets, so the MSE against them is slightly optimistic (0.556 instead of
0.558 after the official aggregation, lower on all 651 assay/scheme pairs). The Spearman
correlation is unaffected to three decimals. Report the --benchmark_scores numbers.

`--input_scale raw` (the default) expects PyPEF's own output, where `y` is the assay's raw
DMS_score, and standardizes it here. `--input_scale standardized` expects files that
standardize_predictions.py has already converted, and leaves them as they are. Both give the
same table. Predictions are standardized either way; only the target column differs.
"""

import argparse
import io
import os
import zipfile

import pandas as pd

CV_SCHEMES = ["fold_random_5", "fold_modulo_5", "fold_contiguous_5"]
BENCHMARK_SCORES_ROOT = "DMS_supervised_substitutions_scores"


def standardize_per_fold(df):
    """Standardize y and y_pred of every test fold with its training folds' mean and std."""
    out = df.copy()
    for fold in df["fold"].unique():
        test = df["fold"] == fold
        train_y = df.loc[~test, "y"]
        mean, std = train_y.mean(), train_y.std()
        out.loc[test, "y"] = (df.loc[test, "y"] - mean) / std
        out.loc[test, "y_pred"] = (df.loc[test, "y_pred"] - mean) / std
    return out


class BenchmarkTargets:
    """The `normalized_targets` column of the benchmark's supervised score files.

    Accepts either DMS_supervised_substitutions_scores.zip or the folder it unzips to, so the
    3.3 GB of CSVs do not have to be extracted.
    """

    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None
        if self.zip is not None:
            self._members = set(self.zip.namelist())

    def get(self, cv_scheme, dms_id):
        """Targets for one assay and CV scheme, or None if the file is not there."""
        if self.zip is not None:
            name = f"{BENCHMARK_SCORES_ROOT}/{cv_scheme}/{dms_id}.csv"
            if name not in self._members:
                return None
            df = pd.read_csv(io.BytesIO(self.zip.read(name)))
        else:
            name = os.path.join(self.path, cv_scheme, f"{dms_id}.csv")
            if not os.path.isfile(name):
                name = os.path.join(self.path, BENCHMARK_SCORES_ROOT, cv_scheme, f"{dms_id}.csv")
                if not os.path.isfile(name):
                    return None
            df = pd.read_csv(name)
        return df[["mutant", "normalized_targets"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", default="model_scores/supervised_substitutions",
                        help="Folder with <cv_scheme>/pypef_hybrid/<llm>/<DMS_id>.csv")
    parser.add_argument("--llm", default="prosst+esm+pmpnn")
    parser.add_argument("--model_name", default="PyPEF hybrid",
                        help="Model name in the output table and in config.json")
    parser.add_argument("--input_scale", choices=["raw", "standardized"], default="raw",
                        help="Scale of y/y_pred in the input files (default: raw DMS_score)")
    parser.add_argument("--benchmark_scores", default=None,
                        help="DMS_supervised_substitutions_scores.zip, or the folder it unzips "
                             "to, to take the targets from (recommended; see the module docstring)")
    parser.add_argument("--output_file", default="pypef_hybrid_scores.csv")
    args = parser.parse_args()

    targets = None
    if args.benchmark_scores:
        if not os.path.exists(args.benchmark_scores):
            parser.error(f"--benchmark_scores: {args.benchmark_scores} does not exist")
        targets = BenchmarkTargets(args.benchmark_scores)
        print(f"Taking targets from {args.benchmark_scores}")
    else:
        print("WARNING: no --benchmark_scores given, scoring against PyPEF's own standardized "
              "targets. The MSE is then slightly lower than the benchmark's own pipeline "
              "reports; see the module docstring.")

    rows, unmatched = [], []
    for cv_scheme in CV_SCHEMES:
        folder = os.path.join(args.scores_dir, cv_scheme, "pypef_hybrid", args.llm)
        if not os.path.isdir(folder):
            print(f"WARNING: no predictions for {cv_scheme} ({folder} is missing)")
            continue
        for file_name in sorted(f for f in os.listdir(folder) if f.endswith(".csv")):
            dms_id = file_name[: -len(".csv")]
            df = pd.read_csv(os.path.join(folder, file_name))
            if args.input_scale == "raw":
                df = standardize_per_fold(df)
            if targets is not None:
                ref = targets.get(cv_scheme, dms_id)
                if ref is None:
                    unmatched.append(f"{cv_scheme}/{dms_id}: no benchmark score file")
                    continue
                merged = ref.merge(df[["mutant", "y_pred"]], on="mutant", how="inner")
                if len(merged) != len(df):
                    unmatched.append(
                        f"{cv_scheme}/{dms_id}: {len(merged)} of {len(df)} mutants matched")
                df = merged.rename(columns={"normalized_targets": "y"})
            rows.append({
                "DMS_id": dms_id,
                "model_name": args.model_name,
                "fold_variable_name": cv_scheme,
                "Spearman": df["y"].corr(df["y_pred"], method="spearman"),
                "MSE": ((df["y"] - df["y_pred"]) ** 2).mean(),
            })

    scores = pd.DataFrame(rows)
    scores.to_csv(args.output_file, index=False)
    print(f"{len(scores)} rows for {scores['DMS_id'].nunique()} assays -> {args.output_file}")
    print(scores.groupby("fold_variable_name")[["Spearman", "MSE"]].mean().round(3).to_string())
    if unmatched:
        print(f"\n{len(unmatched)} assay/scheme pairs did not match the benchmark score files:")
        for line in unmatched:
            print(f"  {line}")


if __name__ == "__main__":
    main()
