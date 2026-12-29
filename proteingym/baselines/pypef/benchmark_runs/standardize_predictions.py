"""
Convert PyPEF's prediction files to the standardized target scale of the published baselines.

pgym_cv_benchmark.py writes `y` as the assay's raw DMS_score and `y_pred` on that same scale.
The published supervised baselines instead store standardized targets and predictions (e.g.
Kermut's `standardize: true`), and proteingym/merge_supervised.py takes `normalized_targets`
from the first model it finds and computes the MSE of every other model against them. Mixing
scales therefore gives a meaningless MSE (the Spearman correlation is unaffected).

This script rewrites every prediction file with `y` and `y_pred` standardized per test fold,
using the mean and standard deviation of that fold's training folds, so the files can be
dropped into <DMS_output_score_folder_subs> next to the baselines.

    python standardize_predictions.py --scores_dir model_scores/supervised_substitutions \
        --output_dir model_scores_standardized/supervised_substitutions
"""

import argparse
import os

import pandas as pd

CV_SCHEMES = ["fold_random_5", "fold_modulo_5", "fold_contiguous_5"]


def standardize(df):
    out = df.copy()
    for fold in df["fold"].unique():
        test = df["fold"] == fold
        train_y = df.loc[~test, "y"]
        mean, std = train_y.mean(), train_y.std()
        out.loc[test, "y"] = (df.loc[test, "y"] - mean) / std
        out.loc[test, "y_pred"] = (df.loc[test, "y_pred"] - mean) / std
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", default="model_scores/supervised_substitutions")
    parser.add_argument("--output_dir", default="model_scores_standardized/supervised_substitutions")
    parser.add_argument("--llm", default="prosst+esm+pmpnn")
    args = parser.parse_args()

    written = 0
    for cv_scheme in CV_SCHEMES:
        source = os.path.join(args.scores_dir, cv_scheme, "pypef_hybrid", args.llm)
        target = os.path.join(args.output_dir, cv_scheme, "pypef_hybrid", args.llm)
        if not os.path.isdir(source):
            print(f"WARNING: {source} is missing, skipped")
            continue
        os.makedirs(target, exist_ok=True)
        for file_name in sorted(f for f in os.listdir(source) if f.endswith(".csv")):
            df = pd.read_csv(os.path.join(source, file_name))
            standardize(df).to_csv(os.path.join(target, file_name), index=False)
            written += 1
    print(f"{written} files written to {args.output_dir}")


if __name__ == "__main__":
    main()
