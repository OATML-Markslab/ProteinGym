"""Run the score-merging CLI on tiny assay and model CSVs.

Run with: python -m unittest discover -s tests -v
Requires the merge script's dependencies: numpy, pandas and tqdm.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


MERGE_SCRIPT = Path(__file__).resolve().parents[1] / "proteingym" / "merge.py"
REGIMES = [(dataset, mutation_type) for dataset in ("DMS", "clinical")
           for mutation_type in ("substitutions", "indels")]


class MergeCoverageTests(unittest.TestCase):
    def run_merge(self, dataset, mutation_type, score_keys, scores=None,
                  sequence_alias=False, include_valid_model=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assays = root / "assays"
            models = root / "models"
            assays.mkdir()
            models.mkdir()
            assay = pd.DataFrame({
                "mutant": ["A1V", "C2D", "D3E"],
                "mutated_sequence": ["VCDE", "ADDE", "ACEE"],
                "DMS_score": [0.1, 0.5, 0.9],
                "DMS_score_bin": [0, 1, 1],
            })
            if dataset == "clinical":
                assay = assay.drop(columns="DMS_score")
            if mutation_type == "indels":
                assay = assay.drop(columns="mutant")
            assay.to_csv(assays / "tiny.csv", index=False)
            pd.DataFrame({"DMS_id": ["tiny"], "DMS_filename": ["tiny.csv"],
                          "target_seq": ["ACDE"], "DMS_total_number_mutants": [3]}
                         ).to_csv(root / "reference.csv", index=False)
            key = "mutant" if mutation_type == "substitutions" else "mutated_sequence"
            if sequence_alias:
                key = "mutated_sequence"
            assay_keys = assay[key].tolist()
            # Indels merge by sequence, even if the model's configured key is named mutant.
            model_key = "mutant" if mutation_type == "indels" and not sequence_alias else key
            keys = [assay_keys[index] if isinstance(index, int) else index
                    for index in score_keys]
            model_dir = models / "test_model"
            model_dir.mkdir()
            pd.DataFrame({"sequence" if sequence_alias else model_key: keys,
                          "raw_score": scores if scores is not None else list(range(1, len(keys) + 1))}
                         ).to_csv(model_dir / "tiny.csv", index=False)
            model_config = {"test_model": {"key": model_key, "input_score_name": "raw_score",
                                            "directionality": -1, "location": "test_model"}}
            if include_valid_model:
                valid_dir = models / "valid_model"
                valid_dir.mkdir()
                pd.DataFrame({model_key: assay_keys, "raw_score": [10, 20, 30]}
                             ).to_csv(valid_dir / "tiny.csv", index=False)
                model_config["valid_model"] = {"key": model_key, "input_score_name": "raw_score",
                                                "directionality": 1, "location": "valid_model"}
            config = {f"model_list_zero_shot_{mutation_type}_{dataset}": model_config}
            (root / "config.json").write_text(json.dumps(config))
            command = [sys.executable, str(MERGE_SCRIPT), "--DMS_assays_location", str(assays),
                       "--model_scores_location", str(models), "--DMS_reference_file",
                       str(root / "reference.csv"), "--config_file", str(root / "config.json"),
                       "--dataset", dataset, "--mutation_type", mutation_type]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            merged = pd.read_csv(models / "merged_scores" / "tiny.csv")
            pd.testing.assert_frame_equal(merged[assay.columns], assay)
            return merged, result.stdout

    def test_incomplete_models_are_skipped(self):
        cases = [("missing only", [0, 1], "same mutants"),
                 ("missing plus extra", [0, 1, "extra"], "same mutants"),
                 ("disjoint", ["extra", "other"], "No overlap")]
        for dataset, mutation_type in REGIMES:
            for name, keys, warning in cases:
                with self.subTest(dataset=dataset, mutation_type=mutation_type, case=name):
                    merged, output = self.run_merge(dataset, mutation_type, keys)
                    self.assertNotIn("test_model", merged)
                    self.assertIn(warning, output)
                    self.assertIn("Skipping", output)

    def test_complete_models_preserve_mapping_and_directionality(self):
        cases = [("exact", [0, 1, 2], [-1, -2, -3]),
                 ("shuffled", [2, 0, 1], [-2, -3, -1]),
                 ("complete plus extra", [0, 1, 2, "extra"], [-1, -2, -3])]
        for dataset, mutation_type in REGIMES:
            for name, keys, expected in cases:
                with self.subTest(dataset=dataset, mutation_type=mutation_type, case=name):
                    merged, output = self.run_merge(dataset, mutation_type, keys)
                    self.assertEqual(merged["test_model"].tolist(), expected)
                    self.assertNotIn("Skipping", output)

    def test_duplicate_score_averaging_is_preserved(self):
        for dataset, mutation_type in REGIMES:
            with self.subTest(dataset=dataset, mutation_type=mutation_type):
                merged, _ = self.run_merge(dataset, mutation_type, [0, 0, 0, 1, 2],
                                           scores=[1, 1, 3, 2, 4])
                self.assertEqual(merged["test_model"].tolist(), [-2, -2, -4])

    def test_sequence_alias_is_supported(self):
        for dataset, mutation_type in REGIMES:
            with self.subTest(dataset=dataset, mutation_type=mutation_type):
                merged, _ = self.run_merge(dataset, mutation_type, [2, 0, 1], sequence_alias=True)
                self.assertEqual(merged["test_model"].tolist(), [-2, -3, -1])

    def test_skipped_model_does_not_suppress_complete_model(self):
        for dataset, mutation_type in REGIMES:
            with self.subTest(dataset=dataset, mutation_type=mutation_type):
                merged, _ = self.run_merge(dataset, mutation_type, [0, 1, "extra"],
                                           include_valid_model=True)
                self.assertNotIn("test_model", merged)
                self.assertEqual(merged["valid_model"].tolist(), [10, 20, 30])


if __name__ == "__main__":
    unittest.main()
