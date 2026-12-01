#!/usr/bin/env python3
"""
Unit, Numerical-Equivalence, Zero-Leakage, and CLI Integration Tests for ThermoIDP.
Runs with Python's built-in unittest or pytest (CPU-only, < 3 seconds).
"""

import csv
import math
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
MOD_DIR = os.path.dirname(THIS_DIR)
if MOD_DIR not in sys.path:
    sys.path.insert(0, MOD_DIR)

import compute_fitness as cf  # noqa: E402
import model as mod  # noqa: E402


def _brute_force_eval_sequence(seq: str, pred: mod.ThermoIDPPredictor) -> np.ndarray:
    """Independent unoptimized reference implementation of ThermoIDP for equivalence testing."""
    idx = mod.seq_to_idx(seq)
    L = len(idx)
    k_b, k_a = min(pred.k_b, L), min(pred.k_a, L)
    lo_b = np.maximum(0, np.arange(L) - k_b + 1)
    hi_b = np.minimum(L - k_b, np.arange(L))
    cnt_b = (hi_b - lo_b + 1).astype(np.float64)

    lo_a = np.maximum(0, np.arange(L) - k_a + 1)
    hi_a = np.minimum(L - k_a, np.arange(L))
    cnt_a = (hi_a - lo_a + 1).astype(np.float64)

    b_b = math.sqrt(k_b) / mod.RT_KCAL
    b_a = math.sqrt(k_a) / mod.RT_KCAL
    q = mod.ARR_Q[idx]
    aq = mod.ARR_ABS_Q[idx]

    # Exact O(L^2) direct Debye-Huckel sum
    dist = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    Q_scr = np.einsum("ij,j->i", np.exp(-dist / pred.l_s), q)

    cs_q = np.concatenate(([0.0], np.cumsum(q)))
    cs_aq = np.concatenate(([0.0], np.cumsum(aq)))
    wqb = cs_q[k_b:] - cs_q[:-k_b]
    waqb = cs_aq[k_b:] - cs_aq[:-k_b]
    q_pen = 0.5 * mod.U_STACK_KCAL * (wqb ** 2) + 0.5 * mod.U_STACK_KCAL * waqb

    def _phi(g_arr):
        cs = np.concatenate(([0.0], np.cumsum(g_arr[idx])))
        w = (cs[k_b:] - cs[:-k_b]) + q_pen
        csw = np.concatenate(([0.0], np.cumsum(w)))
        g_res = (csw[hi_b + 1] - csw[lo_b]) / (cnt_b * k_b)
        return float(np.sum(mod.softplus(-b_b * g_res)) / b_b), g_res

    phi_dry, gd = _phi(pred.g_dry_b)
    phi_int, gi = _phi(pred.g_int_b)
    phi_mix, _ = _phi(pred.g_mix_b)

    angles = np.arange(L, dtype=np.float64) * (100.0 * math.pi / 180.0)
    hv = -mod.ARR_WW_SC[idx]
    cs_h = np.concatenate(([0.0], np.cumsum(pred.g_hel_a[idx])))
    cs_hx = np.concatenate(([0.0], np.cumsum(hv * np.cos(angles))))
    cs_hy = np.concatenate(([0.0], np.cumsum(hv * np.sin(angles))))
    mu_H = np.sqrt((cs_hx[k_a:] - cs_hx[:-k_a]) ** 2 + (cs_hy[k_a:] - cs_hy[:-k_a]) ** 2)
    w_a = (cs_h[k_a:] - cs_h[:-k_a]) - 0.5 * mu_H + mod.G_MEM_ANIONIC_KCAL * (cs_q[k_a:] - cs_q[:-k_a])
    cswa = np.concatenate(([0.0], np.cumsum(w_a)))
    ga = (cswa[hi_a + 1] - cswa[lo_a]) / (cnt_a * k_a)
    phi_amph = float(np.sum(mod.softplus(-b_a * ga)) / b_a)

    p_core = 1.0 / (1.0 + np.exp(np.clip(b_b * np.minimum(gd, gi), -40.0, 40.0)))
    g_celec = float(np.sum(p_core * (Q_scr ** 2)) / (np.sum(p_core) + 1.0)) * mod.RT_KCAL
    return np.array([phi_dry, phi_int, phi_mix, phi_amph, -g_celec], dtype=np.float64)


class TestThermoIDP(unittest.TestCase):
    def test_published_scale_integrity(self):
        """Verify exact primary-source published Wimley-White (1996) & biophysical table entries."""
        self.assertEqual(len(mod.WW_OCT), 20)
        self.assertEqual(len(mod.WW_IF), 20)
        # White Lab UC Irvine primary tables (Wimley & White 1996)
        self.assertAlmostEqual(mod.WW_OCT["F"], -1.71, places=6)
        self.assertAlmostEqual(mod.WW_OCT["W"], -2.09, places=6)
        self.assertAlmostEqual(mod.WW_OCT["Y"], -0.71, places=6)
        self.assertAlmostEqual(mod.WW_OCT["V"], -0.46, places=6)
        self.assertAlmostEqual(mod.WW_OCT["D"], 3.64, places=6)
        self.assertAlmostEqual(mod.WW_IF["Y"], -0.94, places=6)
        self.assertAlmostEqual(mod.WW_IF["V"], 0.07, places=6)
        self.assertAlmostEqual(mod.WW_IF["W"], -1.85, places=6)
        self.assertAlmostEqual(mod.PACE_HELIX["A"], 0.00, places=6)
        self.assertAlmostEqual(mod.PACE_HELIX["P"], 3.16, places=6)
        self.assertAlmostEqual(mod.KD_HYDRO["I"], 4.5, places=6)
        self.assertAlmostEqual(mod.KD_HYDRO["R"], -4.5, places=6)

    def test_fast_exact_equivalence(self):
        """Fast O(L)+O(m*k+m^2) engine matches brute-force O(L^2) reference to < 1e-11."""
        pred = mod.ThermoIDPPredictor()
        rng = np.random.default_rng(7)
        for L in (37, 140, 260):
            wt = "".join(rng.choice(list(mod.AA20), size=L))
            wt_ref = _brute_force_eval_sequence(wt, pred)
            specs = [
                [(0, "P")],
                [(L - 1, "W")],
                [(0, "D"), (L - 1, "K")],
            ]
            for _ in range(30):
                d = int(rng.choice([1, 2, 3, 5, 8]))
                ps = rng.choice(L, size=d, replace=False)
                specs.append([(int(p), str(rng.choice(list(mod.AA20)))) for p in ps])

            res = pred.score_variants(wt, specs)
            for i, sp in enumerate(specs):
                seq_l = list(wt)
                for p, aa in sp:
                    seq_l[p] = aa
                m_ref = _brute_force_eval_sequence("".join(seq_l), pred)
                dm_ref = m_ref - wt_ref
                add_ref = dm_ref[2] + dm_ref[3] + dm_ref[4]
                self.assertLess(abs(res["pred_additive"][i] - add_ref), 1e-11)
                self.assertLess(abs(res["dNeg_core_elec"][i] - dm_ref[4]), 1e-11)
                self.assertLess(abs(res["dPhi_dry_beta"][i] - dm_ref[0]), 1e-11)
                self.assertLess(abs(res["dPhi_int_beta"][i] - dm_ref[1]), 1e-11)
                self.assertLess(abs(res["dPhi_amph_alpha"][i] - dm_ref[3]), 1e-11)

    def test_biophysical_amyloid_ordering(self):
        """Canonical Abeta42 fAD nucleator E693G (E22G) > WT > charged core breaker I702D (I31D)."""
        abeta42 = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
        pred = mod.ThermoIDPPredictor()
        specs = [
            [(21, "G")],  # E22G Arctic fAD (increases nucleation)
            [(21, "E")],  # WT (delta = 0)
            [(30, "D")],  # I31D core charge introduction (abolishes nucleation)
        ]
        res = pred.score_variants(abeta42, specs)
        self.assertGreater(res["pred_additive"][0], 0.0)
        self.assertAlmostEqual(res["pred_additive"][1], 0.0, places=12)
        self.assertLess(res["pred_additive"][2], -0.5)
        self.assertGreater(res["pred_3macro_seq"][0], 0.5)
        self.assertLess(res["pred_3macro_seq"][2], -0.5)

    def test_zero_label_leakage(self):
        """Predictions are bitwise identical regardless of DMS_score presence or noise."""
        abeta42 = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
        ref_row = {"DMS_id": "TEST_ABETA", "target_seq": abeta42, "region_mutated": "1-42", "seq_len": "42"}
        rows_clean = [
            {"mutant": "E22G", "mutated_sequence": cf.get_mutated_sequence(abeta42, "E22G")},
            {"mutant": "I31D", "mutated_sequence": cf.get_mutated_sequence(abeta42, "I31D")},
            {"mutant": "E22G:I31D", "mutated_sequence": cf.get_mutated_sequence(abeta42, "E22G:I31D")},
        ]
        rows_noisy = [
            dict(r, DMS_score=str(v), DMS_score_bin=str(b))
            for r, v, b in zip(rows_clean, [1e7, -9e6, 42.1], [1, 0, 1])
        ]
        pred = mod.ThermoIDPPredictor()
        s1, _ = cf.score_single_assay(ref_row, rows_clean, pred, mode="additive")
        s2, _ = cf.score_single_assay(ref_row, rows_noisy, pred, mode="additive")
        self.assertTrue(np.array_equal(s1, s2))

    def test_cli_end_to_end_folder_and_zip(self):
        """End-to-end ProteinGym CLI test for both directory and ZIP inputs/outputs."""
        abeta42 = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
        with tempfile.TemporaryDirectory() as tmp:
            ref_csv = os.path.join(tmp, "DMS_substitutions.csv")
            dms_dir = os.path.join(tmp, "dms")
            out_dir = os.path.join(tmp, "scores")
            os.makedirs(dms_dir)

            with open(ref_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["DMS_id", "DMS_filename", "target_seq", "seq_len", "region_mutated"])
                w.writerow(["TEST_A4", "TEST_A4.csv", abeta42, "42", "1-42"])

            dms_csv = os.path.join(dms_dir, "TEST_A4.csv")
            with open(dms_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["mutant", "mutated_sequence", "DMS_score", "DMS_score_bin"])
                for m, sc, bn in [("E22G", 2.5, 1), ("D23N", 1.7, 1), ("I31D", -3.5, 0), ("E22G:D23N", 2.8, 1)]:
                    w.writerow([m, cf.get_mutated_sequence(abeta42, m), sc, bn])

            cmd = [
                sys.executable,
                os.path.join(MOD_DIR, "compute_fitness.py"),
                "--DMS_reference_file_path", ref_csv,
                "--DMS_data_folder", dms_dir,
                "--DMS_index", "0",
                "--output_scores_folder", out_dir,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("Scored TEST_A4: 4 variants", proc.stdout)

            out_csv = os.path.join(out_dir, "TEST_A4.csv")
            self.assertTrue(os.path.isfile(out_csv))
            with open(out_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows[0].keys()), ["mutant", "mutated_sequence", "ThermoIDP_score", "DMS_score"])
            vals = [float(r["ThermoIDP_score"]) for r in rows]
            self.assertTrue(all(math.isfinite(v) for v in vals))
            self.assertGreater(vals[0], vals[2])

            # Test ZIP-to-ZIP mode as well
            in_zip = os.path.join(tmp, "in.zip")
            out_zip = os.path.join(tmp, "out.zip")
            with zipfile.ZipFile(in_zip, "w") as z:
                z.write(dms_csv, arcname="DMS_ProteinGym_substitutions/TEST_A4.csv")
            cmd_z = [
                sys.executable,
                os.path.join(MOD_DIR, "compute_fitness.py"),
                "--DMS_reference_file_path", ref_csv,
                "--DMS_data_folder", in_zip,
                "--output_scores_folder", out_zip,
            ]
            subprocess.run(cmd_z, capture_output=True, text=True, check=True)
            with zipfile.ZipFile(out_zip, "r") as z:
                self.assertEqual(z.namelist(), ["TEST_A4.csv"])

    def test_disorder_descriptors(self):
        """Uversky CH & TOP-IDP cleanly separate charged IDP from hydrophobic core sequence."""
        idp_seq = "EKEKEKSPSQSGEKEKEKSPSQSGEKEKEKSPSQSG"
        hyd_seq = "IVLFWVAIVLFWVAIVLFWVAIVLFWVAIVLFWVAI"
        d_idp = mod.compute_disorder_descriptors(idp_seq)
        d_hyd = mod.compute_disorder_descriptors(hyd_seq)
        self.assertGreater(d_idp["uversky_ch_dist"], 0.0)
        self.assertLess(d_hyd["uversky_ch_dist"], 0.0)
        self.assertGreater(d_idp["mean_top_idp"], d_hyd["mean_top_idp"])


if __name__ == "__main__":
    unittest.main()
