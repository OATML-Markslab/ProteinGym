#!/usr/bin/env python3
"""
ProteinGym zero-shot fitness scoring script for ThermoIDP.

Conforms to OATML-Markslab/ProteinGym conventions (`proteingym/baselines/<model>/compute_fitness.py`).
Runs on CPU in ~90 seconds across all 217 ProteinGym v1.3 DMS substitution assays (~2.47M variants)
using only NumPy and SciPy (zero GPU, zero learned parameters, zero DMS label access).

Example (single assay via SLURM array index):
    python proteingym/baselines/thermo_idp/compute_fitness.py \
        --DMS_reference_file_path reference_files/DMS_substitutions.csv \
        --DMS_data_folder /path/to/DMS_ProteinGym_substitutions \
        --DMS_index 0 \
        --output_scores_folder /path/to/scores/ThermoIDP

Example (all 217 assays in one command):
    python proteingym/baselines/thermo_idp/compute_fitness.py \
        --DMS_reference_file_path reference_files/DMS_substitutions.csv \
        --DMS_data_folder /path/to/DMS_ProteinGym_substitutions \
        --output_scores_folder /path/to/scores/ThermoIDP
"""

import argparse
import csv
import io
import os
import sys
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

try:
    from proteingym.baselines.thermo_idp.model import (
        AA20,
        ThermoIDPPredictor,
        compute_disorder_descriptors,
        parse_mutant_string,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    from model import (  # type: ignore
        AA20,
        ThermoIDPPredictor,
        compute_disorder_descriptors,
        parse_mutant_string,
    )


def get_mutated_sequence(focus_seq: str, mutant: str, start_idx: int = 1) -> str:
    """Apply colon-delimited substitutions (e.g. 'A1P:D2N') to a wild-type sequence."""
    mutated = list(focus_seq)
    for tok in mutant.split(":"):
        tok = tok.strip()
        if not tok:
            continue
        from_aa, pos, to_aa = tok[0], int(tok[1:-1]), tok[-1]
        rel = pos - start_idx
        if mutated[rel] != from_aa:
            raise ValueError(f"WT mismatch for {tok}: expected {mutated[rel]} at 0-idx {rel}")
        if to_aa not in AA20:
            raise ValueError(f"Invalid mutant amino acid in {tok}")
        mutated[rel] = to_aa
    return "".join(mutated)


def parse_region_mutated(region_str: str, seq_len: int) -> Tuple[int, int]:
    """Parse ProteinGym `region_mutated` string into 1-based inclusive [start, end]."""
    starts, ends = [], []
    for part in str(region_str).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            starts.append(int(a.strip()))
            ends.append(int(b.strip()))
        else:
            v = int(part)
            starts.append(v)
            ends.append(v)
    if not starts:
        return 1, seq_len
    return max(1, min(starts)), min(seq_len, max(ends))


def load_calvados_fep_tsv(tsv_path: str, mutants: List[str]) -> Optional[Dict[str, np.ndarray]]:
    """Load optional C++20 CALVADOS-2 Zwanzig FEP table aligned to `mutants`."""
    if not os.path.isfile(tsv_path):
        return None
    by_mut = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            by_mut[row["mutant"]] = (float(row["dF_mono"]), float(row["dRg_reweight"]))
    if len(by_mut) < len(mutants):
        return None
    df_mono = np.empty(len(mutants), dtype=np.float64)
    drg = np.empty(len(mutants), dtype=np.float64)
    for i, m in enumerate(mutants):
        if m not in by_mut:
            return None
        df_mono[i], drg[i] = by_mut[m]
    return {"dF_mono": df_mono, "dRg_reweight": drg}


def load_af2_plddt_for_assay(
    ref_row: Dict[str, str],
    af2_source: str,
) -> Optional[np.ndarray]:
    """Read per-residue AlphaFold2 C-alpha pLDDT from a PDB folder or ZIP archive."""
    if not af2_source:
        return None
    L = int(ref_row["seq_len"])
    plddt = np.full(L, np.nan, dtype=np.float64)
    pfs = [x.strip() for x in ref_row.get("pdb_file", "").split("|") if x.strip()]
    prs = [x.strip() for x in ref_row.get("pdb_range", "").split("|") if x.strip()]
    if not pfs:
        return None

    def _parse_pdb_text(text: str) -> Dict[int, float]:
        res_b = {}
        for line in text.splitlines():
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                res_b[int(line[22:26].strip())] = float(line[60:66].strip())
        return res_b

    zf = None
    pdb_index = {}
    if af2_source.endswith(".zip") and os.path.isfile(af2_source):
        zf = zipfile.ZipFile(af2_source, "r")
        pdb_index = {n.split("/")[-1]: n for n in zf.namelist() if n.endswith(".pdb")}

    try:
        for pf, pr in zip(pfs, prs):
            text = None
            if zf is not None:
                if pf in pdb_index:
                    text = zf.read(pdb_index[pf]).decode("utf-8", errors="replace")
            else:
                cand = os.path.join(af2_source, pf)
                if os.path.isfile(cand):
                    with open(cand, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read()
            if not text:
                continue
            rb = _parse_pdb_text(text)
            if not rb:
                continue
            p0, p1 = [int(x) for x in pr.split("-")]
            use_offset = min(rb.keys()) == 1 and p0 > 1 and max(rb.keys()) <= (p1 - p0 + 5)
            for k, v in rb.items():
                idx1 = (p0 - 1) + k if use_offset else k
                if 1 <= idx1 <= L:
                    plddt[idx1 - 1] = v
    finally:
        if zf is not None:
            zf.close()

    return plddt


def _zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-12 else np.zeros_like(x)


def read_dms_rows(dms_source: str, dms_filename: str, zf_dms: Optional[zipfile.ZipFile] = None) -> List[Dict[str, str]]:
    """Read a ProteinGym DMS substitution CSV from either a directory or a ZIP archive."""
    if zf_dms is not None:
        target = None
        for cand in (dms_filename, f"DMS_ProteinGym_substitutions/{dms_filename}"):
            if cand in zf_dms.namelist():
                target = cand
                break
        if target is None:
            matches = [n for n in zf_dms.namelist() if n.endswith("/" + dms_filename) or n == dms_filename]
            if not matches:
                raise FileNotFoundError(f"{dms_filename} not found inside {dms_source}")
            target = matches[0]
        with zf_dms.open(target) as f:
            return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
    path = os.path.join(dms_source, dms_filename)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_single_assay(
    ref_row: Dict[str, str],
    dms_rows: List[Dict[str, str]],
    predictor: ThermoIDPPredictor,
    mode: str = "additive",
    use_mutated_region: bool = False,
    calvados_fep_folder: Optional[str] = None,
    fusion_baseline_folder: Optional[str] = None,
    fusion_baseline_col: Optional[str] = None,
    af2_structure_folder: Optional[str] = None,
    fusion_alpha: float = 0.5,
    fusion_gate: str = "af2_assay",
    fusion_sign_mode: str = "unsupervised_corr",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score all variants of one ProteinGym DMS substitution assay (zero DMS labels used)."""
    dms_id = ref_row["DMS_id"]
    wt_seq = ref_row["target_seq"].upper()
    L = len(wt_seq)

    mutants = [row["mutant"] for row in dms_rows]
    mut_specs_full = [parse_mutant_string(m, offset=1) for m in mutants]

    if use_mutated_region and ref_row.get("region_mutated"):
        reg_s, reg_e = parse_region_mutated(ref_row["region_mutated"], L)
        all_ps = [p for sp in mut_specs_full for p, _ in sp]
        reg_s = min(reg_s, min(all_ps) + 1)
        reg_e = max(reg_e, max(all_ps) + 1)
        if reg_e - reg_s + 1 < predictor.k_b:
            need = predictor.k_b - (reg_e - reg_s + 1)
            reg_s = max(1, reg_s - need // 2)
            reg_e = min(L, reg_s + predictor.k_b - 1)
            reg_s = max(1, reg_e - predictor.k_b + 1)
        eval_seq = wt_seq[reg_s - 1 : reg_e]
        eval_specs = [[(p - (reg_s - 1), aa) for p, aa in sp] for sp in mut_specs_full]
    else:
        eval_seq = wt_seq
        eval_specs = mut_specs_full

    calvados_fep = None
    if mode == "3macro_cg" and calvados_fep_folder:
        calvados_fep = load_calvados_fep_tsv(os.path.join(calvados_fep_folder, f"{dms_id}.tsv"), mutants)

    res = predictor.score_variants(eval_seq, eval_specs, calvados_fep=calvados_fep)
    mode_key = {
        "additive": "pred_additive",
        "2macro": "pred_2macro",
        "3macro_seq": "pred_3macro_seq",
        "3macro_cg": "pred_3macro_cg",
    }[mode]
    thermo_scores = res[mode_key]
    meta = dict(res["wt_macrostates"])

    # Optional strictly zero-shot disorder-gated orthogonal fusion with an open ProteinGym baseline
    if fusion_baseline_folder and fusion_baseline_col:
        b_path = os.path.join(fusion_baseline_folder, f"{dms_id}.csv")
        by_mut = {}
        with open(b_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                val = row[fusion_baseline_col]
                by_mut[row["mutant"]] = float(val) if val != "" else float("nan")
        base_scores = np.array([by_mut[m] for m in mutants], dtype=np.float64)
        if np.any(np.isnan(base_scores)):
            base_scores = np.nan_to_num(base_scores, nan=float(np.nanmedian(base_scores)))

        zb = _zscore(base_scores)
        zt = _zscore(thermo_scores)
        r_bt = float(spearmanr(base_scores, thermo_scores).statistic)
        if np.isnan(r_bt):
            r_bt = 0.0
        if fusion_sign_mode == "fixed_pos":
            sign_factor = 1.0
        elif fusion_sign_mode == "unsupervised_sign":
            sign_factor = 1.0 if r_bt >= 0.0 else -1.0
        else:  # unsupervised_corr
            sign_factor = r_bt

        if fusion_gate == "none":
            gate = 1.0
        elif fusion_gate == "seq_topidp":
            reg_s, reg_e = parse_region_mutated(ref_row.get("region_mutated", f"1-{L}"), L)
            desc = compute_disorder_descriptors(wt_seq[reg_s - 1 : reg_e])
            gate = float(np.clip(desc["mean_top_idp"] / 0.15, 0.0, 1.0))
        else:
            plddt = load_af2_plddt_for_assay(ref_row, af2_structure_folder or "")
            if plddt is None:
                gate = 0.0
            elif fusion_gate == "af2_mut":
                mut_p = np.array(
                    [
                        float(np.mean([plddt[p] for p, _ in sp if not np.isnan(plddt[p])]))
                        if any(not np.isnan(plddt[p]) for p, _ in sp)
                        else 85.0
                        for sp in mut_specs_full
                    ],
                    dtype=np.float64,
                )
                gate = np.clip((75.0 - mut_p) / 25.0, 0.0, 1.0)
            else:  # af2_assay (canonical Jumper et al. 2021 frac pLDDT < 70)
                uniq = sorted({p for sp in mut_specs_full for p, _ in sp})
                sp_vals = plddt[uniq]
                valid = sp_vals[~np.isnan(sp_vals)]
                gate = float(np.mean(valid < 70.0)) if len(valid) else 0.0

        thermo_scores = zb + (fusion_alpha * sign_factor) * gate * zt
        meta["fusion_r_bt"] = r_bt
        meta["fusion_gate_mean"] = float(np.mean(gate))

    return thermo_scores, meta


def main():
    parser = argparse.ArgumentParser(description="ThermoIDP zero-shot scoring for ProteinGym DMS substitutions")
    parser.add_argument(
        "--DMS_reference_file_path",
        type=str,
        default="reference_files/DMS_substitutions.csv",
        help="Path to ProteinGym DMS_substitutions.csv reference file",
    )
    parser.add_argument(
        "--DMS_data_folder",
        type=str,
        required=True,
        help="Path to folder of DMS substitution CSVs or DMS_ProteinGym_substitutions.zip",
    )
    parser.add_argument(
        "--DMS_index",
        type=int,
        default=None,
        help="Optional 0-based index into DMS reference file; if omitted, scores all assays",
    )
    parser.add_argument(
        "--output_scores_folder",
        type=str,
        required=True,
        help="Output folder for per-assay CSVs, or a .zip path to store all CSVs compressed",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="additive",
        choices=["additive", "2macro", "3macro_seq", "3macro_cg"],
        help="Zero-shot ThermoIDP formulation (default: additive — switching-free, length-invariant)",
    )
    parser.add_argument(
        "--score_column",
        type=str,
        default="ThermoIDP_score",
        help="Column name for model predictions in output CSV",
    )
    parser.add_argument(
        "--use_mutated_region",
        action="store_true",
        help="Evaluate on the excised region_mutated domain slice rather than full target_seq",
    )
    parser.add_argument(
        "--calvados_fep_folder",
        type=str,
        default=None,
        help="Optional folder of precomputed C++20 CALVADOS-2 FEP TSVs (<DMS_id>.tsv) for --mode 3macro_cg",
    )
    parser.add_argument(
        "--fusion_baseline_folder",
        type=str,
        default=None,
        help="Optional folder of open ProteinGym baseline score CSVs for zero-shot disorder-gated fusion",
    )
    parser.add_argument(
        "--fusion_baseline_col",
        type=str,
        default=None,
        help="Column name in baseline CSVs to fuse with ThermoIDP",
    )
    parser.add_argument(
        "--af2_structure_folder",
        type=str,
        default=None,
        help="Optional AF2 PDB folder or ProteinGym_AF2_structures.zip for pLDDT disorder gating",
    )
    parser.add_argument("--fusion_alpha", type=float, default=0.5, help="Disorder-gated fusion weight")
    parser.add_argument(
        "--fusion_gate",
        type=str,
        default="af2_assay",
        choices=["none", "seq_topidp", "af2_assay", "af2_mut"],
        help="Zero-shot disorder gate for optional fusion",
    )
    parser.add_argument(
        "--fusion_sign_mode",
        type=str,
        default="unsupervised_sign",
        choices=["fixed_pos", "unsupervised_sign", "unsupervised_corr"],
        help="Zero-shot sign alignment for optional fusion (uses 0 DMS labels)",
    )
    args = parser.parse_args()

    with open(args.DMS_reference_file_path, "r", encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))

    if args.DMS_index is not None:
        if args.DMS_index < 0 or args.DMS_index >= len(ref_rows):
            raise IndexError(f"DMS_index {args.DMS_index} out of range [0, {len(ref_rows) - 1}]")
        selected = [ref_rows[args.DMS_index]]
    else:
        selected = ref_rows

    predictor = ThermoIDPPredictor()
    zf_dms = (
        zipfile.ZipFile(args.DMS_data_folder, "r")
        if args.DMS_data_folder.endswith(".zip") and os.path.isfile(args.DMS_data_folder)
        else None
    )
    write_zip = args.output_scores_folder.endswith(".zip")
    zf_out = None
    if write_zip:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_scores_folder)), exist_ok=True)
        zf_out = zipfile.ZipFile(args.output_scores_folder, "w", compression=zipfile.ZIP_DEFLATED)
    else:
        os.makedirs(args.output_scores_folder, exist_ok=True)

    try:
        for ref_row in selected:
            dms_id = ref_row["DMS_id"]
            wt_seq = ref_row["target_seq"].upper()
            dms_rows = read_dms_rows(args.DMS_data_folder, ref_row["DMS_filename"], zf_dms=zf_dms)
            scores, _ = score_single_assay(
                ref_row=ref_row,
                dms_rows=dms_rows,
                predictor=predictor,
                mode=args.mode,
                use_mutated_region=args.use_mutated_region,
                calvados_fep_folder=args.calvados_fep_folder,
                fusion_baseline_folder=args.fusion_baseline_folder,
                fusion_baseline_col=args.fusion_baseline_col,
                af2_structure_folder=args.af2_structure_folder,
                fusion_alpha=args.fusion_alpha,
                fusion_gate=args.fusion_gate,
                fusion_sign_mode=args.fusion_sign_mode,
            )

            has_dms_score = len(dms_rows) > 0 and "DMS_score" in dms_rows[0]
            fieldnames = ["mutant", "mutated_sequence", args.score_column] + (["DMS_score"] if has_dms_score else [])
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            writer.writerow(fieldnames)
            for row, sc in zip(dms_rows, scores):
                mut = row["mutant"]
                mseq = row.get("mutated_sequence") or get_mutated_sequence(wt_seq, mut, start_idx=1)
                out_row = [mut, mseq, f"{float(sc):.8f}"]
                if has_dms_score:
                    out_row.append(row["DMS_score"])
                writer.writerow(out_row)

            csv_text = buf.getvalue()
            if zf_out is not None:
                zf_out.writestr(f"{dms_id}.csv", csv_text)
            else:
                out_path = os.path.join(args.output_scores_folder, f"{dms_id}.csv")
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(csv_text)
            print(f"Scored {dms_id}: {len(dms_rows)} variants ({args.mode})", flush=True)
    finally:
        if zf_dms is not None:
            zf_dms.close()
        if zf_out is not None:
            zf_out.close()


if __name__ == "__main__":
    main()
