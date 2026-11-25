"""Site transfer of the 121 models to the external site (TDBRAIN): 11 lobes x 11 feature types.

For every model the calibration sample (262 healthy individuals, stratified over 10 age bins) is drawn from the external
site, the offsets of the four distribution parameters are estimated with the shrinkage prior on the location offset, and
the calibration and the remaining individuals of the site are scored. Long-format output: one row per model and individual.

Inputs:  <tdbrain_dir>/site_transfer_ready.csv and test_set_ready.csv: the two cleaned feature tables of the external site, written
         by running stages 00 to 3 on its recordings (columns as in train_all_clean.csv: feature columns <Lobe>_<feature> and
         age, sex, eyes, site (= TDBRAIN), subject, affected, pct_retained, fooof_r2_mean, rs_time_total); the models from
         4_Training. The two files are pooled; the calibration sample is drawn from the healthy individuals of the pool.
Outputs: <out_dir>/tdbrain_full_panel_zscores[_<lobe>].csv, tdbrain_full_panel_summary[_<lobe>].csv,
         tdbrain_full_panel_failures[_<lobe>].csv

Usage:
    python tdbrain_panel.py --model_dir models/PVC_formulaC/model_cache/saved_models --tdbrain_dir features --out_dir results [LOBE ...]
"""
import argparse
import os
import time
import numpy as np
import pandas as pd

from normgamlss.site_transfer_utils import _filter_healthy_subjects, _apply_sampling_strategy
from site_transfer import manual_site_transfer

NEW_SITE_LABEL = "TDBRAIN"
EYES_MAP = {"ec": 0, "eo": 1}
SAMPLE_SIZE = 262

LOBES = ["LeftFrontalLobe", "LeftOccipitalLobe", "LeftParietalLobe", "LeftTemporalLobe",
         "MedianFrontalLobe", "MedianOccipitalLobe", "MedianParietalLobe",
         "RightFrontalLobe", "RightOccipitalLobe", "RightParietalLobe", "RightTemporalLobe"]

parser = argparse.ArgumentParser(description="Site transfer of the trained models to the external site")
parser.add_argument("--model_dir", required=True, help="Folder with model_<feature>_formula1.rds")
parser.add_argument("--tdbrain_dir", required=True, help="Folder with site_transfer_ready.csv and test_set_ready.csv")
parser.add_argument("--out_dir", required=True)
parser.add_argument("lobes", nargs="*", help="Lobes to process (default: all 11)")
args = parser.parse_args()
MODEL_DIR, TDBRAIN_DIR, OUT_DIR = args.model_dir, args.tdbrain_dir, args.out_dir
TAG = f"_{args.lobes[0]}" if args.lobes else ""
LOBES = args.lobes or LOBES
SUFFIXES = ["delta_dB", "theta_dB", "alpha_dB", "beta_dB", "gamma_dB",
            "PAF", "oneoverf", "oneoverfintercept",
            "theta_beta_ratio_log", "theta_alpha_ratio_log", "fast_slow_ratio_log"]


HEALTHY_LABELS = ("control", "no_diagnosis")


def load_df2():
    calib = pd.read_csv(f"{TDBRAIN_DIR}/site_transfer_ready.csv")
    test = pd.read_csv(f"{TDBRAIN_DIR}/test_set_ready.csv")
    df2 = pd.concat([calib, test], ignore_index=True)
    df2["is_reference"] = df2["affected"].isin(HEALTHY_LABELS)  # single source of truth
    return df2


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df2 = load_df2()
    affected_binary = np.where(df2.loc[df2["site"] == NEW_SITE_LABEL, "is_reference"], 0, 1)

    all_results = []
    failures = []
    t0 = time.time()
    for lobe in LOBES:
        for suffix in SUFFIXES:
            feature = f"{lobe}_{suffix}"
            model_path = os.path.join(MODEL_DIR, f"model_{feature}_formula1.rds")
            if not os.path.exists(model_path):
                print(f"[SKIP] no model for {feature}")
                failures.append({"feature": feature, "reason": "no model file"})
                continue
            if feature not in df2.columns:
                print(f"[SKIP] {feature} not in TDBRAIN data")
                failures.append({"feature": feature, "reason": "not in data"})
                continue
            try:
                site_rows = df2[df2["site"] == NEW_SITE_LABEL].copy()
                if not pd.api.types.is_numeric_dtype(site_rows["eyes"]):
                    site_rows["eyes"] = site_rows["eyes"].map(EYES_MAP)
                healthy = _filter_healthy_subjects(site_rows, affected=affected_binary, affected_col_name="affected")
                cal = _apply_sampling_strategy(healthy, SAMPLE_SIZE, "stratified_age", {"age_col": "age", "n_bins": 10, "random_state": 42})
                res = manual_site_transfer(model_path, cal, feature, heldout=site_rows.loc[~site_rows.index.isin(cal.index)], params_adjusted=4, shrinkage="offset")
                z_scores = pd.concat([res["calibration"]["z"], res["heldout"]["z"]]).reindex(site_rows.index).values
                calib_subjects = set(df2.loc[cal.index, "subject"])
                out = site_rows[["subject", "age", "sex", "affected", "is_reference"]].copy()
                out["is_calibration"] = out["subject"].isin(calib_subjects)
                out["z_score"] = z_scores
                out["feature"] = feature
                out["lobe"] = lobe
                out["feature_type"] = suffix
                all_results.append(out)
                print(f"[OK] {feature}  ({time.time() - t0:.0f}s elapsed)")
            except Exception as e:
                print(f"[FAIL] {feature}: {e}")
                failures.append({"feature": feature, "reason": str(e)})

    if all_results:
        result_df = pd.concat(all_results, ignore_index=True)
        out_path = os.path.join(OUT_DIR, f"tdbrain_full_panel_zscores{TAG}.csv")
        result_df.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}  ({len(all_results)}/{len(LOBES) * len(SUFFIXES)} features)")

        summary = (result_df[~result_df["is_calibration"]]
                   .groupby(["feature_type", "lobe", "affected"])["z_score"]
                   .agg(["mean", "std", "count"]).reset_index())
        summary_path = os.path.join(OUT_DIR, f"tdbrain_full_panel_summary{TAG}.csv")
        summary.to_csv(summary_path, index=False)
        print(f"Saved: {summary_path}")

    if failures:
        fail_path = os.path.join(OUT_DIR, f"tdbrain_full_panel_failures{TAG}.csv")
        pd.DataFrame(failures).to_csv(fail_path, index=False)
        print(f"\n{len(failures)} feature(s) failed/skipped -- see {fail_path}")

    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
