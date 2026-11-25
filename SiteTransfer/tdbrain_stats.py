"""Whole-brain comparison of the external-site groups with the combined reference (held-out reference of the main sites
plus the external site's own held-out controls), and calibration of the transferred scores in the external held-out
controls.

Inputs:  <panel_dir>/tdbrain_full_panel_zscores_*.csv from tdbrain_panel.py; the reference z-score table
         all_diags_zscores_unique.csv from diagnoses_zscore_table.py
Outputs: <panel_dir>/wholebrain_stats.csv, <panel_dir>/calibration_per_model.csv

Usage:
    python tdbrain_stats.py --panel_dir results --ref_table all_diags_zscores_unique.csv
"""
import argparse
import glob
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser(description="Whole-brain statistics of the external site")
parser.add_argument("--panel_dir", required=True)
parser.add_argument("--ref_table", required=True)
args = parser.parse_args()
OUT = args.panel_dir
REF_LONG = args.ref_table
MIN_N_PER_GROUP = 10
HEALTHY = ("control", "no_diagnosis")
FEATURES = ["delta_dB", "theta_dB", "alpha_dB", "beta_dB", "gamma_dB", "PAF", "oneoverf",
            "oneoverfintercept", "theta_beta_ratio_log", "theta_alpha_ratio_log", "fast_slow_ratio_log"]


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    ps = p[ok]
    order = np.argsort(ps)
    adj = ps[order] * len(ps) / (np.arange(len(ps)) + 1)
    adj = np.clip(np.minimum.accumulate(adj[::-1])[::-1], 0, 1)
    out = np.empty(len(ps))
    out[order] = adj
    q[ok] = out
    return q


def cohens_d(x, y):
    sp = np.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / (len(x) + len(y) - 2))
    return (np.mean(x) - np.mean(y)) / sp if sp > 0 else np.nan


def wholebrain(df):
    return df.groupby(["subject", "feature_type"], as_index=False)["z_score"].mean()


panel = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/tdbrain_full_panel_zscores_*.csv"))],
                  ignore_index=True).dropna(subset=["z_score"])
print(f"panel: {panel['feature'].nunique()} models, {panel['subject'].nunique()} subjects")

calib = ~panel["is_calibration"].astype(bool)
healthy = panel["is_reference"].astype(bool)
own_ref = wholebrain(panel[calib & healthy])
patients = wholebrain(panel[~healthy]).merge(panel[["subject", "affected"]].drop_duplicates(), on="subject")

ref = pd.read_csv(REF_LONG, usecols=["subject", "diagnosis", "feature", "z"])
ref = ref[ref["diagnosis"].str.lower() == "reference"]
lower = {f.lower(): f for f in FEATURES}
ref = ref[ref["feature"].str.lower().isin(lower)].copy()
ref["feature_type"] = ref["feature"].str.lower().map(lower)
main_ref = wholebrain(ref.rename(columns={"z": "z_score"}))
assert not set(main_ref["subject"]) & set(own_ref["subject"])
combined = pd.concat([main_ref, own_ref], ignore_index=True)
print(f"reference: {main_ref['subject'].nunique()} main + {own_ref['subject'].nunique()} TDBRAIN controls")

rows = []
for ft in FEATURES:
    r = combined.loc[combined["feature_type"] == ft, "z_score"].values
    for g in sorted(patients["affected"].unique()):
        x = patients.loc[(patients["feature_type"] == ft) & (patients["affected"] == g), "z_score"].values
        if len(x) < MIN_N_PER_GROUP or len(r) < MIN_N_PER_GROUP:
            rows.append(dict(feature_type=ft, group=g, n=len(x), n_reference=len(r)))
            continue
        u, p = stats.mannwhitneyu(x, r, alternative="two-sided")
        rows.append(dict(feature_type=ft, group=g, n=len(x), n_reference=len(r), u=u, p=p,
                         rank_biserial=2 * u / (len(x) * len(r)) - 1, cohens_d=cohens_d(x, r)))
st = pd.DataFrame(rows)
st["q"] = bh_fdr(st["p"].values)
st.to_csv(f"{OUT}/wholebrain_stats.csv", index=False)
print(f"{len(st)} tests, {int((st['q'] < 0.05).sum())} significant at q<0.05")

held = panel[calib & healthy]
cal = held.groupby("feature")["z_score"].agg(
    n="size", z_mean="mean", z_sd="std",
    coverage95=lambda z: float(np.mean(np.abs(z) < 1.96))).reset_index()
cal.to_csv(f"{OUT}/calibration_per_model.csv", index=False)
print(f"held-out TDBRAIN controls, {len(cal)} models: median z mean {cal['z_mean'].median():.3f}, "
      f"median z SD {cal['z_sd'].median():.3f} (range {cal['z_sd'].min():.2f} to {cal['z_sd'].max():.2f}), "
      f"median 95% coverage {cal['coverage95'].median():.3f}, n controls {held['subject'].nunique()}")
