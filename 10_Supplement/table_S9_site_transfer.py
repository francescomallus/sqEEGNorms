"""Table S9: site transfer by calibration sample size, without site adjustment and with the main site transfer (4 offsets, shrinkage on the location offset), on FIXED held-out sets.
Ten fixed held-out sets of 437 age-stratified reference individuals of the ext. site (TDBRAIN) were defined once each (define_fixed_heldout.py, splits 1 to 10); in each split the held-out set is the same for every
calibration size and both methods, and the calibration samples are drawn age-stratified from the other 436 individuals (10 random draws per size). Within a split: median over the draws for each model, then median over the 121 models
(as Supplementary Fig. S6D-G). The table gives the mean of these values over the 10 splits and their SD across the splits.
Input: SiteTransfer/results/methods_comparison_fixed/<region>_fixed_s<k>_stats.csv (methods_numpy_fixed.py). Output: Table_S9_site_transfer.csv"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import glob, os
import pandas as pd
FIX = ROOTDIR + "SiteTransfer/results/methods_comparison_fixed"
OUT = str(SUPP_DIR / "Table_S9_site_transfer.csv")
LABEL = {"none": "Without site adjustment", "np_k4_offset": "Site transfer (4 offsets, shrinkage on location)"}
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(FIX + "/*_fixed_s*_stats.csv"))], ignore_index=True)
d = d[d.method.isin(LABEL)]
assert d.groupby("method").feature.nunique().eq(121).all() and d.split.nunique() == 10
M = ["z_mean", "z_sd", "z_skew", "z_exkurt", "cov95", "n_eval", "n_cal"]
g = d.groupby(["method", "N", "split", "feature"])[M].median().reset_index()
per_split = g.groupby(["method", "N", "split"])[M].median().reset_index()         # one value per split
q = per_split.groupby(["method", "N"])[M].mean().reset_index()
s = per_split.groupby(["method", "N"])[M[:5]].std(ddof=1).reset_index().rename(columns={m: m + "_sd" for m in M[:5]})
q = q.merge(s, on=["method", "N"]); q["n_draws"] = [d[(d.method == m) & (d.N == n)].groupby("split").rep.nunique().median() for m, n in zip(q.method, q.N)]
q = q[~((q.method == "none") & (q.N != 20))].copy()      # without adjustment the scores do not depend on the calibration size: one row
q.loc[q.method == "none", ["N", "n_cal", "n_draws"]] = [0, 0, 1]
q["method"] = pd.Categorical(q.method, ["none", "np_k4_offset"], ordered=True); q = q.sort_values(["method", "N"])
q["method"] = q.method.map(LABEL); q["n_models"] = 121; q["n_splits"] = 10
cols = ["method", "N", "n_cal"] + [c for m in M[:5] for c in (m, m + "_sd")] + ["n_eval", "n_models", "n_splits", "n_draws"]
q = q[cols].rename(columns={"method": "Method", "N": "Calibration individuals", "n_cal": "Calibration individuals used (mean of the split medians)",
    "z_mean": "Mean z (held-out reference)", "z_mean_sd": "Mean z, SD across splits", "z_sd": "SD of z (held-out reference)", "z_sd_sd": "SD of z, SD across splits",
    "z_skew": "Skewness of z", "z_skew_sd": "Skewness, SD across splits", "z_exkurt": "Excess kurtosis of z", "z_exkurt_sd": "Excess kurtosis, SD across splits",
    "cov95": "Coverage of the central 95% interval", "cov95_sd": "Coverage, SD across splits", "n_eval": "Held-out reference individuals scored (mean of the split medians)",
    "n_models": "Models", "n_splits": "Fixed held-out splits", "n_draws": "Random calibration draws per split"})
SUPP_DIR.mkdir(parents=True, exist_ok=True); q.round(4).to_csv(OUT, index=False)
print(q.round(3).T.to_string(header=False)); print("saved", OUT)
