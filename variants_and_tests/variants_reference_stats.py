"""Group comparisons against a variant reference: whole-brain z-scores of the diagnostic cohorts against the held-out reference
scored with the variant models.

--variant controls   models trained on participants without a diagnosis; reference = the held-out participants labelled control
--variant ec, eo     eyes-closed-only or eyes-open-only models; reference = held-out control and no_diagnosis participants,
                     recordings of that condition only

Whole-brain z is the mean over the regions of each recording and feature; one recording per participant (eyes closed when both
exist). Mann-Whitney U test and rank-biserial correlation per cohort and feature, Benjamini-Hochberg within each diagnostic
category.

Inputs:  <models_dir>/VARIANTS/<variant>/zscores/zscores_<variant>_*.csv (variants_zscores.py)
Output:  <out_dir>/controls_only_reference_stats.csv (controls) or <variant>_only_reference_stats.csv

Usage:
    python variants_reference_stats.py --variant controls --models_dir models --out_dir variant_stats
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

parser = argparse.ArgumentParser(description="Group comparisons against a variant reference")
parser.add_argument('--variant', required=True, choices=['controls', 'ec', 'eo'])
parser.add_argument('--models_dir', required=True)
parser.add_argument('--out_dir', required=True)
args = parser.parse_args()
VARIANT = args.variant
ZDIR = os.path.join(args.models_dir, 'VARIANTS', VARIANT, 'zscores')
OUT = args.out_dir
COHORTS = {"adhd": "ADHD", "asd": "ASD", "anxiety": "Anxiety", "ptsd": "PTSD",
           "alzheimer": "Alzheimer", "frontotemporaldementia": "FTD"}
CATEGORY = {"adhd": "neurodevelopmental", "asd": "neurodevelopmental",
            "alzheimer": "dementia", "frontotemporaldementia": "dementia",
            "anxiety": "psychiatric", "ptsd": "psychiatric"}

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ZDIR, f"zscores_{VARIANT}_*.csv")))]
print("files:", len(frames))
df = pd.concat(frames, ignore_index=True)
df = df[df["set"] == "heldout"].copy()
df["feat"] = df["feature"].str.split("_", n=1).str[1]
df["eyes"] = df["eyes"].astype(str).str.replace(r"\.0$", "", regex=True)
REF = ["control"] if VARIANT == "controls" else ["control", "no_diagnosis"]
df = df[df["affected"].isin(REF + list(COHORTS))].copy()
if VARIANT in ("ec", "eo"):
    df = df[df["eyes"].astype(str).str.replace(r"\.0$", "", regex=True) == ("0" if VARIANT == "ec" else "1")].copy()

# mean over the available regions, per recording and feature
rec = df.groupby(["subject", "affected", "eyes", "feat"], as_index=False)["z"].mean()
# one recording per participant: eyes closed (0) when both exist
rec = rec.sort_values("eyes", kind="mergesort").drop_duplicates(["subject", "feat"], keep="first")

ref = rec[rec["affected"].isin(REF)]
print("reference individuals per feature:", ref.groupby("feat")["subject"].nunique().to_dict())
for g in COHORTS:
    print(g, "individuals per feature:", rec[rec["affected"] == g].groupby("feat")["subject"].nunique().min())

rows = []
for g in COHORTS:
    for feat, a in rec[rec["affected"] == g].groupby("feat"):
        b = ref[ref["feat"] == feat]["z"].to_numpy()
        a = a["z"].to_numpy()
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"group": COHORTS[g], "category": CATEGORY[g], "feature": feat,
                     "n_group": len(a), "n_reference": len(b),
                     "median_group": np.median(a), "median_reference": np.median(b),
                     "U": u, "p": p, "rank_biserial_r": 2.0 * u / (len(a) * len(b)) - 1.0})
res = pd.DataFrame(rows)
res["p_FDR"] = np.nan
for cat, idx in res.groupby("category").groups.items():
    res.loc[idx, "p_FDR"] = multipletests(res.loc[idx, "p"], method="fdr_bh")[1]

os.makedirs(OUT, exist_ok=True)
res.to_csv(os.path.join(OUT, "controls_only_reference_stats.csv" if VARIANT == "controls" else f"{VARIANT}_only_reference_stats.csv"), index=False)
print(res.groupby("group").agg(n=("n_group", "first"), min_p=("p", "min"), min_pFDR=("p_FDR", "min"),
                                max_abs_r=("rank_biserial_r", lambda x: x.abs().max()),
                                n_sig=("p_FDR", lambda x: int((x < 0.05).sum()))))
