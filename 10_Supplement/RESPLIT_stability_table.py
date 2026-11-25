"""Supplementary Table S2, section "Fold stability per model": the summary of RESPLIT_Stability_Analysis.py recomputed from the
saved fold curves (analysis/fold_curves.pkl), optionally without some splits. No refitting, no R: the common age window is the
intersection of the training age ranges of the retained splits, as in the original script.
usage: RESPLIT_stability_table.py [--exclude 2 ...] --out DIR [--check original_summary.csv]
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import os, sys, glob, pickle, argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--exclude", type=int, nargs="*", default=[]); ap.add_argument("--out", required=True); ap.add_argument("--check", default=None)
A = ap.parse_args()
TB = ROOTDIR + "4_Training"; N_FOLDS = 10
CLEAN = TB + "/train_test_files/cleaned/train_all_clean.csv"
MODEL_BASE = TB + "/models/RESPLIT_STABILITY_df654"
P = pickle.load(open(TB + "/RESPLIT_STABILITY/analysis/fold_curves.pkl", "rb")); age_grid = P["age_grid"]; curves = P["curves"]
_te = pd.read_csv(CLEAN.replace("train_all_clean", "test_all_clean"), low_memory=False); _te = _te[_te["affected"].isin(["control", "no_diagnosis"])]
df = pd.concat([pd.read_csv(CLEAN, low_memory=False), _te], ignore_index=True); df["subject"] = df["subject"].astype(str); df["age"] = pd.to_numeric(df["age"], errors="coerce")
TRAIN_OF = {k: set(pd.read_csv(f"{TB}/RESPLIT_STABILITY/split_assignments_{k}.csv").query("set == \"train\"")["subject"].astype(str)) for k in range(N_FOLDS)}
keep = [k for k in range(N_FOLDS) if k not in A.exclude]; print("splits kept:", keep, "| excluded:", A.exclude)
def final_rungs(label):
    d = (TB + "/models/PVC_formulaC") if label == "full" else MODEL_BASE + "/split" + label.replace("fold", "")
    lgs = sorted(glob.glob(d + "/ladder_log*.csv"))
    if not lgs: return {}
    L = pd.concat([pd.read_csv(g, header=None, names=["feature", "rung", "status", "mu_out", "sigma_rel"]) for g in lgs], ignore_index=True)
    L = L[L["feature"] != "feature"]; L["rung"] = pd.to_numeric(L["rung"], errors="coerce"); L = L.dropna(subset=["feature", "rung"]); L["rung"] = L["rung"].astype(int)
    return L[L["status"] == "accepted"].groupby("feature")["rung"].min().to_dict()
full_rung = final_rungs("full"); fold_rungs = {k: final_rungs(f"fold{k}") for k in keep}
rows = []
for feature, per_label in curves.items():
    ks = [k for k in keep if f"fold{k}" in per_label]; row = {"feature": feature, "n_folds_ok": len(ks)}
    if len(ks) >= 2:
        xl, xr = [], []
        for k in ks:
            s = df[df["subject"].isin(TRAIN_OF[k])]; a = s.loc[s[feature].notna(), "age"]; xl.append(float(a.min())); xr.append(float(a.max()))
        M = np.vstack([per_label[f"fold{k}"] for k in ks]); lo, hi = max(xl), min(xr); in_win = (age_grid >= lo) & (age_grid <= hi)
        sd_pt = M.std(axis=0, ddof=1); rng_pt = M.max(axis=0) - M.min(axis=0)
        if in_win.sum() >= 2:
            row.update({"common_age_lo": lo, "common_age_hi": hi, "max_sd_common": float(sd_pt[in_win].max()), "mean_sd_common": float(sd_pt[in_win].mean()),
                        "max_range_common": float(rng_pt[in_win].max()), "mean_range_common": float(rng_pt[in_win].mean()),
                        "max_sd_full_grid": float(sd_pt.max()), "mean_sd_full_grid": float(sd_pt.mean())})
    rows.append(row)
S = pd.DataFrame(rows)
S["rung_full"] = S["feature"].map(full_rung)
S["n_folds_rung_differs_from_full"] = [sum(1 for k in keep if fold_rungs[k].get(f) is not None and fold_rungs[k].get(f) != full_rung.get(f)) for f in S["feature"]]
q = df[list(S["feature"])].quantile([0.02, 0.98]); S["feature_range_p2_p98"] = S["feature"].map((q.loc[0.98] - q.loc[0.02]).to_dict())
S["rel_mean_sd"] = S["mean_sd_common"] / S["feature_range_p2_p98"]
os.makedirs(A.out, exist_ok=True); S.to_csv(A.out + "/fold_stability_summary.csv", index=False); print("wrote", A.out + "/fold_stability_summary.csv", S.shape)
if A.check:
    O = pd.read_csv(A.check).set_index("feature").loc[S["feature"]]; N = S.set_index("feature")
    for c in N.columns: print(f"  check {c:34s} max |diff| = {float(np.nanmax(np.abs(O[c].astype(float).values - N[c].astype(float).values))):.2e}")
print("n_folds_ok:", S.n_folds_ok.value_counts().to_dict(), "| median mean_sd_common %.3f | median max_sd_common %.3f" % (S.mean_sd_common.median(), S.max_sd_common.median()))
