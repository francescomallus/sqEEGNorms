"""Supplementary Fig. S1: raw whole-brain features by age and site.

One feature (whole-brain average) against age, one dot per reference individual (eyes closed), colored by site; the external
site as crosses.

Inputs:  train_all_clean.csv and test_all_clean.csv (--cleaned_dir), the external-site files site_transfer_ready.csv and
         test_set_ready.csv (--ext_dir), site_letter_mapping.csv written by 0_Dataset_and_demographics/figure1_build.py
Output:  <out>/Figure_S1.png and .pdf (600 dpi)

Usage:
    python supp_raw_features.py --cleaned_dir train_test_files/cleaned --ext_dir tdbrain_features --site_map site_letter_mapping.csv
"""
import argparse
import os
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cleaned_dir", required=True)
ap.add_argument("--ext_dir", required=True)
ap.add_argument("--site_map", required=True)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "supplementary"))
A = ap.parse_args()
C = A.cleaned_dir.rstrip("/") + "/"
F = A.ext_dir.rstrip("/") + "/"
LET = pd.read_csv(A.site_map)
tr = pd.read_csv(C + "train_all_clean.csv", low_memory=False); te = pd.read_csv(C + "test_all_clean.csv", low_memory=False)
d = pd.concat([tr, te], ignore_index=True)
d = d[d["affected"].isin(["control", "no_diagnosis"]) & (d["eyes"].astype(str) == "0")].drop_duplicates(["subject", "eyes"])
t = pd.concat([pd.read_csv(F + "site_transfer_ready.csv"), pd.read_csv(F + "test_set_ready.csv")], ignore_index=True)
t = t[t["affected"].isin(["control", "no_diagnosis"])]
FEATS = [("delta_dB", "δ [dB]"), ("theta_dB", "θ [dB]"), ("alpha_dB", "α [dB]"), ("beta_dB", "β [dB]"), ("gamma_dB", "γ [dB]"), ("PAF", "PAF [Hz]"),
         ("oneoverf", "1/f slope"), ("oneoverfintercept", "1/f intercept"), ("theta_beta_ratio_log", "log θ/β"), ("theta_alpha_ratio_log", "log θ/α"), ("fast_slow_ratio_log", "log fast/slow")]
def wb(x, f):
    c = [k for k in x.columns if k.endswith("_" + f) and "Lobe" in k]
    return x[c].mean(axis=1)
key = 'Real Name'; lab = 'Site Letter'
site_letter = dict(zip(LET[key], LET[lab]))
sites = sorted(d["site"].unique(), key=lambda s: str(site_letter.get(s, s)))
cols = plt.cm.tab10(np.linspace(0, 1, 10))
fig, axes = plt.subplots(3, 4, figsize=(20, 12.5))
for ax, (f, name) in zip(axes.flatten(), FEATS):
    y = wb(d, f)
    for i, s in enumerate(sites):
        m = d["site"] == s
        ax.scatter(d.loc[m, "age"], y[m], s=16, alpha=0.6, color=cols[i], linewidths=0, label=str(site_letter.get(s, s)), rasterized=True)
    ax.scatter(t["age"], wb(t, f), s=22, marker="x", color="black", alpha=0.45, linewidths=0.8, label="TDBRAIN (ext)", rasterized=True)
    ax.set_title(name, fontsize=16); ax.set_xlabel("Age (years)", fontsize=13); ax.tick_params(labelsize=12)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
h, l = axes[0, 0].get_legend_handles_labels()
ax = axes.flatten()[-1]; ax.axis("off"); ax.legend(h, l, loc="center", frameon=False, markerscale=2.5, fontsize=14, ncol=2, handletextpad=0.3, columnspacing=1.0)
fig.suptitle("Raw whole-brain features by age and site", fontsize=20)
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6, rect=[0, 0, 1, 0.96])
os.makedirs(A.out, exist_ok=True)
out = os.path.join(A.out, "Figure_S1.png")
fig.savefig(out, dpi=600, bbox_inches="tight"); fig.savefig(out.replace(".png", ".pdf"), dpi=600, bbox_inches="tight"); print("saved", out, len(d), "reference EC rows", sites)
