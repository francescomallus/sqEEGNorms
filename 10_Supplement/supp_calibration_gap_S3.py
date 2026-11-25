"""Supplementary Fig. S3 -- calibration gap between training and held-out data.
A Training minus held-out mean z, B the same for the SD of z, C the same for R2; rows = 11 regions, columns = feature domain
(band powers, ratios, PAF, 1/f); each cell is the mean over the models of the domain; blank = no model.
Input   5_Z_scores_calculation/valmetrics/ALL_features_SHASH_evaluation_aggregated.csv (Value = held-out, Value_train = training), all 121 models
Outputs --out/Figure_S3.png (300 dpi, 14 x 7.2 in) and Figure_S3_gap_data.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in (Path(__file__).resolve().parent / "fonts" / "Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"):
    if Path(_p).exists(): _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
R = ROOTDIR
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(SUPP_DIR)); A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(R + "5_Z_scores_calculation/valmetrics/ALL_features_SHASH_evaluation_aggregated.csv")
d["feature"] = d["source_file"].str.replace("_SHASH_evaluation.csv", "", regex=False) if "source_file" in d.columns and "feature" not in d.columns else d["feature"]
d["Value"] = pd.to_numeric(d["Value"], errors="coerce"); d["Value_train"] = pd.to_numeric(d["Value_train"], errors="coerce"); d["gap"] = d["Value_train"] - d["Value"]
LOBES = ["LeftFrontalLobe", "RightFrontalLobe", "MedianFrontalLobe", "LeftParietalLobe", "RightParietalLobe", "MedianParietalLobe", "LeftTemporalLobe", "RightTemporalLobe", "LeftOccipitalLobe", "RightOccipitalLobe", "MedianOccipitalLobe"]
LAB = ["L. Frontal", "R. Frontal", "Med. Frontal", "L. Parietal", "R. Parietal", "Med. Parietal", "L. Temporal", "R. Temporal", "L. Occipital", "R. Occipital", "Med. Occipital"]
rx = re.compile("^(" + "|".join(LOBES) + ")_(.+)$")
def parse(f):
    m = rx.match(str(f)); lobe, x = m.group(1), m.group(2).lower()
    dom = "1/f" if "oneoverf" in x else "PAF" if "paf" in x else "Ratios" if x.endswith("_log") else "Band powers" if x.endswith("_db") else "Other"
    return lobe, dom
d[["Lobe", "Dom"]] = pd.DataFrame(d["feature"].map(parse).tolist(), index=d.index)
assert d.feature.nunique() == 121 and not (d.Dom == "Other").any(), (d.feature.nunique(), d.Dom.unique())
DOM = ["Band powers", "Ratios", "PAF", "1/f"]; PAN = [("Z_Scores_Mean", "Mean z"), ("Z_Scores_SD", "SD of z"), ("R_Squared", "R²")]
mats = {}; rows = []
for met, _ in PAN:
    s = d[d.Metric == met]; P = s.pivot_table(values="gap", index="Lobe", columns="Dom", aggfunc="mean").reindex(index=LOBES, columns=DOM); mats[met] = P
    for lb, l in zip(LOBES, LAB):
        for dm in DOM: rows.append({"metric": met, "region": lb, "domain": dm, "n_models": int(s[(s.Lobe == lb) & (s.Dom == dm)].feature.nunique()), "gap_training_minus_heldout": P.loc[lb, dm]})
pd.DataFrame(rows).to_csv(SUPP_DIR / "Figure_S3_gap_data.csv", index=False)
S = "#3a3a3a"; fig = plt.figure(figsize=(14, 7.2)); axs = [fig.add_axes([x, 0.22, 0.205, 0.56]) for x in (0.10, 0.395, 0.69)]; cax = fig.add_axes([0.925, 0.22, 0.012, 0.56])
fig.text(0.5, 0.99, "Calibration gap between training and held-out data", ha="center", va="top", fontsize=20, color=S)
for k, (ax, (met, ttl)) in enumerate(zip(axs, PAN)):
    M = mats[met].values; im = ax.imshow(np.ma.masked_invalid(M), cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(DOM, rotation=30, ha="right", fontsize=13, color=S); ax.set_yticks(range(11)); ax.set_yticklabels(LAB if k == 0 else [], fontsize=13, color=S)
    for i in range(11):
        for j in range(4):
            if np.isfinite(M[i, j]): ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=11, color="black")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.set_title(ttl, fontsize=17, color=S, pad=8); fig.text(ax.get_position().x0 - (0.09 if k == 0 else 0.02), 0.835, "ABC"[k], fontsize=22, color=S, va="bottom")
cb = fig.colorbar(im, cax=cax); cb.set_label("Training − held-out", fontsize=13, color=S, labelpad=8); cb.ax.tick_params(labelsize=12)
fig.savefig(OUT / "Figure_S3.png", dpi=300, facecolor="white"); print("saved", OUT / "Figure_S3.png")
for met, ttl in PAN:
    v = mats[met].stack(); print(ttl, "| largest gap", v.abs().idxmax(), round(float(v[v.abs().idxmax()]), 3), "| blank cells", int(mats[met].isna().sum().sum()))
