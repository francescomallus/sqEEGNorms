"""
Supplementary figure -- non-ICA versus ICA preprocessing
========================================================
Held-out scores of each model fitted on data processed without (x) and with (y) independent component analysis, same held-out individuals.
  A-D  Mean z, SD of z, skewness and excess kurtosis of the held-out z-scores.
  E    Gaussianity of the held-out z-scores (Filliben correlation).
  F    Mean error (mean residual of the location).
  G,H  RMSE and R2 of the location.
Dashed: identity. Seven models excluded for non-convergence are removed. Text sizes checked at 180 mm width (Nature: 5-7 pt, letters 8 pt).
Inputs (--std, --ica: all_evaluations_aggregated.csv of the two model sets)   Outputs (--out)  Figure_S_ica.png (300 dpi)
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in (Path(__file__).resolve().parent / "fonts" / "Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists(): _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
T = ROOTDIR
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--std", default=T + "4_Training/models/PVC_formulaC/all_evaluations_aggregated.csv")
ap.add_argument("--ica", default=T + "4_Training/models/PVC_formulaC_ICA/all_evaluations_aggregated.csv")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = "#3a3a3a"; COL = "#2A8BBF"
EXCL = set()  # all 121 models
def load(path):
    a = pd.read_csv(path); col = [c for c in a.columns if c not in ("Metric", "Category", "source_file")][0]
    a["feature"] = a.source_file.str.replace("_evaluation.csv", "", regex=False)
    return a.pivot_table(index="feature", columns="Metric", values=col)
N, I = load(A.std), load(A.ica)
M = [("Z_Scores_Mean", "Mean z"), ("Z_Scores_SD", "SD of z"), ("Skewness", "Skewness"), ("Kurtosis", "Excess kurtosis"),
     ("Normality_Test_Statistic", "Gaussianity"), ("Mean_Error", "Mean error"), ("RMSE", "RMSE"), ("R_Squared", "R²")]
FW, FH = 16.0, 8.2
fig = plt.figure(figsize=(FW, FH))
def rect(x, top, w, h): return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]
def despine(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=12.5, colors=S, length=3)
def header(x, top, letter, title):
    fig.text((x - 0.95) / FW, 1 - top / FH, letter, fontsize=18, color=S, va="top")
    fig.text(x / FW, 1 - (top + 0.02) / FH, title, fontsize=14, color=S, va="top")
XS = [1.2, 5.1, 9.0, 12.9]; PW, PH = 2.9, 2.6; TOPS = [0.4, 4.1]; STATS = []
for k, (m, lab) in enumerate(M):
    row, c = divmod(k, 4)
    ax = fig.add_axes(rect(XS[c], TOPS[row] + 0.5, PW, PH))
    d = pd.concat([N[m], I[m]], axis=1, keys=["x", "y"]).dropna(); r = np.corrcoef(d.x, d.y)[0, 1]
    lo, hi = min(d.min()), max(d.max()); pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#888", lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.scatter(d.x, d.y, s=26, color=COL, alpha=0.8, lw=0, zorder=2)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); despine(ax)
    ax.set_xlabel("Non-ICA model", fontsize=12.5, color=S); ax.set_ylabel("ICA model", fontsize=12.5, color=S)
    header(XS[c], TOPS[row], "ABCDEFGH"[k], f"{lab}  (r = {r:.2f})")
    STATS.append((lab, round(r, 3), len(d), round(float(d.x.median()), 3), round(float(d.y.median()), 3)))
fig.savefig(OUT / "Figure_S_ica.png", dpi=300, facecolor="white")
print("ICA stats (label, r, n, median non-ICA, median ICA):", STATS)
print("figure %.1f x %.1f in -> 180 x %.0f mm" % (FW, FH, 180 * FH / FW))
