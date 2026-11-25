"""
Supplementary figure -- classifiers: multiclass and within-category ROC curves, and leave-one-feature-out importance
====================================================================================================================
  A  One-versus-rest multiclass LDA on the 11 normative z-scores (ROC curve per class, micro- and macro-average).
  B  Within-category binary classifiers (ADHD vs ASD, Alzheimer's disease vs FTD, anxiety vs PTSD): normative
     z-scores (solid) and raw features with an age-matched reference (dashed).
  C  Change in the cross-validated AUC when one feature is left out of the 11-feature LDA classifier (AUC points;
     positive: the feature helps), by group against the reference. Dots mark an uncorrected permutation p < 0.05;
     no cell survives Benjamini-Hochberg correction.
Text sizes are checked at 180 mm width (Nature: 5-7 pt, panel letters 8 pt).

Inputs (options override the default locations under SQEEGNORMS_ROOT)
  --lofo   8_Transdiagnostic_PostHoc_analyses/LOFO_Perm/lofo_permutation.csv
  --acls   Supplementary_Classifiers/Supplementary_Table_AllClassifiers.csv
  --rocdir Supplementary_Classifiers/roc_binary_cv.json and roc_multiclass.json
  --raw    Raw_AgeMatched/  (res_6..8.json: within-category raw-feature classifiers)
Outputs (--out)  Figure_S_Classifiers.pdf, Figure_S_Classifiers.png (300 dpi)
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import argparse
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from statsmodels.stats.multitest import multipletests

for _p in (Path(__file__).resolve().parent / "fonts" / "Arial.ttf",
           "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})
T = ROOTDIR + "8_Transdiagnostic_PostHoc_analyses/"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--lofo", default=T + "LOFO_Perm/lofo_permutation.csv")
ap.add_argument("--acls", default=T + "Supplementary_Classifiers/Supplementary_Table_AllClassifiers.csv")
ap.add_argument("--rocdir", default=T + "Supplementary_Classifiers")
ap.add_argument("--raw", default=T + "Raw_AgeMatched")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = "#3a3a3a"
GR = [("ADHD", "ADHD", "#D9776A"), ("ASD", "ASD", "#EBB1A6"), ("Alzheimer", "Alzheimer's", "#4C9A9A"),
      ("FTD", "FTD", "#9CCBC8"), ("Anxiety", "Anxiety", "#7B6BB0"), ("PTSD", "PTSD", "#B9AFD9")]
FT = [("paf", "PAF"), ("delta_db", "δ"), ("theta_db", "θ"), ("alpha_db", "α"), ("beta_db", "β"), ("gamma_db", "γ"),
      ("theta_beta_ratio_log", "θ/β"), ("theta_alpha_ratio_log", "θ/α"), ("fast_slow_ratio_log", "f/s"),
      ("oneoverf", "1/fs"), ("oneoverfintercept", "1/fi")]
def stars(q): return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "ns"

lofo = pd.read_csv(A.lofo)
D = np.array([[lofo[(lofo.diagnosis == g) & (lofo.feature == f)].delta_auc.iloc[0] * 100 for f, _ in FT] for g, _, _ in GR])
P = np.array([[lofo[(lofo.diagnosis == g) & (lofo.feature == f)].p.iloc[0] for f, _ in FT] for g, _, _ in GR])
acls = pd.read_csv(A.acls)
mc = json.load(open(Path(A.rocdir) / "roc_multiclass.json")); bc = json.load(open(Path(A.rocdir) / "roc_binary_cv.json"))
mcs = acls[acls.type == "multiclass_OvR"].set_index("comparison")
raw = {json.load(open(Path(A.raw) / f"res_{i}.json"))["group"]: json.load(open(Path(A.raw) / f"res_{i}.json")) for i in (6, 7, 8)}
b = acls[acls.type == "binary"].copy(); b["q"] = multipletests(b.perm_pvalue.astype(float), method="fdr_bh")[1]; b = b.set_index("comparison")
rq = pd.read_csv(Path(A.raw) / "raw_agematched_classifiers.csv").set_index("group")
from matplotlib.lines import Line2D
FW, FH = 16.0, 10.6
LEGT = 0.5
fig = plt.figure(figsize=(FW, FH))
def rect(x, top, w, h): return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]
def header(x, top, letter, title):
    fig.text(x / FW, 1 - top / FH, letter, fontsize=18, color=S, va="top")
    fig.text((x + 0.42) / FW, 1 - (top + 0.02) / FH, title, fontsize=14, color=S, va="top")
def despine(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=12.5, colors=S, length=3)
def dark(c, f=0.75):
    from matplotlib.colors import to_rgb
    r, g, b_ = to_rgb(c); return (r * f, g * f, b_ * f)
def roc_axes(ax):
    ax.plot([0, 1], [0, 1], color="#bbb", lw=1, ls=":", zorder=0); ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); despine(ax)
    ax.set_xlabel("False positive rate", fontsize=12.5, color=S); ax.set_ylabel("True positive rate", fontsize=12.5, color=S)
header(0.3, 0.1, "A", "Multiclass one-versus-rest (z-scores)")
header(8.6, 0.1, "B", "Within-category classifiers")
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, FW); ov.set_ylim(FH, 0); ov.axis("off"); ov.patch.set_alpha(0)
# ---- A ----
GA = [("Reference", "Reference", "#9AA3B2")] + [(g, d, c) for g, d, c in GR]
AX, AT, AW, AH = 1.9, 1.0, 3.3, 3.6
ax = fig.add_axes(rect(AX, AT, AW, AH))
for key, lab, col in GA:
    ax.plot(mc[key]["fpr"], mc[key]["tpr"], color=col, lw=2.2, clip_on=False)
ax.plot(mc["micro-average"]["fpr"], mc["micro-average"]["tpr"], color="#444", lw=1.6, ls=(0, (4, 2)), clip_on=False)
ax.plot(mc["macro-average"]["fpr"], mc["macro-average"]["tpr"], color="#444", lw=1.6, ls=":", clip_on=False)
roc_axes(ax)
KX, KY = AX + AW + 0.4, AT + 0.35
ov.text(KX + 2.35, KY, "AUC", fontsize=12.5, color=S, ha="right", va="center")
for i, (k, l, c) in enumerate(GA + [("micro-average", "micro-average", "#444"), ("macro-average", "macro-average", "#444")]):
    y = KY + 0.45 + i * 0.36
    nm = k + " (OvR)" if k in dict((g, 0) for g, _, _ in GA) else k.capitalize() + " (OvR)"
    r_ = mcs.loc[nm]; sig = "" if str(r_.significance) in ("n.s.", "ns") else str(r_.significance)
    if i < len(GA): ov.plot([KX + 0.12], [y], marker="o", ms=9, color=c, mec="none", ls="none")
    else: ov.plot([KX, KX + 0.26], [y, y], color=c, lw=1.8, ls=(0, (4, 2)) if k.startswith("micro") else ":")
    ov.text(KX + 0.4, y, l, fontsize=12.5, color="black", ha="left", va="center")
    ov.text(KX + 2.35, y, f"{float(r_.AUC):.2f}", fontsize=12.5, color="black", ha="right", va="center")
    ov.text(KX + 2.4, y - 0.03, sig, fontsize=12.5, color=S, ha="left", va="center")
# ---- B ----
WB = [("ADHD vs ASD", "ADHD", "ADHD vs ASD", "#D9776A"), ("Alzheimer vs FTD", "Alzheimer", "Alzheimer's vs FTD", "#4C9A9A"), ("Anxiety vs PTSD", "Anxiety", "Anxiety vs PTSD", "#7B6BB0")]
BX0, BW0 = 9.3, 3.0
bx = fig.add_axes(rect(BX0, AT, BW0, AH))
for key, g, lab, col in WB:
    bx.plot(bc[key]["fpr"], bc[key]["tpr"], color=col, lw=2.4, clip_on=False)
    bx.plot(raw[g]["fpr"], raw[g]["tpr"], color=dark(col), lw=1.8, ls=(0, (4, 2)), clip_on=False)
roc_axes(bx)
KX2 = BX0 + BW0 + 0.3
ov.text(KX2 + 2.8, KY - 0.38, "AUC", fontsize=12.5, color=S, ha="center", va="center"); ov.text(KX2 + 2.45, KY, "z-score", fontsize=12.5, color=S, ha="right", va="center"); ov.text(KX2 + 3.15, KY, "raw", fontsize=12.5, color=S, ha="right", va="center")
ov.plot([KX2 + 1.65, KX2 + 2.45], [KY + 0.2, KY + 0.2], color="#555", lw=2.0, solid_capstyle="butt"); ov.plot([KX2 + 2.7, KX2 + 3.15], [KY + 0.2, KY + 0.2], color="#555", lw=2.0, ls=(0, (3, 2)))
for i, (k, g, lab, c) in enumerate(WB):
    y = KY + 0.6 + i * 0.5
    ov.plot([KX2 + 0.12], [y], marker="o", ms=9, color=c, mec="none", ls="none")
    ov.text(KX2 + 0.4, y, lab, fontsize=12.5, color="black", ha="left", va="center")
    ov.text(KX2 + 2.4, y, f"{float(b.loc[k].AUC):.2f}", fontsize=12.5, color="black", ha="right", va="center")
    ov.text(KX2 + 3.1, y, f"{raw[g]['auc']:.2f}", fontsize=12.5, color="black", ha="right", va="center")
# ---- C heatmap ----
header(0.3, 5.45, "C", "Leave-one-feature-out: change in AUC")
CM = LinearSegmentedColormap.from_list("lofo", ["#7B6BB0", "#D8D2EA", "#FFFFFF", "#CFE8E3", "#2F8F86"])
VR = 4.0
HX, HT, HW, HH = 1.9, 6.95, 13.4, 2.9
ax = fig.add_axes(rect(HX, HT, HW, HH))
GL = [("ADHD", "ADHD"), ("ASD", "ASD"), ("Alzheimer", "Alzheimer's"), ("FTD", "FTD"), ("Anxiety", "Anxiety"), ("PTSD", "PTSD")]
lofo = pd.read_csv(A.lofo)
D = np.array([[lofo[(lofo.diagnosis == g) & (lofo.feature == f)].delta_auc.iloc[0] * 100 for f, _ in FT] for g, _ in GL])
P = np.array([[lofo[(lofo.diagnosis == g) & (lofo.feature == f)].p.iloc[0] for f, _ in FT] for g, _ in GL])
im = ax.imshow(np.clip(D, -VR, VR), cmap=CM, norm=TwoSlopeNorm(0, -VR, VR), aspect="auto")
ax.set_xticks(range(len(FT))); ax.set_xticklabels([n for _, n in FT], fontsize=12.5, color="black")
ax.set_yticks(range(len(GL))); ax.set_yticklabels([n for _, n in GL], fontsize=12.5, color="black")
ax.xaxis.tick_top(); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        ax.text(j, i, f"{D[i, j]:.1f}%", ha="center", va="center", fontsize=12, color="#222" if abs(D[i, j]) < 3 else "white")
        if P[i, j] < 0.05: ax.plot(j + 0.34, i - 0.3, marker="o", ms=3.4, color="#222", ls="none")
ax.set_xticks(np.arange(-.5, len(FT), 1), minor=True); ax.set_yticks(np.arange(-.5, len(GL), 1), minor=True)
ax.grid(which="minor", color="white", lw=1.6); ax.tick_params(which="minor", length=0)
cb = fig.add_axes(rect(HX + HW / 2 - 2.0, HT + HH + 0.3, 4.0, 0.2))
c = fig.colorbar(im, cax=cb, orientation="horizontal"); c.outline.set_visible(False)
c.set_ticks([-4, -2, 0, 2, 4]); c.set_ticklabels(["−4%", "−2%", "0%", "2%", "4%"]); c.ax.tick_params(labelsize=12.5, colors=S, length=3)
c.set_label("Change in AUC when the feature is left out (percentage points)", fontsize=12.5, color=S)
fig.legend([Line2D([], [], marker="o", ms=4, color="#222", ls="none")], ["Uncorrected permutation p < 0.05 (no cell survives correction)"], loc="upper center", bbox_to_anchor=((HX + HW / 2) / FW, 1 - 6.05 / FH), frameon=False, fontsize=12.5, handletextpad=0.5)
pdf = OUT / "Figure_S_Classifiers.pdf"
fig.savefig(pdf, facecolor="white"); fig.savefig(OUT / "Figure_S_Classifiers.png", dpi=300, facecolor="white")
print("figure %.1f x %.1f in -> 180 x %.0f mm" % (FW, FH, 180 * FH / FW))
