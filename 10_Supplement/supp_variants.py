"""
Supplementary figure -- training variants
=================================================================================
  A-C  Eyes-closed-only models against the main models: held-out mean z, SD of z and R2 per model.
  D-F  Controls-only models against the main models, both scored on the held-out controls only (same metrics).
  G    Eyes-closed-only models: median whole-brain z and rank-biserial r of each cohort against the held-out reference (optional, --stats_ec).
  H    Controls-only models: the same, cohorts against the 185 held-out controls (--stats_controls).
One dot is one model (one feature in one region). All models are shown. Text sizes checked at 180 mm width (Nature: 5-7 pt, letters 8 pt).
Inputs (--main, --ec, --controls, --main_controls: all_evaluations_aggregated.csv of each model set, or the evaluation_results folder of a set)
Outputs (--out)  Figure_S_variants.png (300 dpi)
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
ap.add_argument("--main", default=T + "5_Z_scores_calculation/valmetrics/ALL_features_SHASH_evaluation_aggregated.csv")
ap.add_argument("--ec", default=T + "4_Training/models/VARIANTS_df654/ec/all_evaluations_aggregated.csv")
ap.add_argument("--main_ec", default=T + "4_Training/models/VARIANTS_df654/production_ec_heldout/evaluation_results")
ap.add_argument("--controls", default=T + "4_Training/models/VARIANTS_df654/controls_ctrlheldout/evaluation_results")
ap.add_argument("--main_controls", default=T + "4_Training/models/VARIANTS_df654/production_ctrlheldout/evaluation_results")
ap.add_argument("--stats_controls", default=T + "8_Transdiagnostic_PostHoc_analyses/ControlsOnly_Reference_20261118/controls_only_reference_stats.csv")
ap.add_argument("--stats_ec", default=T + "8_Transdiagnostic_PostHoc_analyses/ControlsOnly_Reference_20261118/ec_only_reference_stats.csv")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = "#3a3a3a"
def load(path):
    p = Path(path)
    if p.is_dir():
        a = pd.concat([pd.read_csv(f).assign(source_file=f.name) for f in sorted(p.glob("*_evaluation.csv"))], ignore_index=True)
    else:
        a = pd.read_csv(p)
    col = "Value" if "Value" in a.columns else [c for c in a.columns if c not in ("Metric", "Category", "source_file")][0]
    a["feature"] = a.source_file.str.replace("_SHASH_evaluation.csv", "", regex=False).str.replace("_evaluation.csv", "", regex=False)
    return a.pivot_table(index="feature", columns="Metric", values=col)
P, E, C, PC, PE = load(A.main), load(A.ec), load(A.controls), load(A.main_controls), load(A.main_ec)
FW, FH = 16.0, 10.15
fig = plt.figure(figsize=(FW, FH))
def rect(x, top, w, h): return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]
def despine(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=12.5, colors=S, length=3)
XS = [1.0, 4.7, 8.4]; PW, PH = 2.75, 3.15; TOPS = [0.85, 5.75]; HX, HW = 12.6, 3.2
def header(x, top, letter, title, fs=11.5):
    fig.text((x - 0.7) / FW, 1 - top / FH, letter, fontsize=18, color=S, va="top")
    fig.text(x / FW + 0.0, 1 - (top + 0.02) / FH, title, fontsize=fs, color=S, va="top")
def scat(ax, x, y, col, lab):
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna(); r = np.corrcoef(d.x, d.y)[0, 1]
    lo, hi = min(d.min()), max(d.max()); pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#888", lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.scatter(d.x, d.y, s=22, color=col, alpha=0.8, lw=0, zorder=2)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); despine(ax)
    ax.set_xlabel("Main model", fontsize=12.5, color=S)
    STATS.append((lab, round(r, 2), len(d), round(float(d.y.median()), 3), round(float(d.x.median()), 3)))
    return f"{lab}  (r = {r:.2f}, n = {len(d)} models)"
STATS = []
M = [("Z_Scores_Mean", "Mean z"), ("Z_Scores_SD", "SD of z"), ("R_Squared", "R²")]
FEATS = [("delta_dB", "\u03b4 [dB]"), ("theta_dB", "\u03b8 [dB]"), ("alpha_dB", "\u03b1 [dB]"), ("beta_dB", "\u03b2 [dB]"),
         ("gamma_dB", "\u03b3 [dB]"), ("PAF", "PAF"), ("oneoverf", "1/f slope"), ("oneoverfintercept", "1/f int."),
         ("theta_beta_ratio_log", "\u03b8/\u03b2"), ("theta_alpha_ratio_log", "\u03b8/\u03b1"), ("fast_slow_ratio_log", "Fast/Slow")]
GROUPS = [("Alzheimer", "Alzheimer", "#4C9A9A"), ("FTD", "FTD", "#9CCBC8"), ("ADHD", "ADHD", "#D9776A"), ("ASD", "ASD", "#EBB1A6"),
          ("Anxiety", "Anxiety", "#7B6BB0"), ("PTSD", "PTSD", "#B9AFD9")]
from matplotlib.colors import LinearSegmentedColormap
CM = LinearSegmentedColormap.from_list("bwg", ["#2A8BBF", "#FFFFFF", "#2F8F86"])
def heat(stats_path, row, letter, title):
    if not stats_path: return
    H = pd.read_csv(stats_path)
    def cell(g, f, c): return H[(H.group == g) & (H.feature == f)][c].iloc[0]
    R = np.array([[cell(g, f, "rank_biserial_r") for g, _, _ in GROUPS] for f, _ in FEATS])
    Q = np.array([[cell(g, f, "p_FDR") for g, _, _ in GROUPS] for f, _ in FEATS])
    header(HX, TOPS[row], letter, title)
    ax = fig.add_axes(rect(HX, TOPS[row] + 0.5, HW, PH))
    im = ax.imshow(R, cmap=CM, vmin=-0.7, vmax=0.7, aspect="auto")
    mn = lambda v: f"{v:+.2f}".replace("-", "\u2212")
    for i in range(len(FEATS)):
        for j in range(len(GROUPS)):
            st = "***" if Q[i, j] < 0.001 else "**" if Q[i, j] < 0.01 else "*" if Q[i, j] < 0.05 else ""
            c = "white" if abs(R[i, j]) > 0.42 else S
            if st: ax.text(j, i - 0.16, st, ha="center", va="center", fontsize=9.5, color=c)
            ax.text(j, i + 0.2, mn(R[i, j]), ha="center", va="center", fontsize=8.5, color=c)
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([lab for _, lab, _ in GROUPS], fontsize=10.5)
    for t, (_, _, c) in zip(ax.get_xticklabels(), GROUPS): t.set_color(c)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_yticks(range(len(FEATS))); ax.set_yticklabels([l for _, l in FEATS], fontsize=11, color=S); ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(GROUPS), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(FEATS), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    cax = fig.add_axes(rect(HX + 0.3, TOPS[row] + 0.5 + PH + 0.2, HW - 0.6, 0.08))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.7, 0, 0.7]); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10.5, colors=S, length=2); cb.set_label("Rank-biserial r", fontsize=11, color=S)
ROWS = [(E, PE, "#2A8BBF", "Eyes-closed-only model", "ABC", "Eyes-closed-only models against main models (389 held-out eyes-closed recordings)", A.stats_ec, "G", "Cohorts, held-out reference"),
        (C, PC, "#4C9A9A", "Controls-only model", "DEF", "Controls-only models against main models (185 held-out controls, 224 recordings)", A.stats_controls, "H", "Cohorts, 185 held-out controls")]
for row, (V, REF, col, name, letters, rtitle, sp, hl, ht) in enumerate(ROWS):
    fig.text(0.25 / FW, 1 - (TOPS[row] - 0.55) / FH, rtitle, fontsize=15, color=S, va="top")
    for k, (m, lab) in enumerate(M):
        ax = fig.add_axes(rect(XS[k], TOPS[row] + 0.5, PW, PH))
        t = scat(ax, REF[m], V[m], col, lab)
        ax.set_ylabel(name, fontsize=12.5, color=S); header(XS[k], TOPS[row], letters[k], t)
    im = heat(sp, row, hl, ht)
fig.savefig(OUT / "Figure_S_variants.png", dpi=300, facecolor="white")
print("variant stats (label, r, n, median variant, median main):", STATS)
print("figure %.1f x %.1f in -> 180 x %.0f mm; n models %d/%d" % (FW, FH, 180 * FH / FW, len(E), len(P)))
