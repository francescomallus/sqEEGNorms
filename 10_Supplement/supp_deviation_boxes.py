"""
Supplementary Figure S15 -- deviation of each diagnostic group, by feature and region
====================================================================================
One panel per feature (11, 6 x 2 grid, legend in the twelfth cell). x axis: the 11 regions, grouped by lobe (frontal, temporal,
parietal, occipital; L left, M median, R right). In each region one box per diagnostic group (colors as Fig. 3): quartiles, median,
whiskers to 1.5 IQR, no outliers. z-scores are the normative scores against the held-out reference; the dotted lines mark z = +-2.
Each participant contributes one value per feature and region: the mean over its recordings (as in Fig. 3, which also averages over regions).

Input (--zs)   Diagnoses_stats_results/tables/all_diags_zscores_allrows.csv  (stage 8)
Output (--out) Figure_S15.png (4200 px wide), Figure_S15.pdf, Figure_S15_data.csv (box statistics per group x feature x region),
               Figure_S15_n.csv (participants per group and region)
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
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
for _p in (HERE / "fonts" / "Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--zs", default=ROOTDIR + "8_Transdiagnostic_PostHoc_analyses/Diagnoses_stats_results/tables/all_diags_zscores_allrows.csv")
ap.add_argument("--stats", default=ROOTDIR + "8_Transdiagnostic_PostHoc_analyses/Diagnoses_stats_results/tables/regional_deviation_summary.csv")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)

GR = [("adhd", "ADHD", "#D9776A"), ("asd", "ASD", "#EBB1A6"), ("alzheimer", "Alzheimer's", "#4C9A9A"),
      ("frontotemporaldementia", "FTD", "#9CCBC8"), ("anxiety", "Anxiety", "#7B6BB0"), ("ptsd", "PTSD", "#B9AFD9")]
FEAT = [("paf", "PAF"), ("delta_db", "Delta power"), ("theta_db", "Theta power"), ("alpha_db", "Alpha power"), ("beta_db", "Beta power"),
        ("gamma_db", "Gamma power"), ("theta_beta_ratio_log", "Theta/beta ratio"), ("theta_alpha_ratio_log", "Theta/alpha ratio"),
        ("fast_slow_ratio_log", "Fast/slow ratio"), ("oneoverf", "1/f slope"), ("oneoverfintercept", "1/f intercept")]
LOBES = [("Frontal", ["LeftFrontalLobe", "MedianFrontalLobe", "RightFrontalLobe"]),
         ("Temporal", ["LeftTemporalLobe", "RightTemporalLobe"]),
         ("Parietal", ["LeftParietalLobe", "MedianParietalLobe", "RightParietalLobe"]),
         ("Occipital", ["LeftOccipitalLobe", "MedianOccipitalLobe", "RightOccipitalLobe"])]
REG = [r for _, rs in LOBES for r in rs]
S = "#3a3a3a"

z = pd.read_csv(A.zs, usecols=["subject", "diagnosis", "feature", "region", "z"])
z = z[z.diagnosis.isin([g for g, _, _ in GR])]
V = z.groupby(["diagnosis", "feature", "region", "subject"], as_index=False).z.mean()
print("participant-level values:", len(V))
Q = pd.read_csv(A.stats); Q["d"] = Q.diagnosis.str.lower().replace({"ftd": "frontotemporaldementia"})
QD = {(d, f, r): q for d, f, r, q in zip(Q.d, Q.feature_key, Q.region, Q.q)}     # FDR q of each group x feature x region test vs the reference
print("regional tests:", len(Q), "| q < 0.05:", int((Q.q < 0.05).sum()))

BW, GAP = 0.15, 0.30
CW = 6 * BW + GAP
fig, axes = plt.subplots(6, 2, figsize=(15, 14.1))
al = axes.ravel()
rows = []
for fi, (f, fname) in enumerate(FEAT):
    ax = al[fi]
    k0 = 0
    for k_, (_, rs) in enumerate(LOBES):
        idx = list(range(k0, k0 + len(rs))); k0 += len(rs)
        if k_ % 2 == 0:
            ax.axvspan(idx[0] * CW - GAP / 2, idx[-1] * CW + 5 * BW + BW / 2 + GAP / 2, color="#eef2f7", zorder=0)
    for yy in (2, -2):
        ax.axhline(yy, color="#bbbbbb", lw=0.5, ls=":", zorder=1)
    ax.axhline(0, color="grey", lw=0.6, ls="--", zorder=1)
    stats, pos, cols, lo_all, hi_all, ginfo = [], [], [], [], [], []
    for ri, r in enumerate(REG):
        for gi, (g, gl, gc) in enumerate(GR):
            x = V[(V.diagnosis == g) & (V.feature == f) & (V.region == r)].z.dropna().values
            if len(x) < 3:
                continue
            q1, med, q3 = np.percentile(x, [25, 50, 75]); iqr = q3 - q1
            lo = x[x >= q1 - 1.5 * iqr].min(); hi = x[x <= q3 + 1.5 * iqr].max()
            stats.append(dict(med=med, q1=q1, q3=q3, whislo=lo, whishi=hi, fliers=[]))
            pos.append(ri * CW + gi * BW); cols.append(gc); lo_all.append(lo); hi_all.append(hi); ginfo.append((g, r))
            rows.append(dict(diagnosis=g, feature=f, region=r, n=len(x), q1=q1, median=med, q3=q3, whisker_low=lo, whisker_high=hi))
    bp = ax.bxp(stats, positions=pos, widths=BW * 0.92, patch_artist=True, showfliers=False, manage_ticks=False,
                medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.4, color="#444444"),
                capprops=dict(lw=0), boxprops=dict(lw=0.3, edgecolor="#333333"))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c)
    ax.set_xticks([ri * CW + 2.5 * BW for ri in range(len(REG))])
    ax.set_xticklabels([r[0] for r in REG], fontsize=10)
    k0 = 0
    for lobe, rs in LOBES:
        idx = list(range(k0, k0 + len(rs))); k0 += len(rs)
        cx = np.mean([i * CW + 2.5 * BW for i in idx])
        ax.annotate(lobe, xy=(cx, 0), xycoords=("data", "axes fraction"), xytext=(0, -34), textcoords="offset points",
                    ha="center", fontsize=10, annotation_clip=False)
    ax.set_xlim(-0.2, len(REG) * CW - GAP + 0.1)
    ax.set_ylim(min(-3, np.floor(min(lo_all)) - 0.3), max(3, np.ceil(max(hi_all)) + 0.3))
    y0_, y1_ = ax.get_ylim(); rng_ = y1_ - y0_
    _st = []                                                   # significance stars stacked vertically above the whisker top of each box (as Fig. 3)
    for (g_, r_), x_, h_ in zip(ginfo, pos, hi_all):
        q_ = QD.get((g_, f, r_), np.nan); n_ = 3 if q_ < 0.001 else 2 if q_ < 0.01 else 1 if q_ < 0.05 else 0
        if n_: _st.append((x_, h_, n_))
    need_ = max([h_ + (0.025 + 0.05 * n_) * rng_ for _, h_, n_ in _st] + [y1_])
    ax.set_ylim(y0_, need_); rng2_ = need_ - y0_
    for x_, h_, n_ in _st:
        ax.text(x_, h_ + 0.012 * rng2_, "\n".join("*" * n_), ha="center", va="bottom", fontsize=9, color="#555555", linespacing=0.55, zorder=6)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.set_title(fname, fontsize=13, pad=4, loc="left", fontweight="bold", color=S)
    ax.tick_params(axis="y", labelsize=10); ax.tick_params(axis="x", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if fi % 2 == 0:
        ax.set_ylabel("Z-score", fontsize=11, color=S)
ax = al[11]; ax.axis("off")
ax.legend(handles=[Patch(color=c, label=l) for _, l, c in GR], loc="center", ncol=2, fontsize=13, frameon=False,
          title="Diagnostic group (left to right in each region)", title_fontsize=12)
fig.tight_layout(h_pad=2.0, w_pad=2.0)
fig.savefig(OUT / "Figure_S15.png", dpi=280)
fig.savefig(OUT / "Figure_S15.pdf")
D = pd.DataFrame(rows); D.to_csv(OUT / "Figure_S15_data.csv", index=False)
D.pivot_table(index="diagnosis", columns="region", values="n", aggfunc="max").to_csv(OUT / "Figure_S15_n.csv")
print("done", OUT.resolve(), "| boxes", len(D))
