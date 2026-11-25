"""
Supplementary Figure S2 -- calibration of the normative models (all 121 models)
=========================================================================================
A  Mean |z|, |SD of z - 1| and R2 by feature domain, training controls vs held-out controls.
B  Histograms over the 121 models of mean |z|, SD of z, R2 and RMSE (training vs held-out).
C  Mean z of each model in the training controls; D  the same in the held-out controls. One dot per model (feature x lobe), x = feature, colour = lobe (as Fig. 2); black line = mean over lobes; dashed line = 0.
Input (--val)  stage-5 ALL_features_SHASH_evaluation_aggregated.csv     Output (--out)  Figure_S2.png (+ S2_panels_AB.png, the panels A,B at 600 dpi)
Needs supstyle.py in the same folder; no model is excluded.
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mi
from matplotlib import colormaps, font_manager as _fm
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from supstyle import *
import supstyle; supstyle.EXCL.clear()
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--val", default=ROOTDIR + "5_Z_scores_calculation/valmetrics/ALL_features_SHASH_evaluation_aggregated.csv")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
a = load_eval(A.val); print(len(a), a.feature.nunique(), "models")
DOM = ['Band powers', 'Ratios', 'PAF', '1/f']; CT, CE = '#3182bd', '#1b9e77'
# S1
fig=plt.figure(figsize=(17,9.6)); gs=fig.add_gridspec(2,12,hspace=0.6,wspace=1.6); fig.subplots_adjust(top=0.91)
mets=[('Z_Scores_Mean','Mean |z|',lambda x:x.abs().mean()),('Z_Scores_SD','|SD of z − 1|',lambda x:(x-1).abs().mean()),('R_Squared','R²',lambda x:x.mean())]
for i,(m,t,ag) in enumerate(mets):
    ax=fig.add_subplot(gs[0,i*4:(i+1)*4]); sub=a[a.Metric==m]
    tr=[ag(sub[sub.domain==d].Value_train.dropna()) for d in DOM]; te=[ag(sub[sub.domain==d].Value.dropna()) for d in DOM]
    x=np.arange(4); w=.36; ax.bar(x-w/2,tr,w,color=CT,label='Training'); ax.bar(x+w/2,te,w,color=CE,label='Held-out')
    for xx,v in zip(list(x-w/2)+list(x+w/2),tr+te): ax.text(xx,v,f'{v:.3f}',ha='center',va='bottom',fontsize=8.5,color='#555')
    ax.set_xticks(x); ax.set_xticklabels(DOM,rotation=30,ha='right'); ax.set_title(t)
    if i==0: ax.legend(loc='upper left'); letter(ax,'A',x=-0.1)
for i,(m,t,tf) in enumerate([('Z_Scores_Mean','Mean |z|',np.abs),('Z_Scores_SD','SD of z',lambda v:v),('R_Squared','R²',lambda v:v),('RMSE','RMSE',lambda v:v)]):
    ax=fig.add_subplot(gs[1,i*3:(i+1)*3]); sub=a[a.Metric==m]; tr=tf(sub.Value_train.dropna().values); te=tf(sub.Value.dropna().values)
    bins=np.linspace(min(tr.min(),te.min()),max(tr.max(),te.max()),26)
    ax.hist(tr,bins,color=CT,alpha=.6,label='Training'); ax.hist(te,bins,color=CE,alpha=.6,label='Held-out')
    if m=='Z_Scores_SD': ax.axvline(1,color='#c0392b',ls='--',lw=1)
    if m=='Z_Scores_Mean': ax.axvline(0,color='#c0392b',ls='--',lw=1)
    ax.set_title(t); ax.set_xlabel('Value'); ax.set_ylabel('Models' if i==0 else '')
    if i==0: letter(ax,'B',x=-0.2)
title(fig,'Calibration of the normative models',y=0.985); fig.savefig(str(OUT/"S2_panels_AB.png"),dpi=600,bbox_inches='tight'); plt.close(fig)

a = mi.imread(str(OUT/'S2_panels_AB.png')); W = a.shape[1] / 600; H0 = a.shape[0] / 600; EX = 5.0; H = H0 + EX
S = "#262626"
REG = ["LeftFrontalLobe", "RightFrontalLobe", "MedianFrontalLobe", "LeftParietalLobe", "RightParietalLobe", "MedianParietalLobe", "LeftTemporalLobe", "RightTemporalLobe", "LeftOccipitalLobe", "RightOccipitalLobe", "MedianOccipitalLobe"]
REGD = {"LeftFrontalLobe": "L. Frontal", "RightFrontalLobe": "R. Frontal", "MedianFrontalLobe": "Med. Frontal", "LeftParietalLobe": "L. Parietal", "RightParietalLobe": "R. Parietal", "MedianParietalLobe": "Med. Parietal", "LeftTemporalLobe": "L. Temporal", "RightTemporalLobe": "R. Temporal", "LeftOccipitalLobe": "L. Occipital", "RightOccipitalLobe": "R. Occipital", "MedianOccipitalLobe": "Med. Occipital"}
FE = ["delta_dB", "theta_dB", "alpha_dB", "beta_dB", "gamma_dB", "PAF", "oneoverf", "oneoverfintercept", "theta_beta_ratio_log", "theta_alpha_ratio_log", "fast_slow_ratio_log"]
FL = ["δ", "θ", "α", "β", "γ", "PAF", "1/f slope", "1/f intercept", "θ/β", "θ/α", "f/s"]
COL = {r: to_hex(colormaps["PuBu"](v)) for r, v in zip(REG, np.linspace(0.35, 0.95, 11))}
d = pd.read_csv(A.val); d = d[d.Metric == "Z_Scores_Mean"]
fig = plt.figure(figsize=(W, H))
ai = fig.add_axes([0, EX / H, 1, H0 / H]); ai.imshow(a); ai.axis("off")
fig.legend([Line2D([], [], marker="o", ls="", color=COL[r], ms=7) for r in REG], [REGD[r] for r in REG], loc="center", bbox_to_anchor=(0.5, (EX - 0.78) / H), ncol=6, frameon=False, fontsize=11, columnspacing=1.5, handletextpad=0.3)
PW, PH, YL = 0.40, 3.0, 0.5
for k, (col, title, x0) in enumerate([("Value_train", "Mean z per model, training controls", 0.075), ("Value", "Mean z per model, held-out controls", 0.565)]):
    ax = fig.add_axes([x0, (EX - 1.3 - PH) / H, PW, PH / H]); vals = []
    for fi, f in enumerate(FE):
        for ri, r in enumerate(REG):
            row = d[d.feature == f"{r}_{f}"]
            if len(row) and np.isfinite(row[col].iloc[0]):
                ax.scatter(fi + (ri - 5) * 0.065, row[col].iloc[0], s=22, color=COL[r], alpha=0.9, lw=0, zorder=3)
        q = [d[d.feature == f"{r}_{f}"][col].iloc[0] for r in REG if len(d[d.feature == f"{r}_{f}"])]
        if q: ax.hlines(np.nanmean(q), fi - 0.42, fi + 0.42, color="#222", lw=1.8, zorder=4)
    ax.axhline(0, color="#222", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_ylim(-YL, YL); ax.set_xlim(-0.6, len(FE) - 0.4); ax.set_xticks(range(len(FE))); ax.set_xticklabels(FL, rotation=30, ha="right", fontsize=10)
    ax.tick_params(axis="y", labelsize=10); ax.set_ylabel("Mean z", fontsize=12)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.text(x0 + PW / 2, (EX - 0.15) / H, title, fontsize=15, ha="center", va="center")
    fig.text(x0 - 0.062, (EX - 0.15) / H, "CD"[k], fontsize=20, ha="left", va="center")
fig.savefig(OUT/'Figure_S2.png', dpi=300, facecolor="white"); print("saved", OUT/"Figure_S2.png")
