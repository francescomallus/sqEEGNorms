"""Figure 3: group comparison of the normative z-scores and classification.

  A  Whole-brain z-scores of the periodic and ratio features, by group (boxes: quartiles, whiskers 1.5 IQR, stars: FDR-corrected
     Mann-Whitney tests against the reference).
  B  The same for the two aperiodic features.
  C  ROC curves of the LDA classifier, each group against the reference: normative z-scores (solid) and raw features with an
     age-matched reference (dashed); AUCs and permutation significance in the key.
  D  Balanced accuracy of the same classifiers (cross-validated predictions, equal-prior threshold).


Group colors follow Fig. 1, feature colors follow Fig. 2 (lightened 20%). The FDR family of the binary classifier tests is the nine binary comparisons.

Inputs
  --zs     all_diags_zscores_allrows.csv           (diagnoses_zscore_table.py)
  --stats  statistical_results.csv                 (group_comparison.py)
  --acls   Supplementary_Table_AllClassifiers.csv  (supplementary_classifiers.py)
  --roc    roc_binary_cv.json                      (export_roc.py: z-score ROC, AUC, balanced accuracy)
  --raw    directory with res_0..5.json and raw_agematched_classifiers.csv (raw_agematched_classifiers.py)
Outputs (--out)  Figure_3.pdf, Figure_3.png (300 dpi), trimmed with ../fig_trim.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as _fm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
from statsmodels.stats.multitest import multipletests

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--zs", required=True)
ap.add_argument("--stats", required=True)
ap.add_argument("--acls", required=True)
ap.add_argument("--roc", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "figures"))
ap.add_argument("--font_dir", default=None, help="directory with Arial.ttf and Arial_Bold.ttf (optional; Arial is looked up on the system otherwise)")
A = ap.parse_args()
cands = ["/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
if A.font_dir: cands = [str(Path(A.font_dir) / "Arial.ttf"), str(Path(A.font_dir) / "Arial_Bold.ttf")] + cands
for _p in cands:
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = "#3a3a3a"
GR = [("adhd", "ADHD", "#D9776A"), ("asd", "ASD", "#EBB1A6"), ("alzheimer", "Alzheimer's", "#4C9A9A"),
      ("frontotemporaldementia", "FTD", "#9CCBC8"), ("anxiety", "Anxiety", "#7B6BB0"), ("ptsd", "PTSD", "#B9AFD9")]
GRP = [("reference", "Reference", "#9AA3B2")] + GR
KEY = {"adhd": "ADHD", "asd": "ASD", "alzheimer": "Alzheimer", "frontotemporaldementia": "FTD", "anxiety": "Anxiety", "ptsd": "PTSD"}
FT = [("delta_db", "δ"), ("theta_db", "θ"), ("alpha_db", "α"), ("beta_db", "β"), ("gamma_db", "γ"), ("paf", "PAF"),
      ("oneoverf", "1/fs"), ("oneoverfintercept", "1/fi"), ("theta_beta_ratio_log", "θ/β"), ("theta_alpha_ratio_log", "θ/α"),
      ("fast_slow_ratio_log", "f/s")]
PER = [("paf", "PAF"), ("delta_db", "δ"), ("theta_db", "θ"), ("alpha_db", "α"), ("beta_db", "β"), ("gamma_db", "γ"),
       ("theta_beta_ratio_log", "θ/β"), ("theta_alpha_ratio_log", "θ/α"), ("fast_slow_ratio_log", "f/s")]
APE = [("oneoverf", "1/f$_s$"), ("oneoverfintercept", "1/f$_i$")]
FTC = {"delta_db": "#8CC9E8", "theta_db": "#5AAED6", "alpha_db": "#2A8BBF", "beta_db": "#1558A0", "gamma_db": "#0B2A66",
       "paf": "#9A6AF5", "oneoverf": "#9CC24A", "oneoverfintercept": "#4F8A2B", "theta_beta_ratio_log": "#FDAE6B",
       "theta_alpha_ratio_log": "#EC5C13", "fast_slow_ratio_log": "#B5470F"}
def soft(c, f=0.2):
    r, g, b = to_rgb(c); return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)
def dark(c, f=0.62):
    r, g, b = to_rgb(c); return (r * f, g * f, b * f)
FTC = {k: soft(c) for k, c in FTC.items()}
def stars(q): return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else ""

# ---- data ----
z = pd.read_csv(A.zs, usecols=["subject", "diagnosis", "feature", "z"])
CACHE = z.groupby(["diagnosis", "feature", "subject"], as_index=False).z.mean().rename(columns={"z": "z_avg"})
st = pd.read_csv(A.stats); st = st[st.comparison_type == "vs_reference"]
Q = np.array([[st[(st.group1 == KEY[g]) & (st.feature == f)].q.iloc[0] for f, _ in FT] for g, _, _ in GR])
acls = pd.read_csv(A.acls); b = acls[acls.type == "binary"].copy()
b["q"] = multipletests(b.perm_pvalue.astype(float), method="fdr_bh")[1]
b = b.set_index("comparison")
AUC = [float(b.loc[f"{KEY[g]} vs Ref"].AUC) for g, _, _ in GR]; QA = [float(b.loc[f"{KEY[g]} vs Ref"].q) for g, _, _ in GR]
ROCZ = {k.split(" vs ")[0]: v for k, v in json.load(open(A.roc)).items() if k.endswith("vs Reference")}
NMS = ["ADHD", "ASD", "Alzheimer", "FTD", "Anxiety", "PTSD"]
ROCR = {}
for i in range(6):
    d = json.load(open(Path(A.raw) / f"res_{i}.json")); ROCR[d["group"]] = d
RAW = [ROCR[n]["auc"] for n in NMS]; RAWQ = pd.read_csv(Path(A.raw) / "raw_agematched_classifiers.csv").iloc[:6].p_FDR.values
BAZ = [ROCZ[n]["ba"] for n in NMS]; BAR = [ROCR[n]["ba"] for n in NMS]
def bx(g, f):
    zz = CACHE[(CACHE.diagnosis == g) & (CACHE.feature == f)].z_avg.dropna().values
    q1, m, q3 = np.percentile(zz, [25, 50, 75]); i = q3 - q1
    return q1, m, q3, zz[zz >= q1 - 1.5 * i].min(), zz[zz <= q3 + 1.5 * i].max()
FW,FH=16.0,14.35
fig=plt.figure(figsize=(FW,FH))
def rect(x,top,w,h):return [x/FW,1-(top+h)/FH,w/FW,h/FH]
def header(x,top,letter,title):
    fig.text(x/FW,1-top/FH,letter.lower(),fontsize=18,color=S,va="top",fontweight="bold")
    fig.text((x+0.38)/FW,1-(top+0.015)/FH,title,fontsize=15.8,color=S,va="top")
def despine(ax):
    for sp in("top","right"):ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=15,colors=S,length=3)
# ---- row 1: A (periodic and ratio features) and B (aperiodic) ----
R1=0.1;LEGT=0.56;PT1=1.05;PH=6.0
XA,WA=1.0,10.3;XB,WB=12.0,3.7
header(0.3,R1,"A","Periodic and ratio features: z-score by group")
header(XB-0.7,R1,"B","Aperiodic features: z-score by group")
YL=(-5.0,6.0)
def boxes(ax,feats,pitch_w,bp=0.135):
    nf=len(feats);ng=len(GRP)
    for gi,(g,d,c) in enumerate(GRP):
        for fi,(f,_) in enumerate(feats):
            q1,m,q3,lo,hi=bx(g,f);x=gi+(fi-(nf-1)/2)*bp*ng/pitch_w;hw=0.4*bp*ng/pitch_w
            ax.plot([x,x],[lo,q1],color="#666",lw=0.8,zorder=1);ax.plot([x,x],[q3,hi],color="#666",lw=0.8,zorder=1)
            ax.add_patch(Rectangle((x-hw,q1),2*hw,q3-q1,fc=FTC[f],ec="#444",lw=0.7,zorder=2));ax.plot([x-hw,x+hw],[m,m],color="#222",lw=1,zorder=3)
            if g!="reference":
                k=[j for j,(gg,_,_) in enumerate(GR) if gg==g][0];j=[ff for ff,_ in FT].index(f);st=stars(Q[k,j])
                if st:ax.plot([x]*len(st),[min(hi,5.0)+0.3+0.19*n for n in range(len(st))],ls="none",marker=(6,2,0),ms=4.8,mew=0.55,color="#777",clip_on=False,zorder=4)
    ax.axhspan(-2,2,color="#F6F6F6",zorder=0);ax.axhline(0,color="#888",lw=0.9,ls=(0,(4,3)),zorder=0);ax.set_xlim(-0.5,ng-0.5);ax.set_ylim(*YL);ax.set_xticks([]);despine(ax)
axa=fig.add_axes(rect(XA,PT1,WA,PH));boxes(axa,PER,WA);axa.set_ylabel("Z-score",fontsize=15,color=S)
axb=fig.add_axes(rect(XB,PT1,WB,PH));boxes(axb,APE,WB,bp=0.21)
for gi,(g,d,c) in enumerate(GRP):                     # brackets and names
    for ax,rot in((axa,0),(axb,35)):
        yb=YL[0]-0.45
        ax.plot([gi-0.42,gi-0.42,gi+0.42,gi+0.42],[yb+0.2,yb,yb,yb+0.2],color="#555",lw=1,clip_on=False)
        if rot==0:ax.text(gi,yb-0.3,d,ha="center",va="top",fontsize=15,color="black",clip_on=False)
        else:ax.text(gi+0.15,yb-0.3,d,ha="right",va="top",fontsize=15,color="black",rotation=35,rotation_mode="anchor",clip_on=False)
# within-category comparisons: a bracket under the group names joins the two groups, with the star of the smallest FDR q over the features
_w = pd.read_csv(A.stats); _w = _w[_w.comparison_type == "within_category"]
_inv = {v: k for k, v in KEY.items()}; _ix = {g: i for i, (g, _, _) in enumerate(GRP)}; _pf = [f for f, _ in PER]
for _r in _w.itertuples():      # a bracket inside panel A joins the two boxes of each feature that differs between the two groups of a category (p_FDR < 0.05), with its stars
    _s = stars(_r.q)
    if _s and _r.feature in _pf:
        _xs = [_ix[_inv[g]] + (_pf.index(_r.feature) - (len(_pf) - 1) / 2) * 0.135 * len(GRP) / WA for g in (_r.group1, _r.group2)]; _y = 5.55
        axa.plot([_xs[0], _xs[0], _xs[1], _xs[1]], [_y - 0.15, _y, _y, _y - 0.15], color="#555", lw=1, zorder=4)
        axa.plot([(_xs[0] + _xs[1]) / 2] * len(_s), [_y + 0.12 + 0.19 * n for n in range(len(_s))], ls="none", marker=(6, 2, 0), ms=4.8, mew=0.55, color="#777", zorder=4)
def featlegend(feats,cx):
    fl=[Rectangle((0,0),1,1,fc=FTC[f],ec="none") for f,_ in feats]
    fig.legend(fl,[n.replace("$_s$","s").replace("$_i$","i") for _,n in feats],loc="upper center",bbox_to_anchor=(cx/FW,1-LEGT/FH),ncol=len(feats),frameon=False,fontsize=15,handlelength=1.1,handleheight=1.0,columnspacing=0.9,handletextpad=0.35)
featlegend(PER,XA+WA/2);featlegend(APE,XB+WB/2)
# ---- row 2: C (ROC, legend inside the empty lower-right corner) and D (AUC bars) ----
R2=8.35;PT2=9.3;PH2=4.3;PHD=4.3
header(0.3,R2,"C","ROC against the reference");header(XB-0.7,R2,"D","Balanced accuracy")
XC,WC=1.55,5.2
axc=fig.add_axes(rect(XC,PT2,WC,PH2));axc.plot([0,1],[0,1],color="#bbb",lw=1,ls=":",zorder=0)
for i,(g,d,c) in enumerate(GR):
    axc.plot(ROCZ[NMS[i]]["fpr"],ROCZ[NMS[i]]["tpr"],color=c,lw=2.6,zorder=3,clip_on=False);axc.plot(ROCR[NMS[i]]["fpr"],ROCR[NMS[i]]["tpr"],color=dark(c,0.75),lw=1.8,ls=(0,(4,2)),zorder=2)
axc.set_xlim(0,1);axc.set_ylim(0,1.0);axc.set_xticks([0,0.5,1]);axc.set_yticks([0,0.5,1]);axc.set_xlabel("False positive rate",fontsize=15,color=S);axc.set_ylabel("True positive rate",fontsize=15,color=S);despine(axc)
# key between C and D: one row per group, solid = z-score, dashed = raw, AUCs
ov=fig.add_axes([0,0,1,1]);ov.set_xlim(0,FW);ov.set_ylim(FH,0);ov.axis("off");ov.patch.set_alpha(0)
KX=XC+WC+0.45;KY=PT2+0.45
ov.text(KX+2.45,KY,"AUC z-score",fontsize=15,color=S,ha="right",va="center");ov.text(KX+3.55,KY,"AUC raw",fontsize=15,color=S,ha="right",va="center")
ov.plot([KX+1.55,KX+2.35],[KY+0.2,KY+0.2],color="#555",lw=2.0,solid_capstyle="butt");ov.plot([KX+2.78,KX+3.54],[KY+0.2,KY+0.2],color="#555",lw=2.0,ls=(0,(3,2)))
for i,(g,d,c) in enumerate(GR):
    y=KY+0.5+i*0.42
    ov.plot([KX+0.14],[y],marker="o",ms=12.5,color=c,mec="none",ls="none")
    ov.text(KX+0.4,y,d,fontsize=15,color="black",ha="left",va="center")
    ov.text(KX+2.2,y,f"{AUC[i]:.2f}",fontsize=15,color="black",ha="right",va="center");ov.text(KX+2.25,y-0.03,stars(QA[i]) or "ns",fontsize=14.5 if stars(QA[i]) else 14,color=S if stars(QA[i]) else "#999",ha="left",va="center")
    ov.text(KX+3.25,y,f"{RAW[i]:.2f}",fontsize=15,color="black",ha="right",va="center");ov.text(KX+3.3,y-0.03,stars(RAWQ[i]) or "ns",fontsize=14.5 if stars(RAWQ[i]) else 14,color=S if stars(RAWQ[i]) else "#999",ha="left",va="center")
XD,WD=XB,WB
axd=fig.add_axes(rect(XD,PT2,WD,PHD));axd.set_ylim(0.4,1.0);axd.set_xlim(-0.6,len(GR)-0.4)
for i,(g,d,c) in enumerate(GR):
    axd.bar(i-0.19,BAZ[i]-0.4,0.34,bottom=0.4,color=c,ec="none",zorder=2);axd.bar(i+0.19,BAR[i]-0.4,0.34,fc="white",ec=dark(c,0.75),hatch="////",lw=1.2,bottom=0.4,zorder=2)
    axd.text(i-0.19,BAZ[i]+0.012,f"{BAZ[i]*100:.0f}",ha="center",va="bottom",fontsize=15,color=S);axd.text(i+0.19,BAR[i]+0.012,f"{BAR[i]*100:.0f}",ha="center",va="bottom",fontsize=15,color=S)
axd.axhline(0.5,color="#777",lw=1,ls=(0,(4,3)),zorder=1);axd.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0]);axd.set_yticklabels(["50","60","70","80","90","100"]);axd.set_xticks(range(len(GR)));axd.set_xticklabels([d for _,d,_ in GR],fontsize=15,color="black",rotation=35,ha="right",rotation_mode="anchor")
axd.set_ylabel("Balanced accuracy (%)",fontsize=15,color=S);despine(axd)
hb=[Rectangle((0,0),1,1,fc="#888",ec="none"),Rectangle((0,0),1,1,fc="white",ec="#8a8a8a",lw=0,hatch="////")]
fig.legend(hb,["Z-score","Raw"],loc="center",bbox_to_anchor=((XD+WD/2)/FW,1-(R2+0.62)/FH),ncol=2,frameon=False,fontsize=15,handlelength=1.4,columnspacing=1.4)


pdf = OUT / "Figure_3.pdf"
fig.savefig(pdf, facecolor="white")
fig.savefig(OUT / "Figure_3.png", dpi=300, facecolor="white")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from fig_trim import trim_figure; trim_figure(OUT / "Figure_3")
print("AUC z", np.round(AUC, 3), "AUC raw", np.round(RAW, 3), "BA z", np.round(BAZ, 3), "BA raw", np.round(BAR, 3))
