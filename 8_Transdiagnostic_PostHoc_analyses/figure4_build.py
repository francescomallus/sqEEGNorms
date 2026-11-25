"""Figure 4: what site adaptation allows.
  A  External held-out controls scored by two routes: the adapted production models (x) and models trained with the
     site (y). One point per individual and model (density-colored), grey rings = standard normal at 1, 2, 3 SD.
  B  Median z-score of every model in the main and in the external held-out controls.
  C  SD of the z-scores of every model in the main and in the external held-out controls.
  D  Average z-score over the 11 features per individual, main and external held-out controls.
  E  ADHD at the main and at the external site: z-scores of the 11 features (boxes: quartiles, whiskers 1.5 IQR).
  F  AUC of the LDA on the 11 whole-brain z-scores for each group against an age-matched reference, with the main
     reference and with the main plus the external reference.

Inputs
  --zs   all_diags_zscores_allrows.csv                       (diagnoses_zscore_table.py)
  --tdb  folder with tdbrain_full_panel_zscores_*.csv         (tdbrain_panel.py)
  --vz   folder with the z-scores of the models trained with the external site (train_models.py variant, scored with zscores)
Outputs (--out)  Figure_4.pdf, Figure_4.png (300 dpi), trimmed with ../fig_trim.py
"""
import argparse,glob,os,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.colors import LinearSegmentedColormap,to_rgb
from matplotlib.patches import Rectangle,Ellipse
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--zs",required=True)
ap.add_argument("--tdb",required=True)
ap.add_argument("--vz",required=True)
ap.add_argument("--out",default=str(Path(__file__).resolve().parent.parent / "figures"))
ap.add_argument("--font_dir",default=None,help="directory with Arial.ttf and Arial_Bold.ttf (optional; Arial is looked up on the system otherwise)")
A=ap.parse_args();OUT=Path(A.out);OUT.mkdir(parents=True,exist_ok=True)
cands=["/usr/share/fonts/truetype/msttcorefonts/Arial.ttf","/System/Library/Fonts/Supplemental/Arial.ttf"]
if A.font_dir:cands=[str(Path(A.font_dir)/"Arial.ttf"),str(Path(A.font_dir)/"Arial_Bold.ttf")]+cands
for _p in cands:
    if Path(_p).exists():_fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"pdf.fonttype":42,"ps.fonttype":42})
S="#3a3a3a";GREY="#9AA3B2"
FT=[("delta_db","δ"),("theta_db","θ"),("alpha_db","α"),("beta_db","β"),("gamma_db","γ"),("paf","PAF"),("oneoverf","1/fs"),("oneoverfintercept","1/fi"),("theta_beta_ratio_log","θ/β"),("theta_alpha_ratio_log","θ/α"),("fast_slow_ratio_log","f/s")]
MAIN,EXT,ADHD_M,ADHD_E,AD,FTD="#2A8BBF","#E8890C","#D9776A","#5A2D0C","#4C9A9A","#9CCBC8"
DENS=LinearSegmentedColormap.from_list("fig2d",["#EAF3C0","#A8D17A","#5AA9B8","#3F7FBF","#7A4FB5"])
# ---- data ----
m=pd.read_csv(A.zs,usecols=["subject","age","diagnosis","feature","region","z"]);m["feature"]=m.feature.str.lower()
m=m[m.feature.isin([f for f,_ in FT])];m["model"]=(m.region+"_"+m.feature).str.lower()
M=m.groupby(["subject","diagnosis","feature"],as_index=False).agg(z=("z","mean"),age=("age","first"))
e=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(A.tdb+"/tdbrain_full_panel_zscores_*.csv"))]).dropna(subset=["z_score"])
e["z"]=e.z_score;e["model"]=e.feature.str.lower();e["feat"]=e.feature_type.str.lower()
eh=e[~e.is_calibration.astype(bool)]
E=eh.groupby(["subject","affected","feat"],as_index=False).agg(z=("z","mean"),age=("age","first"),ref=("is_reference","first")).rename(columns={"feat":"feature"})
mh=m[m.diagnosis=="reference"];xh=eh[eh.is_reference.astype(bool)]
ref=M[M.diagnosis=="reference"];xr=E[E.ref.astype(bool)];xa=E[E.affected=="adhd"];adhd=M[M.diagnosis=="adhd"];ad=M[M.diagnosis=="alzheimer"];ftd=M[M.diagnosis=="frontotemporaldementia"]
v=pd.concat([pd.read_csv(f) for f in glob.glob(A.vz+"/*.csv") if os.path.getsize(f)>10])
v=v[(v.set=="heldout")&v.site.str.contains("TDBRAIN")&v.affected.isin(["control","no_diagnosis"])].groupby(["subject","feature"],as_index=False).z.mean().rename(columns={"z":"zv"});v["model"]=v.feature.str.lower()
sc=eh[eh.is_reference.astype(bool)].merge(v[["subject","model","zv"]],on=["subject","model"]).dropna(subset=["z","zv"])
def wide(d):return d.pivot_table(index="subject",columns="feature",values="z")[[f for f,_ in FT]].dropna()
def cvauc(X,y,reps=10):
    au=[]
    for r in range(reps):
        o=np.zeros(len(y))
        for tr,te in StratifiedKFold(10,shuffle=True,random_state=r).split(X,y):
            s_=StandardScaler().fit(X[tr]);c=LDA(solver="lsqr",shrinkage="auto").fit(s_.transform(X[tr]),y[tr]);o[te]=c.decision_function(s_.transform(X[te]))
        au.append(roc_auc_score(y,o))
    return float(np.mean(au))
def sub1(d):return d.drop_duplicates("subject")[["subject","age"]].set_index("subject")
def match(a,b,seed=42):
    rng=np.random.RandomState(seed);a=a.assign(k=(a.age//2).astype(int));b=b.assign(k=(b.age//2).astype(int));ia=[];ib=[]
    for k in sorted(set(a.k)&set(b.k)):
        ga,gb=a[a.k==k],b[b.k==k];n=min(len(ga),len(gb));ia+=list(rng.choice(ga.index,n,replace=False));ib+=list(rng.choice(gb.index,n,replace=False))
    return a.loc[ia],b.loc[ib]
def run(grp,pool):
    Wg=wide(grp);Wp=wide(pool);g=sub1(grp).loc[Wg.index].reset_index();r=sub1(pool).loc[Wp.index].reset_index();ga,rb=match(g,r)
    X=np.vstack([Wg.loc[ga.subject].values,Wp.loc[rb.subject].values]);y=np.r_[np.ones(len(ga)),np.zeros(len(rb))].astype(int);return cvauc(X,y),len(ga)
# ---- figure ----
GREY="#9AA3B2";EXTC="#E8890C";ADHD_M="#D9776A";ADHD_E="#BF4A26"
FC={"delta_db":"#8CC9E8","theta_db":"#5AAED6","alpha_db":"#2A8BBF","beta_db":"#1558A0","gamma_db":"#0B2A66","paf":"#9A6AF5","oneoverf":"#9CC24A","oneoverfintercept":"#4F8A2B","theta_beta_ratio_log":"#FDAE6B","theta_alpha_ratio_log":"#EC5C13","fast_slow_ratio_log":"#B5470F"}
def soft(c,f=.2):
    r,g,b=to_rgb(c);return (r+(1-r)*f,g+(1-g)*f,b+(1-b)*f)
PER=["paf","delta_db","theta_db","alpha_db","beta_db","gamma_db","theta_beta_ratio_log","theta_alpha_ratio_log","fast_slow_ratio_log","oneoverf","oneoverfintercept"];NM=dict(FT)
_az=lambda d:d.pivot_table(index="subject",columns="feature",values="z")[PER].dropna().mean(axis=1).values;_mm=lambda d,f:d.groupby("model").z.agg(f)
_a,_b=_az(ref),_az(xr)
print("STAT A: r=%.3f | models %d | individuals %d | scores %d | SD transferred %.3f | SD site in training %.3f"%(np.corrcoef(sc.z,sc.zv)[0,1],sc.model.nunique(),sc.subject.nunique(),len(sc),sc.z.std(ddof=1),sc.zv.std(ddof=1)),flush=True)
print("STAT B/C: models %d | median of model medians main %.3f ext %.3f | median of model SDs main %.3f ext %.3f"%(mh.model.nunique(),_mm(mh,"median").median(),_mm(xh,"median").median(),_mm(mh,"std").median(),_mm(xh,"std").median()),flush=True)
print("STAT D: main n %d mean %.3f SD %.3f | ext n %d mean %.3f SD %.3f | KS p %.3f | MW p %.3f"%(len(_a),_a.mean(),_a.std(ddof=1),len(_b),_b.mean(),_b.std(ddof=1),stats.ks_2samp(_a,_b).pvalue,stats.mannwhitneyu(_a,_b).pvalue),flush=True)
print("STAT E: largest |median| ADHD main %.3f ext %.3f | n main %d ext %d"%(adhd.groupby("feature").z.median().abs().max(),xa.groupby("feature").z.median().abs().max(),adhd.subject.nunique(),xa.subject.nunique()),flush=True)
FW,FH=16.0,11.95;fig=plt.figure(figsize=(FW,FH))
def rect(x,top,w,h):return [x/FW,1-(top+h)/FH,w/FW,h/FH]
def hd(x,top,l,t):fig.text(x/FW,1-top/FH,l.lower(),fontsize=18,color=S,va="top",fontweight="bold");fig.text((x+0.42)/FW,1-(top+0.02)/FH,t,fontsize=15.8,color=S,va="top")
def dsp(ax):
    for s_ in("top","right"):ax.spines[s_].set_visible(False)
    ax.tick_params(labelsize=13,colors=S,length=3)
# A
hd(0.3,0.1,"A","ext. held-out controls scored two ways")
ax=fig.add_axes(rect(1.0,1.05,3.9,3.9));lim=4.2;x,y=sc.z.values,sc.zv.values
hb=ax.hexbin(x,y,gridsize=60,extent=(-lim,lim,-lim,lim),bins="log",cmap=DENS,mincnt=1,linewidths=0,zorder=2)
ax.plot([-lim,lim],[-lim,lim],color="#777",lw=1.1,ls=(0,(4,3)),zorder=4)
for k,ls in ((1,"-"),(2,"--"),(3,":")):ax.add_patch(Ellipse((0,0),2*k,2*k,fill=False,ec=GREY,lw=1.5,ls=ls,zorder=3))
ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal");ax.set_xlabel("Transferred ext. site",fontsize=15,color=S);ax.set_ylabel("Ext. Site in training",fontsize=15,color=S);dsp(ax)
cb=fig.add_axes(rect(1.75,0.61,2.4,.14));c=fig.colorbar(hb,cax=cb,orientation='horizontal');c.outline.set_visible(False)
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
_vm=int(c.mappable.norm.vmax);_tk=[1,10]+([_vm] if _vm>=20 else []);print("colorbar max count",_vm,"ticks",_tk,flush=True)
c.ax.xaxis.set_major_locator(FixedLocator(_tk));c.ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in _tk]));c.ax.xaxis.set_minor_locator(NullLocator());c.ax.tick_params(labelsize=13,colors=S,length=3,pad=2)
fig.text(2.95/FW,1-0.45/FH,"z-score density",fontsize=13,color=S,ha="center",va="center")
# B, C : per-model scatters (median z, SD of z)
mdl=lambda d,fn:d.groupby("model").z.agg(fn)
def pm(fn):
    t=pd.concat([mdl(mh,fn),mdl(xh,fn)],axis=1,keys=["m","x"]).dropna();t["f"]=[i.split("_",1)[1] for i in t.index];return t
for x0,fn,tt,lab,lo,hi,l_ in ((6.0,"median","Median z per model","B",-.5,.5,0),(11.4,"std","SD of z per model","C",.86,1.14,1)):
    hd(x0-0.7,0.1,lab,tt);t=pm(fn);ax=fig.add_axes(rect(x0,1.05,4.3,3.9))
    ax.plot([lo,hi],[lo,hi],color="#777",lw=1.1,ls=(0,(4,3)),zorder=0);ax.axvline(l_,color="#d0d0d0",lw=.9,zorder=0);ax.axhline(l_,color="#d0d0d0",lw=.9,zorder=0)
    for f in PER:
        g=t[t.f==f];ax.scatter(g.m,g.x,s=62,color=soft(FC[f]),lw=0,zorder=3)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_xlabel("Main held-out",fontsize=15,color=S);ax.set_ylabel("ext. held-out",fontsize=15,color=S);dsp(ax)
fig.legend([Rectangle((0,0),1,1,fc=soft(FC[f]),ec="none") for f in PER],[NM[f] for f in PER],loc="center",bbox_to_anchor=(10.85/FW,1-0.68/FH),ncol=11,frameon=False,fontsize=13,handlelength=1.1,columnspacing=1.0,handletextpad=.35)
# D: average z per person
def avgz(d):
    return d.pivot_table(index="subject",columns="feature",values="z")[PER].dropna().mean(axis=1).values
def hist2(ax,aa,bb,ca,cb_,la,lb):
    bins=np.linspace(-1.6,1.6,33);xs=np.linspace(-1.6,1.6,300)
    for v,c_,l_ in ((aa,ca,la),(bb,cb_,lb)):
        ax.hist(v,bins=bins,density=True,color=c_,alpha=.55,lw=0,label=l_);mu,sd=stats.norm.fit(v);ax.plot(xs,stats.norm.pdf(xs,mu,sd),color=c_,lw=2.4)
    ax.axvline(0,color="#888",lw=.9,ls=(0,(4,3)));ax.set_xlim(-1.6,1.6);ax.set_xlabel("Average z-score over the 11 features",fontsize=15,color=S);ax.set_ylabel("Density",fontsize=15,color=S);dsp(ax)
    ks=stats.ks_2samp(aa,bb).pvalue;mw=stats.mannwhitneyu(aa,bb).pvalue
    fig.legend([Rectangle((0,0),1,1,fc=ca,alpha=.55,ec="none"),Rectangle((0,0),1,1,fc=cb_,alpha=.55,ec="none")],[la,lb],loc="center",bbox_to_anchor=(2.95/FW,1-6.38/FH),ncol=2,frameon=False,fontsize=13,handlelength=1.1,columnspacing=1.4)
hd(0.3,5.8,"D","Held-out controls: main and ext.");ax=fig.add_axes(rect(1.0,6.75,3.9,4.3));hist2(ax,avgz(ref),avgz(xr),GREY,EXTC,"Main held-out","ext. held-out")
# E: ADHD vs ext ADHD, horizontal paired boxplots
hd(5.3,5.8,"E","ADHD at the main site and at the ext. site");ax=fig.add_axes(rect(6.0,6.75,4.3,4.3));ax.axhspan(-2,2,color="#F6F6F6",zorder=0)
for gi,(nm,d) in enumerate((("ADHD",adhd),("ext. ADHD",xa))):
    for fi,f in enumerate(PER):
        z=d[d.feature==f].z.dropna().values;q1,md,q3=np.percentile(z,[25,50,75]);i=q3-q1;lo_=z[z>=q1-1.5*i].min();hi_=z[z<=q3+1.5*i].max();xx=gi+(fi-5)*.0833;hw=.0335
        ax.plot([xx,xx],[lo_,hi_],color="#666",lw=.8,zorder=1);ax.add_patch(Rectangle((xx-hw,q1),2*hw,q3-q1,fc=soft(FC[f]),ec="#444",lw=.7,zorder=2));ax.plot([xx-hw,xx+hw],[md,md],color="#222",lw=1,zorder=3)
ax.axhline(0,color="#888",lw=.9,ls=(0,(4,3)),zorder=1);ax.set_xlim(-.5,1.5);ax.set_ylim(-3,3);ax.set_xticks([]);ax.set_ylabel("Z-score",fontsize=15,color=S);dsp(ax)
for gi,nm in enumerate(("ADHD","ext. ADHD")):
    yb=-3.35;ax.plot([gi-.42,gi-.42,gi+.42,gi+.42],[yb+.15,yb,yb,yb+.15],color="#555",lw=1,clip_on=False);ax.text(gi,yb-.2,nm,ha="center",va="top",fontsize=15,color="black",clip_on=False)
fig.legend([Rectangle((0,0),1,1,fc=soft(FC[f]),ec="none") for f in PER],[NM[f] for f in PER],loc="center",bbox_to_anchor=(8.15/FW,1-6.38/FH),ncol=6,frameon=False,fontsize=13,handlelength=1.0,columnspacing=.8,handletextpad=.3,labelspacing=.25)
# F: effect of the ext. reference on classification (open: main reference, filled: main + ext. reference)
hd(10.7,5.8,"F","Classification with ext. reference data")
pool=pd.concat([ref[["subject","age","feature","z"]],xr[["subject","age","feature","z"]]])
GR6=(("ADHD",adhd,"#D9776A"),("ASD",M[M.diagnosis=="asd"],"#EBB1A6"),("Alzheimer's",ad,"#4C9A9A"),("FTD",ftd,"#9CCBC8"),("Anxiety",M[M.diagnosis=="anxiety"],"#7B6BB0"),("PTSD",M[M.diagnosis=="ptsd"],"#B9AFD9"))
from sklearn.model_selection import StratifiedGroupKFold
def cvg(grp,rf):
    Wg=wide(grp);Wr=wide(rf);X=np.vstack([Wg.values,Wr.values]);y=np.r_[np.ones(len(Wg)),np.zeros(len(Wr))].astype(int);gg=np.r_[Wg.index.values,Wr.index.values];yt,yp=[],[]
    for rep in range(10):
        for tr,te in StratifiedGroupKFold(10,shuffle=True,random_state=rep).split(X,y,groups=gg):
            if len(set(y[tr]))<2 or len(set(y[te]))<2:continue
            s_=StandardScaler().fit(X[tr]);c=LDA(solver="lsqr",shrinkage="auto").fit(s_.transform(X[tr]),y[tr]);p=c.predict_proba(s_.transform(X[te]))[:,1];yt.append(y[te]);yp.append(p)
    return roc_auc_score(np.concatenate(yt),np.concatenate(yp)),len(Wg)
res={n:(cvg(g,ref),cvg(g,pool)) for n,g,_ in GR6}
ax=fig.add_axes(rect(11.4,6.75,4.3,4.3));cols={n:c for n,_,c in GR6}
for yy,(n,(m_,p_)) in zip((5,4,3,2,1,0),res.items()):
    c_=cols[n];ax.annotate("",xy=(p_[0],yy),xytext=(m_[0],yy),arrowprops=dict(arrowstyle="-|>",color=c_,lw=2.4,shrinkA=6,shrinkB=6));ax.scatter(m_[0],yy,s=110,fc="white",ec=c_,lw=2.2,zorder=3);ax.scatter(p_[0],yy,s=110,color=c_,lw=0,zorder=3)
    ax.text(.995,yy+.28,f"{m_[0]:.2f} → {p_[0]:.2f}",ha="right",va="bottom",fontsize=13,color=S)
ax.axvline(.5,color="#777",lw=1,ls=(0,(4,3)),zorder=0);ax.set_xlim(.42,1.0);ax.set_ylim(-.6,5.6);ax.set_yticks([5,4,3,2,1,0]);ax.set_yticklabels(list(res),fontsize=15,color="black");ax.set_xticks([.5,.6,.7,.8,.9,1.0]);ax.set_xlabel("AUC",fontsize=15,color=S);dsp(ax)
ax.spines["bottom"].set_bounds(.42,1.0)
fig.legend([plt.Line2D([],[],marker="o",mfc="white",mec="#555",mew=2,color="none",ms=9),plt.Line2D([],[],marker="o",color="#555",ls="none",ms=9)],["main reference","main + ext. reference"],loc="center",bbox_to_anchor=(13.55/FW,1-6.38/FH),ncol=2,frameon=False,fontsize=13,columnspacing=1.0,handletextpad=.3)
print("F",{k:(round(v[0][0],2),round(v[1][0],2),v[0][1],v[1][1]) for k,v in res.items()})
pdf=OUT/"Figure_4.pdf";fig.savefig(pdf,facecolor="white");fig.savefig(OUT/"Figure_4.png",dpi=300,facecolor="white")
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));from fig_trim import trim_figure;trim_figure(OUT/"Figure_4")
