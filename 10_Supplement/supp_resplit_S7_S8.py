import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from supstyle import *
from matplotlib.colors import LinearSegmentedColormap as _LS, Normalize as _N
from scipy.stats import spearmanr
EXCLUDED_SPLITS = {2}
OUT = str(SUPP_DIR) + "/"
R4 = ROOTDIR + "4_Training/"
import os; os.makedirs(OUT, exist_ok=True)
KEEP = [k for k in range(10) if k not in EXCLUDED_SPLITS]
d = pickle.load(open(R4 + "RESPLIT_STABILITY/analysis/fold_curves.pkl", "rb")); age = np.asarray(d["age_grid"]); C = d["curves"]
pl = pd.read_csv(R4 + "RESPLIT_STABILITY/analysis_ccc/fold_concordance_pairs_long.csv"); pl = pl[~pl.fold_i.isin(EXCLUDED_SPLITS) & ~pl.fold_j.isin(EXCLUDED_SPLITS)]
n_models = len(C); print("models", n_models, "splits kept", KEEP)
with plt.rc_context({'axes.titlesize':19,'axes.labelsize':16,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':15}):
    fig = plt.figure(figsize=(27,19)); gs4 = fig.add_gridspec(4,4,height_ratios=[1,1,1,0.85],wspace=0.24,hspace=0.5,left=0.07,right=0.985,top=0.945,bottom=0.055)
    A = [fig.add_subplot(gs4[k//4,k%4]) for k in range(11)]
    for ax, s_ in zip(A, FE):
        feats = [f"{r}_{s_}" for r in REG if f"{r}_{s_}" in C]
        for k in KEEP:
            ax.plot(age, np.mean([C[f][f'fold{k}'] for f in feats], 0), color='#3182bd', alpha=.5, lw=2.2)
        ax.plot(age, np.mean([C[f]['full'] for f in feats], 0), 'k--', lw=2.8, label='All data'); ax.set_title(FD[s_]); ax.set_xlabel('Age (years)')
    A[0].legend(loc='upper right')
    CMAPF = _LS.from_list("fig2",["#7A4FB5","#3F7FBF","#5AA9B8","#A8D17A","#EAF3C0"]); NORMF = _N(0.8,1.0)
    cc = pl[pl.item=='c0.5'].groupby('feature').ccc.median().rename('median_ccc').reset_index()
    P = cc.assign(r=cc.feature.apply(lambda f:split(f)[0]), f=cc.feature.apply(lambda f:split(f)[1])).pivot_table(index='r',columns='f',values='median_ccc').reindex(index=REG,columns=FE)
    ax = fig.add_subplot(gs4[2,3]); im = ax.imshow(P.values,cmap=CMAPF,norm=NORMF,aspect='auto')
    SHF=['δ','θ','α','β','γ','PAF','1/fs','1/fi','θ/β','θ/α','f/s']; SHR=['L. F.','R. F.','M. F.','L. P.','R. P.','M. P.','L. T.','R. T.','L. O.','R. O.','M. O.']
    ax.set_xticks(range(11)); ax.set_xticklabels(SHF,fontsize=14,rotation=90); ax.set_yticks(range(11)); ax.set_yticklabels(SHR,fontsize=14); ax.xaxis.tick_top()
    for i_ in range(11):
        for j_ in range(11):
            v = P.values[i_,j_]
            if np.isfinite(v):
                rgb = CMAPF(NORMF(v)); lum = .299*rgb[0]+.587*rgb[1]+.114*rgb[2]
                ax.text(j_,i_,(f"{v:.2f}".lstrip("0") if v<.995 else "1"),ha='center',va='center',fontsize=12,color='white' if lum<.55 else '#222')
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.tick_params(length=0); cb = fig.colorbar(im,ax=ax,shrink=1.0,pad=.025,fraction=.06); cb.ax.tick_params(labelsize=14); cb.set_label("Lin's CCC",fontsize=16)
    letter(ax,'B',x=-0.22,y=1.12,fs=24)
    tr = pd.read_csv(R4 + "train_test_files/cleaned/train_all_clean.csv", usecols=["subject","age"]).drop_duplicates('subject'); cnt,_ = np.histogram(tr['age'],bins=np.arange(0,92,1.0)); dens = np.convolve(cnt,np.ones(3)/3,mode='same')
    spread = np.mean([np.array([C[f][f'fold{k}'] for k in KEEP]).std(0)/np.ptp(C[f]['full'])*100 for f in C],0)
    dens_at = np.interp(age,np.arange(0.5,91.5,1.0)[:len(dens)],dens[:len(np.arange(0.5,91.5,1.0))]); m78 = (age>=1)&(age<=78)
    rho,_ = spearmanr(dens_at[m78],spread[m78]); xx,yy = dens_at[m78],spread[m78]
    nul = np.array([spearmanr(np.roll(xx,k),yy)[0] for k in range(10,len(xx)-10)]); pv = (np.sum(np.abs(nul)>=abs(rho))+1)/(len(nul)+1)
    ax = fig.add_subplot(gs4[3,:]); ax2 = ax.twinx(); ax2.fill_between(age,0,dens_at,color='#c9ccd3',lw=0); ax2.set_ylim(0,dens_at.max()*1.05); ax2.set_ylabel('Training individuals per year of age',fontsize=17); ax2.tick_params(labelsize=15); ax2.spines['top'].set_visible(False)
    ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_alpha(0); ax.axvspan(78,90,color='#f0f0f0',lw=0,zorder=0)
    ax.plot(age,spread,color='#6A4A98',lw=3); ax.set_ylim(0,spread.max()*1.1); ax.set_xlim(1,90); ax.set_xlabel('Age (years)'); ax.set_ylabel('Disagreement between re-splits\n(SD, % of the feature range)',fontsize=17)
    ax.set_title(f'Where the data are thin, the re-splits disagree more (mean over the {n_models} models)',fontsize=19)
    ax.text(0.30,0.93,f"Spearman ρ = {rho:.2f} (1 to 78 years; circular-shift permutation " + ("p < 0.001" if pv < 0.001 else f"p = {pv:.3f}") + ")",transform=ax.transAxes,fontsize=16)
    axC = ax; print('S7C rho',round(rho,3),'p',round(pv,4),'models',n_models,'splits',KEEP)
    LX = 0.012                                              # one x for the letters A and C, left of everything else
    for _ax, _l in ((A[0], 'A'), (axC, 'C')):
        _pos = _ax.get_position(); letter(_ax, _l, x=(LX - _pos.x0) / _pos.width, fs=24)
    title(fig,'Stability of the median trajectory across random re-splits',y=0.99); fig.savefig(OUT + "Figure_S7.png",dpi=300,bbox_inches='tight'); fig.savefig(OUT + "Figure_S7.pdf",bbox_inches='tight'); plt.close(fig)
ITEMS = list(dict.fromkeys(pl.item)); N = 10
def lab(it):
    if it=='mu': return 'μ'
    if it=='sigma': return 'σ'
    if it=='nu': return 'ν'
    v = float(it[1:])*100; s_ = f"{v:g}"; suf = {'1':'st','2':'nd','3':'rd'}.get(s_[-1],'th') if not s_.endswith(('11','12','13')) else 'th'
    return f"{s_}{suf} centile"
order = {k:i for i,k in enumerate(KEEP)}; Nk = len(KEEP)
fig,axes = plt.subplots(3,4,figsize=(9.6,6.9)); plt.subplots_adjust(wspace=0.12,hspace=0.32,right=0.985,top=0.915,left=0.05,bottom=0.18)
CMAP8 = _LS.from_list("fig2",["#7A4FB5","#3F7FBF","#5AA9B8","#A8D17A","#EAF3C0"]); NORM8 = _N(0.8,1.0)
for ax,it in zip(axes.flatten(),ITEMS):
    g = pl[pl.item==it].groupby(['fold_i','fold_j']).pearson.mean(); M = np.full((Nk,Nk),np.nan)
    for (i,j),v in g.items(): M[order[i],order[j]] = v
    M8 = M[:-1,1:]   # rows 1..Nk-1 against columns 2..Nk: the full upper triangle, without the empty row and column
    im = ax.imshow(M8,cmap=CMAP8,norm=NORM8)
    for i in range(Nk-1):
        for j in range(i,Nk-1): ax.text(j,i,f"{M8[i,j]:.2f}".lstrip('0'),ha='center',va='center',fontsize=6.8,color='white' if M8[i,j]<.87 else '#222')
    ax.set_xticks(range(Nk-1)); ax.set_yticks(range(Nk-1)); ax.set_xticklabels(range(2,Nk+1),fontsize=8.5); ax.set_yticklabels(range(1,Nk),fontsize=8.5); ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(lab(it),fontsize=11.5)
fig.supxlabel('Re-split',fontsize=11.5,y=0.12); fig.supylabel('Re-split',fontsize=11.5,x=0.012)
cax = fig.add_axes([.32,.085,.36,.022]); cb = fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[.8,.85,.9,.95,1.0]); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5,length=2); cb.set_label("Pearson $r_P$ (mean over models)",fontsize=10.5)
fig.suptitle('Agreement between random re-splits',fontsize=13,y=0.985); fig.savefig(OUT + "Figure_S8.png",dpi=300,bbox_inches='tight'); fig.savefig(OUT + "Figure_S8.pdf",bbox_inches='tight'); plt.close(fig)
print("done")
