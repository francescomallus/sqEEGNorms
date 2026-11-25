import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import sys, os, argparse
S = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S)
_ap = argparse.ArgumentParser(description="Supplementary Figs S9 and S10: female and male centile matrices of all 121 models")
_ap.add_argument("--grid_dir", required=True, help="Folder with model_grid_female.csv and model_grid_male.csv (written by supp_rc_S6_S7.py)")
_ap.add_argument("--out", default=str(SUPP_DIR))
_A = _ap.parse_args(); D = _A.grid_dir
from nat import *
from matplotlib import font_manager as _fm
from matplotlib.ticker import MaxNLocator
OUTD=_A.out; os.makedirs(OUTD,exist_ok=True)
FCOL={'delta_dB':'#8CC9E8','theta_dB':'#5AAED6','alpha_dB':'#2A8BBF','beta_dB':'#1558A0','gamma_dB':'#0B2A66','PAF':'#9A6AF5','oneoverf':'#9CC24A','oneoverfintercept':'#4F8A2B','theta_beta_ratio_log':'#FDAE6B','theta_alpha_ratio_log':'#EC5C13','fast_slow_ratio_log':'#B5470F'}
PW,PH,GX,GY=2.812,2.2,0.75,0.55; LM,RM,TM,BM=2.5,0.15,0.9,0.95
Wd=LM+11*PW+10*GX+RM; Hd=TM+11*PH+10*GY+BM; s=7.08/Wd; W,H=Wd*s,Hd*s
FT,FA,FTI=15.6*s,17*s,17.5*s
plt.rcParams.update({'axes.linewidth':0.8*s,'xtick.major.width':0.8*s,'ytick.major.width':0.8*s,'xtick.major.size':3*s,'ytick.major.size':3*s,'xtick.major.pad':3.5*s,'ytick.major.pad':3.5*s})
for sex,name,out in (('female','Female','Figure_S9'),('male','Male','Figure_S10')):
    g=pd.read_csv(f"{D}/model_grid_{sex}.csv"); g=g[g.eyes==0]
    ylim={}
    for f in FE:
        q=g[(g.feature==f)&(g.age<=78)]; lo,hi=q['centile_2.5'].quantile(.01),q['centile_97.5'].quantile(.99); pad=.04*(hi-lo); ylim[f]=(lo-pad,hi+pad)
    fig=plt.figure(figsize=(W,H),facecolor='white')
    for i,r in enumerate(REG):
        for j,f in enumerate(FE):
            x0=(LM+j*(PW+GX))/Wd; y0=1-(TM+i*(PH+GY)+PH)/Hd
            ax=fig.add_axes([x0,y0,PW/Wd,PH/Hd]); q=g[(g.region==r)&(g.feature==f)].sort_values('age'); c=FCOL[f]
            ax.axvspan(78,90,color='#f0f0f0',lw=0,zorder=0)
            ax.fill_between(q.age,q['centile_2.5'],q['centile_97.5'],color=c,alpha=.18,lw=0)
            ax.fill_between(q.age,q['centile_10'],q['centile_90'],color=c,alpha=.28,lw=0)
            ax.fill_between(q.age,q['centile_25'],q['centile_75'],color=c,alpha=.45,lw=0)
            ax.plot(q.age,q['centile_50'],color='#222',lw=1.8*s)
            ax.set_xlim(1,90); ax.set_ylim(*ylim[f]); ax.yaxis.set_major_locator(MaxNLocator(5)); ax.set_xticks([20,40,60,80]); ax.set_xticks(range(10,91,10),minor=True); ax.tick_params(which="minor",length=2*s,width=0.8*s)
            ax.tick_params(axis='both',labelsize=FT)
            for sp in ('top','right'): ax.spines[sp].set_visible(False)
            if i<10: ax.tick_params(axis='x',labelbottom=False)
            else: ax.set_xlabel('Age (years)',fontsize=FA,labelpad=2*s)
            if i==0: ax.set_title(FD[f],fontsize=FTI,pad=6*s)
            if j==0: fig.text((LM-0.7)/Wd,y0+PH/Hd/2,REGD[r],fontsize=FA,ha='right',va='center')
    fig.suptitle(f'{name} centile trajectories of all feature-region models (eyes closed)',fontsize=19*s,y=1-0.08/Hd,va='top')
    if sex=='female': print('panel (in):',round(PW*s,3),'x',round(PH*s,3),'height/width',round(PH/PW,3),'| figure (mm):',round(W*25.4),'x',round(H*25.4),'| tick font (pt):',round(FT,2),'axis/title font (pt):',round(FA,2),round(FTI,2))
    fig.savefig(OUTD+f"/{out}.png",dpi=1000); fig.savefig(OUTD+f"/{out}.pdf"); plt.close(fig)
print("matrix2 done")
