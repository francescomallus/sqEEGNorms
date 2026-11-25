import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import sys,os
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import argparse
_ap=argparse.ArgumentParser(description="Female-male and left-right agreement of the median trajectories (Lin's rc), Supplementary Figs S12 and S13")
_ap.add_argument('--grid',required=True,help='model_grid.csv from export_model_grid.py'); _ap.add_argument('--out',default=str(SUPP_DIR))
_A=_ap.parse_args(); GRID,OUT=_A.grid,_A.out; os.makedirs(OUT,exist_ok=True)
from supstyle import *
import pandas as pd,numpy as np
g=pd.read_csv(GRID); g[g.sex==0].drop(columns='sex').to_csv(OUT+'/model_grid_female.csv',index=False); g[g.sex==1].drop(columns='sex').to_csv(OUT+'/model_grid_male.csv',index=False)
import pandas as pd,numpy as np
D=OUT+"/"
EXCL=set()  # all 121 models
ST=[('All',1,78),('Childhood',1,12),('Adolescence',12,20),('Early adulthood',20,40),('Middle adulthood',40,65),('Old age',65,78)]
def ccc(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    mx,my=x.mean(),y.mean(); sx,sy=x.var(),y.var(); sxy=((x-mx)*(y-my)).mean()
    return 2*sxy/(sx+sy+(mx-my)**2)
def run(eyes):
    F=pd.read_csv(D+'model_grid_female.csv');M=pd.read_csv(D+'model_grid_male.csv')
    F=F[F.eyes==eyes];M=M[M.eyes==eyes]
    q={}
    for s,d in (('F',F),('M',M)):
        for (r,f),g in d.groupby(['region','feature']): q[(s,r,f)]=g.set_index('age').centile_50
    rows=[]
    for (s,r,f) in [k for k in q if k[0]=='F']:
        if f"{r}_{f}" in EXCL: continue
        for n,lo,hi in ST:
            a=q[('F',r,f)];b=q[('M',r,f)];i=a.index[(a.index>=lo)&(a.index<=hi)]
            rows.append(dict(kind='sex',region=r,lobe=r.replace('Left','').replace('Right','').replace('Median',''),feature=f,stage=n,rc=ccc(a[i].values,b[i].values)))
    for lobe in ['FrontalLobe','OccipitalLobe','ParietalLobe','TemporalLobe']:
        for f in set(k[2] for k in q):
            if f"LeftOccipitalLobe_{f}" in EXCL and False: pass
            if f"Left{lobe}_{f}" in EXCL or f"Right{lobe}_{f}" in EXCL: continue
            L=(q[('F',f'Left{lobe}',f)]+q[('M',f'Left{lobe}',f)])/2;R=(q[('F',f'Right{lobe}',f)]+q[('M',f'Right{lobe}',f)])/2
            for n,lo,hi in ST:
                i=L.index[(L.index>=lo)&(L.index<=hi)]
                rows.append(dict(kind='lat',region=lobe,lobe=lobe,feature=f,stage=n,rc=ccc(L[i].values,R[i].values)))
    return pd.DataFrame(rows)

run(0).to_csv(OUT+'/rc_eyes0.csv',index=False)
os.chdir(OUT)

import pandas as pd,numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex,LinearSegmentedColormap
def tc(v):
    c=colormaps['RdBu']((v+1)/2); return 'white' if .299*c[0]+.587*c[1]+.114*c[2]<.55 else '#222222'
r=pd.read_csv('rc_eyes0.csv'); FE8=FE[:8]
STG=['All','Childhood','Adolescence','Early adulthood','Middle adulthood','Old age']
STS=['All','Child.','Adol.','Early ad.','Mid ad.','Old age']
# S6
lat=r[r.kind=='lat']; LOB=['FrontalLobe','OccipitalLobe','ParietalLobe','TemporalLobe']; LD=['Frontal','Occipital','Parietal','Temporal']
fig,axs=plt.subplots(2,3,figsize=(15,9.6)); plt.subplots_adjust(wspace=0.12,hspace=0.32,right=0.9,top=0.91)
for ax,stg in zip(axs.flatten(),STG):
    M=lat[lat.stage==stg].pivot_table(index='feature',columns='lobe',values='rc').reindex(index=FE8,columns=LOB)
    im=ax.imshow(M.values,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
    for i in range(8):
        for j in range(4):
            v=M.values[i,j]
            if np.isfinite(v): ax.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=9.5,color=tc(v))
    ax.set_xticks(range(4)); ax.set_xticklabels(LD); ax.set_yticks(range(8)); ax.set_yticklabels([FD[f] for f in FE8] if stg in ('All','Early adulthood') else []); ax.set_title(stg); ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
cax=fig.add_axes([.92,.3,.015,.4]); cb=fig.colorbar(im,cax=cax); cb.set_label('Concordance $r_c$ (left vs right median trajectory)')
title(fig,'Left–right agreement of median trajectories by life stage',y=0.985); fig.savefig(OUT+'/Figure_S12.png',dpi=600,bbox_inches='tight'); fig.savefig(OUT+'/Figure_S12.pdf',bbox_inches='tight'); plt.close(fig)
# S7
sx=r[r.kind=='sex']
fig=plt.figure(figsize=(19,16.4)); gs=fig.add_gridspec(4,4,height_ratios=[1.05,1,1,1],wspace=0.2,hspace=0.45,right=0.9,top=0.94,bottom=0.05)
ax=fig.add_subplot(gs[0,:]); pv=sx[sx.stage=='All'].pivot_table(values='rc',index='feature',columns='region').reindex(index=FE8,columns=REG)
imA=ax.imshow(pv.values,cmap='RdBu',vmin=-1,vmax=1,aspect='auto'); ax.set_xticks(range(11)); ax.set_xticklabels([REGD[x] for x in REG],fontsize=13); ax.set_yticks(range(8)); ax.set_yticklabels([FD[f] for f in FE8],fontsize=13)
for i in range(8):
    for j in range(11):
        v=pv.values[i,j]
        if np.isfinite(v): ax.text(j,i,f"{v:.2f}",ha='center',va='center',fontsize=12,color=tc(v))
ax.set_title('All ages',fontsize=15); ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
letter(ax,'A',x=-0.06,fs=19); axA=ax
S5=STG[1:]; T5=STS[1:]
for k,reg in enumerate(REG):
    ax=fig.add_subplot(gs[1+k//4,k%4]); sub=sx[sx.region==reg]
    M=sub.pivot_table(values='rc',index='feature',columns='stage').reindex(index=FE8,columns=S5)
    im=ax.imshow(M.values,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
    for i in range(8):
        for j in range(5):
            x=M.values[i,j]
            if np.isfinite(x): ax.text(j,i,f"{x:.2f}",ha='center',va='center',fontsize=10.5,color=tc(x))
    ax.set_xticks(range(5)); ax.set_xticklabels(T5,rotation=45,ha='right',fontsize=11); ax.set_yticks(range(8)); ax.set_yticklabels([FD[f] for f in FE8] if k%4==0 else [],fontsize=12)
    ax.set_title(REGD[reg],fontsize=14); ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
    if k==0: letter(ax,'B',x=-0.3,fs=19)
cax=fig.add_axes([.92,.3,.015,.4]); cb=fig.colorbar(im,cax=cax); cb.set_label('Concordance $r_c$ (female vs male median trajectory)',fontsize=13)
p=axA.get_position(); caxA=fig.add_axes([.92,p.y0,.015,p.height]); cbA=fig.colorbar(imA,cax=caxA); cbA.set_label('Concordance $r_c$',fontsize=13)
title(fig,'Female–male agreement of median trajectories',y=0.985); fig.savefig(OUT+'/Figure_S13.png',dpi=600,bbox_inches='tight'); fig.savefig(OUT+'/Figure_S13.pdf',bbox_inches='tight'); plt.close(fig)
