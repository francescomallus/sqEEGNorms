import numpy as np, pandas as pd, json, pickle
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import to_hex, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'Arial','font.weight':'normal','axes.titleweight':'normal','axes.labelweight':'normal','figure.titleweight':'normal',
 'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':7.5,'axes.labelsize':6.5,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':5.8,'legend.title_fontsize':6.3,'legend.frameon':False,
 'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2,'ytick.major.size':2,'lines.linewidth':1.0,'pdf.fonttype':42,'ps.fonttype':42})
W=7.2
def letter(ax,l,x=-0.1,y=1.04): ax.text(x,y,l,transform=ax.transAxes,fontsize=9,fontweight='normal',va='bottom',ha='right')
def title(fig,t,y=0.995): fig.suptitle(t,fontsize=8.5,fontweight='normal',y=y)
REG=["LeftFrontalLobe","RightFrontalLobe","MedianFrontalLobe","LeftParietalLobe","RightParietalLobe","MedianParietalLobe","LeftTemporalLobe","RightTemporalLobe","LeftOccipitalLobe","RightOccipitalLobe","MedianOccipitalLobe"]
REGD={"LeftFrontalLobe":"L. Frontal","RightFrontalLobe":"R. Frontal","MedianFrontalLobe":"Med. Frontal","LeftParietalLobe":"L. Parietal","RightParietalLobe":"R. Parietal","MedianParietalLobe":"Med. Parietal","LeftTemporalLobe":"L. Temporal","RightTemporalLobe":"R. Temporal","LeftOccipitalLobe":"L. Occipital","RightOccipitalLobe":"R. Occipital","MedianOccipitalLobe":"Med. Occipital"}
FE=['delta_dB','theta_dB','alpha_dB','beta_dB','gamma_dB','PAF','oneoverf','oneoverfintercept','theta_beta_ratio_log','theta_alpha_ratio_log','fast_slow_ratio_log']
FD={'delta_dB':'δ [dB]','theta_dB':'θ [dB]','alpha_dB':'α [dB]','beta_dB':'β [dB]','gamma_dB':'γ [dB]','PAF':'PAF [Hz]','oneoverf':'1/f slope','oneoverfintercept':'1/f intercept','theta_beta_ratio_log':'log θ/β','theta_alpha_ratio_log':'log θ/α','fast_slow_ratio_log':'log fast/slow'}
EXCL=set()  # all 121 models
def split(f):
    for r in REG:
        if f.startswith(r+'_'): return r,f[len(r)+1:]
def domain(s):
    if s=='PAF': return 'PAF'
    if s.startswith('oneoverf'): return '1/f'
    if 'ratio' in s: return 'Ratios'
    return 'Band powers'
def load_eval(path):
    a=pd.read_csv(path); a=a[~a.feature.isin(EXCL)].copy(); a[['region','feat']]=a.feature.apply(lambda f: pd.Series(split(f))); a['domain']=a.feat.apply(domain); return a
def save(fig,path): fig.savefig(path,dpi=600,bbox_inches='tight'); fig.savefig(path.replace('.png','.pdf'),bbox_inches='tight'); plt.close(fig)
cols={r:to_hex(colormaps["PuBu"](v)) for r,v in zip(REG,np.linspace(.35,.95,11))}
