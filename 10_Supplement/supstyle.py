import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from pathlib import Path as _P
for _p in (_P(__file__).resolve().parent/'fonts'/'Arial.ttf','/usr/share/fonts/truetype/msttcorefonts/Arial.ttf','/System/Library/Fonts/Supplemental/Arial.ttf'):
    if _P(_p).exists(): _fm.fontManager.addfont(str(_p))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'pdf.fonttype':42,'font.weight':'normal','axes.titleweight':'normal','axes.labelweight':'normal','figure.titleweight':'normal',
  'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':14,'axes.labelsize':13,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11,'legend.frameon':False})
def letter(fig_or_ax,l,x=-0.02,y=1.04,fs=17,ax=None):
    a=fig_or_ax
    a.text(x,y,l,transform=a.transAxes,fontsize=fs,fontweight='normal',va='bottom',ha='right')
REG=["LeftFrontalLobe","RightFrontalLobe","MedianFrontalLobe","LeftParietalLobe","RightParietalLobe","MedianParietalLobe","LeftTemporalLobe","RightTemporalLobe","LeftOccipitalLobe","RightOccipitalLobe","MedianOccipitalLobe"]
REGD={"LeftFrontalLobe":"L. Frontal","RightFrontalLobe":"R. Frontal","MedianFrontalLobe":"Med. Frontal","LeftParietalLobe":"L. Parietal","RightParietalLobe":"R. Parietal","MedianParietalLobe":"Med. Parietal","LeftTemporalLobe":"L. Temporal","RightTemporalLobe":"R. Temporal","LeftOccipitalLobe":"L. Occipital","RightOccipitalLobe":"R. Occipital","MedianOccipitalLobe":"Med. Occipital"}
FE=['delta_dB','theta_dB','alpha_dB','beta_dB','gamma_dB','PAF','oneoverf','oneoverfintercept','theta_beta_ratio_log','theta_alpha_ratio_log','fast_slow_ratio_log']
FD={'delta_dB':'δ [dB]','theta_dB':'θ [dB]','alpha_dB':'α [dB]','beta_dB':'β [dB]','gamma_dB':'γ [dB]','PAF':'PAF [Hz]','oneoverf':'1/f slope','oneoverfintercept':'1/f intercept','theta_beta_ratio_log':'log θ/β','theta_alpha_ratio_log':'log θ/α','fast_slow_ratio_log':'log fast/slow'}
EXCL=set()  # all 121 models
def split(f):
    for r in REG:
        if f.startswith(r+'_'): return r,f[len(r)+1:]
def domain(s):
    if s in ('PAF',): return 'PAF'
    if s.startswith('oneoverf'): return '1/f'
    if 'ratio' in s: return 'Ratios'
    return 'Band powers'
def load_eval(path):
    a=pd.read_csv(path); a=a[~a.feature.isin(EXCL)].copy()
    a[['region','feat']]=a.feature.apply(lambda f: pd.Series(split(f)))
    a['domain']=a.feat.apply(domain); return a

def title(fig,t,y=1.0): fig.suptitle(t,fontsize=18,fontweight='normal',y=y)

# palettes shared with Fig. 1-3 (group colours of Fig. 3; centile/agreement colormap of Fig. 2)
from matplotlib.colors import LinearSegmentedColormap
GROUP_COLORS={'Reference':'#9AA3B2','ADHD':'#D9776A','ASD':'#EBB1A6','Alzheimer':'#4C9A9A','AD':'#4C9A9A','FTD':'#9CCBC8','Anxiety':'#7B6BB0','PTSD':'#B9AFD9','ext-REF':'#E8890C','ext-ADHD':'#BF4A26'}
