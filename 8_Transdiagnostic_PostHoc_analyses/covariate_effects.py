"""Supplementary Fig. S16: region, sex, recording condition and age, and the statistics behind Supplementary Table S6.

Stratified multivariate (Mahalanobis) analysis of the whole-brain z-scores: distances of each diagnostic group from the reference,
within-group comparisons by sex and by recording condition (with a reference stratified the same way) and by age, and the
cross-validated regional classification of each group against the reference (topographic maps).

Statistical tests: Mann-Whitney U test on the Mahalanobis distances, diagnosis against reference (is the group further from the
reference centroid?) and, within each diagnosis, male against female or eyes closed against eyes open, each against its own
stratified reference. Benjamini-Hochberg correction.

Inputs:  all_diags_zscores_allrows.csv (diagnoses_zscore_table.py), the Koessler electrode table (columns Labels, MNI_x, MNI_y,
         MNI_z, Anatomical Structure; Koessler, L. et al. Automated cortical projection of EEG sensors: Anatomical correlation via the international 10-10 system. NeuroImage 46, 64-72 (2009).; https://doi.org/10.1016/j.neuroimage.2009.02.006)
Outputs: <out_dir>/Figure_S16.png/.pdf/.svg, Figure4_statistics.csv, Figure4_statistics_formatted.txt, regionwise_binary_auc.csv

Usage:
    python covariate_effects.py --zscore_table all_diags_zscores_allrows.csv --atlas koessler_electrodes.csv --out_dir out
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from matplotlib.patches import Patch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from scipy.spatial.distance import mahalanobis
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

import argparse
import group_stats as stats_utils
import classifiers_utils

try:
    from nilearn import plotting as niplot
    NILEARN_AVAILABLE = True
except ImportError:
    NILEARN_AVAILABLE = False
    print("⚠️ nilearn not available")


# =============================================================================
# STATISTICAL FUNCTIONS
# =============================================================================
# NOTE:
# Local implementations of bh_fdr, mwu_test, rank_biserial are removed in favor
# of stats_utils equivalents. Keep only local helpers not in stats_utils.

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    
    if len(x) < 2 or len(y) < 2:
        return np.nan
    
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    
    if pooled_std == 0:
        return np.nan
    
    return (np.mean(x) - np.mean(y)) / pooled_std


def stars_from_q(q: float) -> str:
    """Convert q-value to significance stars."""
    if pd.isna(q):
        return ''
    if q < 0.001:
        return '***'
    if q < 0.01:
        return '**'
    if q < 0.05:
        return '*'
    return 'ns'


def is_significant(q: float) -> bool:
    """Check if q-value is significant."""
    if pd.isna(q):
        return False
    return q < 0.05


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class Config:
    COMBINED_CSV_PATH: Path = Path('.')
    OUTPUT_DIR: Path = Path('.')
    ATLAS_CSV: Path = Path('.')
    
    MIN_N_PER_GROUP: int = 5
    MIN_N_CLASSIFICATION: int = 5
    DPI_PNG: int = 1000
    
    # Hardcoded y-limits for violin plots
    VIOLIN_YLIM: Tuple[float, float] = (-1.5, 14)
    
    FEATURE_ORDER: List[str] = field(default_factory=lambda: [
        'paf', 'oneoverf', 'oneoverfintercept',
        'delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db',
        'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log'
    ])
    
    FEATURE_DISPLAY: Dict[str, str] = field(default_factory=lambda: {
        'delta_db': 'δ', 'theta_db': 'θ', 'alpha_db': '⍺',
        'beta_db': 'β', 'gamma_db': 'γ', 'paf': 'PAF',
        'oneoverf': '1/fs', 'oneoverfintercept': '1/fi',
        'theta_beta_ratio_log': 'θ/β',
        'theta_alpha_ratio_log': 'θ/⍺',
        'fast_slow_ratio_log': 'f/s',
    })
    
    DIAGNOSIS_MAP: Dict[str, str] = field(default_factory=lambda: {
        'reference': 'Reference', #'control': 'Reference', 'nodiagnosis': 'Reference',
        'adhd': 'ADHD', 'asd': 'ASD',
        'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD', 'ftd': 'FTD',
        'anxiety': 'Anxiety', 'ptsd': 'PTSD'
    })
    
    DIAGNOSTIC_ORDER: List[str] = field(default_factory=lambda: [
        'Reference', 'ADHD', 'ASD', 'Alzheimer', 'FTD', 'Anxiety', 'PTSD'
    ])
    
    DIAGNOSTIC_CLASSES: Dict[str, List[str]] = field(default_factory=lambda: {
        'Neurodevelopmental': ['ADHD', 'ASD'],
        'Neurocognitive': ['Alzheimer', 'FTD'],
        'Psychiatric': ['Anxiety', 'PTSD']
    })


CONFIG = Config()

DIAGNOSIS_COLORS = {   # group colors of Fig. 3
    'Reference': "#9AA3B2",
    'ADHD': "#D9776A", 'ASD': '#EBB1A6',
    'Alzheimer': '#4C9A9A', 'FTD': '#9CCBC8',
    'Anxiety': '#7B6BB0', 'PTSD': '#B9AFD9',
}
from matplotlib.colors import LinearSegmentedColormap as _LSC
import matplotlib as _mpl
for _nm, _c in (('grp_nd', '#D9776A'), ('grp_dem', '#4C9A9A'), ('grp_psy', '#7B6BB0')):
    if _nm not in _mpl.colormaps: _mpl.colormaps.register(_LSC.from_list(_nm, ['#FFFFFF', _c]), name=_nm)

# -----------------------------------------------------------------------------
# Compatibility wrappers to keep downstream code unchanged
# -----------------------------------------------------------------------------
def _mwu_p_only(x: np.ndarray, y: np.ndarray, min_n: int = 3):
    """
    Wrapper around stats_utils.mwu_test expected to return (u, p, rb).
    This function returns only (u, p) to match existing usage in this file.
    """
    u, p, _ = stats_utils.mwu_test(x, y, min_n=min_n)
    return u, p


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def normalize_name(s: str) -> str:
    if pd.isna(s):
        return ''
    return str(s).strip().lower().replace(' ', '').replace('_', '').replace('-', '')


def normalize_sex(s) -> str:
    if pd.isna(s):
        return ''
    s = str(s).strip().lower()
    if s in ['m', 'male', '1', '1.0']:
        return 'male'
    if s in ['f', 'female', '0', '0.0', '2', '2.0']:
        return 'female'
    return ''


def normalize_eyes(e) -> str:
    if pd.isna(e):
        return ''
    e = str(e).strip().lower()
    if e in ['ec', 'closed', '0', '0.0']:
        return 'ec'
    if e in ['eo', 'open', '1', '1.0']:
        return 'eo'
    return ''


def load_koessler_atlas(atlas_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load electrode coordinates and region mapping."""
    if not atlas_path.exists():
        raise FileNotFoundError(f"Atlas not found: {atlas_path}")
    
    atlas_df = pd.read_csv(atlas_path)
    electrode_coords = {}
    electrode_to_region = {}
    
    for _, row in atlas_df.iterrows():
        label = str(row['Labels']).strip()
        if not label or label.lower() == 'nan':
            continue
        try:
            x, y, z = float(row['MNI_x']), float(row['MNI_y']), float(row['MNI_z'])
            if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                electrode_coords[label] = np.array([x, y, z])
        except:
            continue
        
        region_raw = str(row['Anatomical Structure']).strip()
        if region_raw and region_raw.lower() != 'nan':
            electrode_to_region[label] = normalize_name(region_raw)
    
    print(f"✅ Loaded {len(electrode_coords)} electrodes")
    return electrode_coords, electrode_to_region


def load_data(config: Config = CONFIG) -> pd.DataFrame:
    """Load and preprocess data."""
    if not config.COMBINED_CSV_PATH.exists():
        raise FileNotFoundError(f"Data not found: {config.COMBINED_CSV_PATH}")
    
    df = pd.read_csv(config.COMBINED_CSV_PATH)
    df.columns = df.columns.str.lower().str.strip()
    
    for col in ['z', 'age']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    if 'diagnosis' in df.columns:
        df['diagnosis'] = df['diagnosis'].apply(normalize_name)
        df['diagnosis_display'] = df['diagnosis'].map(config.DIAGNOSIS_MAP)
    
    if 'sex' in df.columns:
        df['sex'] = df['sex'].apply(normalize_sex)
    
    if 'eyes' in df.columns:
        df['eyes'] = df['eyes'].apply(normalize_eyes)
    
    if 'region' in df.columns:
        df['region_norm'] = df['region'].apply(normalize_name)
    
    print(f"✅ Loaded {len(df):,} rows")
    return df


# =============================================================================
# ANNOTATION FUNCTIONS - FIXED
# =============================================================================

def draw_top_annotation(ax, x_center, stars, effect_size, show_effect, y_pos, fontsize=11):
    """Draw annotation above violin. Only show effect size if significant."""
    if not stars:
        return
    
    if show_effect and np.isfinite(effect_size):
        ax.text(x_center, y_pos + 1.2, f"{effect_size:.2f}", ha='center', va='bottom', 
                fontsize=fontsize-1, color='black', clip_on=False)
        ax.text(x_center, y_pos + 0.3, stars, ha='center', va='bottom', 
                fontsize=fontsize, fontweight='normal', color='black', clip_on=False)
    else:
        ax.text(x_center, y_pos + 0.3, stars, ha='center', va='bottom', 
                fontsize=fontsize, fontweight='normal', color='black', clip_on=False)


def draw_bracket_annotation(ax, x1, x2, stars, effect_size, show_effect, y_pos, fontsize=11):
    """Draw bracket below violin with annotation. Only show effect size if significant."""
    if not stars:
        return
    
    x_center = (x1 + x2) / 2
    bracket_y = y_pos
    bracket_drop = 0.5
    
    ax.plot([x1, x1, x2, x2], [bracket_y, bracket_y - bracket_drop, bracket_y - bracket_drop, bracket_y], 
            color='black', lw=0.8, clip_on=False)
    
    if show_effect and np.isfinite(effect_size):
        ax.text(x_center, bracket_y - bracket_drop - 0.15, stars, ha='center', va='top', 
                fontsize=fontsize, fontweight='normal', color='black', clip_on=False)
        ax.text(x_center, bracket_y - bracket_drop - 0.7, f"{effect_size:.2f}", ha='center', va='top', 
                fontsize=fontsize-1, color='black', clip_on=False)
    else:
        ax.text(x_center, bracket_y - bracket_drop - 0.15, stars, ha='center', va='top', 
                fontsize=fontsize, fontweight='normal', color='black', clip_on=False)


# =============================================================================
# MULTIVARIATE DATA PREPARATION - STRATIFIED
# =============================================================================

def compute_mahalanobis_stratified(df: pd.DataFrame, features: List[str], 
                                    stratify_col: str, config: Config = CONFIG) -> pd.DataFrame:
    grp_cols = ['subject', 'diagnosis_display', stratify_col]
    grp_cols = [c for c in grp_cols if c in df.columns]
    
    if 'feature' in df.columns:
        df_agg = df.groupby(grp_cols + ['feature'])['z'].mean().reset_index()
        pivot = df_agg.pivot_table(
            index=grp_cols, columns='feature', values='z', aggfunc='mean'
        ).reset_index()
    else:
        pivot = df.groupby(grp_cols).mean(numeric_only=True).reset_index()
    
    pivot.columns = [str(c).lower() for c in pivot.columns]
    feat_cols = [f for f in features if f.lower() in pivot.columns]
    
    if not feat_cols:
        return pd.DataFrame()
    
    for fc in feat_cols:
        pivot[fc] = pd.to_numeric(pivot[fc], errors='coerce')
    
    strat_levels = pivot[stratify_col].dropna().unique()
    pivot['mahal_dist'] = np.nan
    
    for level in strat_levels:
        mask_level = pivot[stratify_col] == level
        ref_mask = mask_level & (pivot['diagnosis_display'] == 'Reference')
        
        ref_data = pivot.loc[ref_mask, feat_cols].dropna()
        if len(ref_data) < len(feat_cols) + 1:
            continue
        
        ref_mean = ref_data.mean().values
        ref_cov = np.cov(ref_data.values.T)
        
        reg = 0.01 * np.trace(ref_cov) / len(feat_cols)
        try:
            ref_cov_inv = np.linalg.inv(ref_cov + reg * np.eye(len(feat_cols)))
        except:
            continue
        
        for idx in pivot[mask_level].index:
            x = pivot.loc[idx, feat_cols].values.astype(float)
            if np.any(~np.isfinite(x)):
                continue
            try:
                pivot.loc[idx, 'mahal_dist'] = mahalanobis(x, ref_mean, ref_cov_inv)
            except:
                continue
    
    return pivot


def compute_mahalanobis_pooled(df: pd.DataFrame, features: List[str], 
                                config: Config = CONFIG) -> pd.DataFrame:
    grp_cols = ['subject', 'diagnosis_display', 'sex', 'eyes']
    grp_cols = [c for c in grp_cols if c in df.columns]
    
    if 'feature' in df.columns:
        df_agg = df.groupby(grp_cols + ['feature'])['z'].mean().reset_index()
        pivot = df_agg.pivot_table(
            index=grp_cols, columns='feature', values='z', aggfunc='mean'
        ).reset_index()
    else:
        pivot = df.groupby(grp_cols).mean(numeric_only=True).reset_index()
    
    pivot.columns = [str(c).lower() for c in pivot.columns]
    feat_cols = [f for f in features if f.lower() in pivot.columns]
    
    if not feat_cols:
        return pd.DataFrame()
    
    for fc in feat_cols:
        pivot[fc] = pd.to_numeric(pivot[fc], errors='coerce')
    
    ref_data = pivot[pivot['diagnosis_display'] == 'Reference'][feat_cols].dropna()
    if len(ref_data) < len(feat_cols) + 1:
        return pd.DataFrame()
    
    ref_mean = ref_data.mean().values
    ref_cov = np.cov(ref_data.values.T)
    reg = 0.01 * np.trace(ref_cov) / len(feat_cols)
    ref_cov_inv = np.linalg.inv(ref_cov + reg * np.eye(len(feat_cols)))
    
    def compute_d(row):
        x = row[feat_cols].values.astype(float)
        if np.any(~np.isfinite(x)):
            return np.nan
        try:
            return mahalanobis(x, ref_mean, ref_cov_inv)
        except:
            return np.nan
    
    pivot['mahal_dist'] = pivot.apply(compute_d, axis=1)
    return pivot


# =============================================================================
# STATISTICAL COMPUTATION - now using stats_utils
# =============================================================================

def compute_statistics_vs_reference(pivot_pooled: pd.DataFrame, diagnoses: List[str]) -> Dict:
    results = {}
    
    ref_dists = pivot_pooled[pivot_pooled['diagnosis_display'] == 'Reference']['mahal_dist'].dropna().values
    
    all_pvals, all_effects, diag_list = [], [], []
    
    for diag in diagnoses:
        if diag == 'Reference':
            continue
        
        diag_dists = pivot_pooled[pivot_pooled['diagnosis_display'] == diag]['mahal_dist'].dropna().values
        _, p = _mwu_p_only(diag_dists, ref_dists, min_n=3)
        d = stats_utils.rank_biserial(
            stats_utils.mannwhitneyu(diag_dists, ref_dists, alternative='two-sided')[0] if (len(diag_dists) >= 3 and len(ref_dists) >= 3) else np.nan,
            len(diag_dists), len(ref_dists)
        ) if hasattr(stats_utils, "mannwhitneyu") else np.nan
        
        # Fallback to local robust effect from utils mwu_test if available
        try:
            _, _, rb = stats_utils.mwu_test(diag_dists, ref_dists, min_n=3)
            d = rb
        except:
            pass
        
        all_pvals.append(p)
        all_effects.append(d)
        diag_list.append(diag)
    
    q_vals = stats_utils.bh_fdr(np.array(all_pvals))
    
    for i, diag in enumerate(diag_list):
        results[diag] = {
            'p': all_pvals[i],
            'q': q_vals[i],
            'd': all_effects[i],
            'stars': stars_from_q(q_vals[i]),
            'significant': is_significant(q_vals[i])
        }
    
    return results


def compute_statistics_within_group(pivot_stratified: pd.DataFrame, diagnoses: List[str],
                                     stratify_col: str, group1: str, group2: str) -> Dict:
    results = {}
    
    all_pvals, all_effects, diag_list = [], [], []
    
    for diag in diagnoses:
        df_d = pivot_stratified[pivot_stratified['diagnosis_display'] == diag]
        
        dists_g1 = df_d[df_d[stratify_col] == group1]['mahal_dist'].dropna().values
        dists_g2 = df_d[df_d[stratify_col] == group2]['mahal_dist'].dropna().values
        
        _, p = _mwu_p_only(dists_g1, dists_g2, min_n=3)
        
        try:
            _, _, rb = stats_utils.mwu_test(dists_g1, dists_g2, min_n=3)
            d = rb
        except:
            d = np.nan
        
        all_pvals.append(p)
        all_effects.append(d)
        diag_list.append(diag)
    
    q_vals = stats_utils.bh_fdr(np.array(all_pvals))
    
    for i, diag in enumerate(diag_list):
        results[diag] = {
            'p': all_pvals[i],
            'q': q_vals[i],
            'd': all_effects[i],
            'stars': stars_from_q(q_vals[i]),
            'significant': is_significant(q_vals[i])
        }
    
    return results


# =============================================================================
# MAIN VIOLIN PLOTTING
# =============================================================================

def plot_violin_with_stats(ax, pivot_pooled: pd.DataFrame, pivot_stratified: pd.DataFrame,
                           diagnoses: List[str], stratify_col: str, group1: str, group2: str,
                           stats_vs_ref: Dict, stats_within: Dict, config: Config,
                           group1_label: str, group2_label: str, show_axes: bool = True):
    plot_diags = [d for d in diagnoses if d != 'Reference']
    n_diag = len(plot_diags)
    
    y_min, y_max = config.VIOLIN_YLIM
    
    for i, diag in enumerate(plot_diags):
        df_d = pivot_stratified[pivot_stratified['diagnosis_display'] == diag]
        color = DIAGNOSIS_COLORS.get(diag, '#888')
        
        data_g1 = df_d[df_d[stratify_col] == group1]['mahal_dist'].dropna().values
        if len(data_g1) >= 3:
            try:
                parts = ax.violinplot([data_g1], positions=[i - 0.18],
                                      showextrema=True, showmedians=True, widths=0.32)
                for pc in parts['bodies']:
                    pc.set_facecolor(color); pc.set_alpha(1.0); pc.set_edgecolor('white'); pc.set_linewidth(0.5)
                for partname in ['cmaxes', 'cmins', 'cbars', 'cmedians']:
                    if partname in parts:
                        parts[partname].set_color('black'); parts[partname].set_linewidth(0.8)
            except:
                pass
        
        data_g2 = df_d[df_d[stratify_col] == group2]['mahal_dist'].dropna().values
        hatch = '///' if stratify_col == 'sex' else '...'
        if len(data_g2) >= 3:
            try:
                parts = ax.violinplot([data_g2], positions=[i + 0.18],
                                      showextrema=True, showmedians=True, widths=0.32)
                for pc in parts['bodies']:
                    pc.set_facecolor(color); pc.set_alpha(1.0); pc.set_edgecolor('white'); pc.set_linewidth(0.5); pc.set_hatch(hatch)
                for partname in ['cmaxes', 'cmins', 'cbars', 'cmedians']:
                    if partname in parts:
                        parts[partname].set_color('black'); parts[partname].set_linewidth(0.8)
            except:
                pass
    
    for i, diag in enumerate(plot_diags):
        if diag in stats_vs_ref:
            stats = stats_vs_ref[diag]
            draw_top_annotation(ax, i, stats['stars'], stats['d'], stats['significant'], y_max - 3, fontsize=10)
    
    for i, diag in enumerate(plot_diags):
        if diag in stats_within:
            stats = stats_within[diag]
            draw_bracket_annotation(ax, i - 0.18, i + 0.18, stats['stars'], stats['d'], stats['significant'], y_min + 2, fontsize=10)
    
    ax.set_ylim(y_min, y_max-0.4)
    ax.set_xticks(range(n_diag))
    ax.set_xticklabels(plot_diags, fontsize=13)
    ax.set_ylabel('D (Mahalanobis)', fontsize=11)
    ax.tick_params(labelsize=13)
        
    if show_axes:
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.spines['left'].set_linewidth(0.8)
        ax.spines['bottom'].set_linewidth(0.8)
    else:
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(left=False, bottom=False)


# =============================================================================
# BRAIN AND BAR PLOTS
# =============================================================================

def compute_region_auc(df: pd.DataFrame, features: List[str],
                        electrode_to_region: Dict[str, str],
                        config: Config = CONFIG,
                        classifier_type: str = 'lda',
                        n_splits: int = 10,
                        binary: bool = True) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Compute per-region AUC for each diagnosis vs Reference.

    When binary=True (default, consistent with Figure 3):
      Trains one independent binary classifier per diagnosis per region
      using classifiers_utils.train_lda_pairwise / train_logistregr_pairwise.

    When binary=False:
      Falls back to a multiclass LDA trained per region (legacy behaviour).

    Returns
    -------
    auc_dict : Dict[str, pd.DataFrame]
        Mapping diagnosis -> DataFrame with columns: region_norm, auc, n
    region_df : pd.DataFrame
        Full long-form results (diagnosis, region, mean_auc, std_auc, ...)
        for CSV export.
    """
    atlas_regions = sorted(set(electrode_to_region.values()))
    data_regions = set(df['region_norm'].unique()) if 'region_norm' in df.columns else set()
    valid_regions = [r for r in atlas_regions if r in data_regions]

    print(f"\n🧠 Computing region-wise AUC ({'binary' if binary else 'multiclass'}, "
          f"{classifier_type.upper()}, {len(valid_regions)} regions)")

    if not binary:
        # Legacy multiclass path (unchanged)
        return _compute_region_auc_multiclass(df, features, valid_regions, config), pd.DataFrame()

    # ── Binary path: one classifier per diagnosis x region ──
    diagnoses = [d for d in config.DIAGNOSTIC_ORDER if d != 'Reference']
    all_rows = []

    for diag in diagnoses:
        print(f"   --- {diag} vs Reference ---")
        for region_norm in valid_regions:
            df_region = df[df['region_norm'] == region_norm].copy()

            if classifier_type == 'logistic':
                result = classifiers_utils.train_logistregr_pairwise(
                    df_region, diag, 'Reference', features, config,
                    use_all_rows=True, n_splits=n_splits)
            else:
                result = classifiers_utils.train_lda_pairwise(
                    df_region, diag, 'Reference', features, config,
                    use_all_rows=True, n_splits=n_splits)

            if result:
                all_rows.append({
                    'diagnosis': diag,
                    'region_norm': region_norm,
                    'mean_auc': result['mean_auc'],
                    'std_auc': result['std_auc'],
                    'n_diag': result['n_class1'],
                    'n_ref': result['n_class0'],
                    'n_splits': result['n_splits'],
                    'n_features': result['n_features'],
                })
                print(f"      {region_norm:30s}: AUC={result['mean_auc']:.3f} ± {result['std_auc']:.3f}")
            else:
                all_rows.append({
                    'diagnosis': diag, 'region_norm': region_norm,
                    'mean_auc': np.nan, 'std_auc': np.nan,
                    'n_diag': 0, 'n_ref': 0, 'n_splits': 0, 'n_features': 0,
                })

    region_df = pd.DataFrame(all_rows)

    # Summary per diagnosis
    for diag in diagnoses:
        sub = region_df[region_df['diagnosis'] == diag]['mean_auc'].dropna()
        if len(sub) > 0:
            print(f"   {diag:12s}: mean={sub.mean():.3f}  "
                  f"range=[{sub.min():.3f}, {sub.max():.3f}]  "
                  f"spread={sub.max()-sub.min():.3f}")

    # Convert to dict format expected by plotting code
    auc_dict = {}
    for diag in diagnoses:
        sub = region_df[region_df['diagnosis'] == diag][['region_norm', 'mean_auc', 'n_diag']].copy()
        sub = sub.rename(columns={'mean_auc': 'auc', 'n_diag': 'n'})
        if sub['auc'].notna().any():
            auc_dict[diag] = sub

    return auc_dict, region_df


def _compute_region_auc_multiclass(df, features, valid_regions, config):
    """Legacy multiclass per-region AUC (kept for backward compatibility)."""
    results = {d: [] for d in config.DIAGNOSTIC_ORDER if d != 'Reference'}

    for region_norm in valid_regions:
        df_r = df[df['region_norm'] == region_norm].copy()

        if df_r.empty:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        if 'diagnosis_display' not in df_r.columns:
            df_r['diagnosis_display'] = df_r['diagnosis'].map(config.DIAGNOSIS_MAP)

        try:
            pivot = df_r.pivot_table(
                index=['subject', 'diagnosis_display'],
                columns='feature', values='z', aggfunc='mean'
            ).reset_index()
        except:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        pivot.columns = [str(c).lower() for c in pivot.columns]
        feat_cols = [f for f in features if f.lower() in pivot.columns]

        if len(feat_cols) < 2:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        for fc in feat_cols:
            pivot[fc] = pd.to_numeric(pivot[fc], errors='coerce')
        pivot = pivot.dropna(subset=feat_cols)

        if pivot.empty:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        counts = pivot['diagnosis_display'].value_counts()
        valid_classes = counts[counts >= config.MIN_N_CLASSIFICATION].index.tolist()

        if 'Reference' not in valid_classes or len(valid_classes) < 2:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        pivot = pivot[pivot['diagnosis_display'].isin(valid_classes)]
        X = pivot[feat_cols].values
        y = pivot['diagnosis_display'].values

        le = LabelEncoder()
        le.classes_ = np.array(sorted(valid_classes,
                                       key=lambda x: config.DIAGNOSTIC_ORDER.index(x)
                                       if x in config.DIAGNOSTIC_ORDER else 999))
        y_enc = le.transform(y)

        from sklearn.model_selection import StratifiedKFold
        min_count = min(np.bincount(y_enc))
        n_cv = min(5, min_count)

        if n_cv < 2:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        cv = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=42)

        y_true_all, y_prob_all = [], []
        for tr_idx, te_idx in cv.split(X_sc, y_enc):
            clf = LinearDiscriminantAnalysis(solver='svd')
            try:
                clf.fit(X_sc[tr_idx], y_enc[tr_idx])
                proba = clf.predict_proba(X_sc[te_idx])
                y_true_all.extend(y_enc[te_idx])
                y_prob_all.append(proba)
            except:
                continue

        if not y_prob_all:
            for d in results:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            continue

        y_true_all = np.array(y_true_all)
        y_prob_all = np.vstack(y_prob_all)

        ref_idx = np.where(le.classes_ == 'Reference')[0]
        ref_idx = ref_idx[0] if len(ref_idx) > 0 else None

        for d in results:
            if d not in valid_classes:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
                continue

            d_idx = np.where(le.classes_ == d)[0]
            if len(d_idx) == 0:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
                continue
            d_idx = d_idx[0]

            if ref_idx is not None:
                mask = (y_true_all == d_idx) | (y_true_all == ref_idx)
                if mask.sum() < 6:
                    results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
                    continue

                y_bin = (y_true_all[mask] == d_idx).astype(int)
                y_score = y_prob_all[mask, d_idx]

                try:
                    auc_val = roc_auc_score(y_bin, y_score)
                    results[d].append({'region_norm': region_norm, 'auc': auc_val, 'n': np.sum(y == d)})
                except:
                    results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})
            else:
                results[d].append({'region_norm': region_norm, 'auc': np.nan, 'n': 0})

    return {d: pd.DataFrame(rows) for d, rows in results.items() if pd.DataFrame(rows)['auc'].notna().any()}


def compute_age_mahalanobis(df: pd.DataFrame, features: List[str],
                             bin_size: int = 2, config: Config = CONFIG) -> pd.DataFrame:
    """Compute age-binned Mahalanobis distances."""
    
    if 'age' not in df.columns:
        return pd.DataFrame()
    
    grp_cols = ['subject', 'diagnosis_display', 'sex', 'eyes', 'age']
    grp_cols = [c for c in grp_cols if c in df.columns]
    
    if 'feature' in df.columns:
        df_agg = df.groupby(grp_cols + ['feature'])['z'].mean().reset_index()
        pivot = df_agg.pivot_table(
            index=[c for c in grp_cols if c != 'feature'],
            columns='feature', values='z', aggfunc='mean'
        ).reset_index()
    else:
        pivot = df.groupby(grp_cols).mean(numeric_only=True).reset_index()
    
    pivot.columns = [str(c).lower() for c in pivot.columns]
    feat_cols = [f for f in features if f.lower() in pivot.columns]
    
    if not feat_cols:
        return pd.DataFrame()
    
    for fc in feat_cols:
        pivot[fc] = pd.to_numeric(pivot[fc], errors='coerce')
    
    ref = pivot[pivot['diagnosis_display'] == 'Reference'][feat_cols].dropna()
    
    if len(ref) < len(feat_cols) + 1:
        return pd.DataFrame()
    
    ref_mean = ref.mean().values
    ref_cov = np.cov(ref.values.T)
    reg = 0.01 * np.trace(ref_cov) / len(feat_cols)
    ref_cov_inv = np.linalg.inv(ref_cov + reg * np.eye(len(feat_cols)))
    
    results = []
    
    for diag in config.DIAGNOSTIC_ORDER:
        if diag == 'Reference':
            continue
        
        df_d = pivot[pivot['diagnosis_display'] == diag]
        if 'age' not in df_d.columns:
            continue
        
        ages = pd.to_numeric(df_d['age'], errors='coerce').dropna()
        if len(ages) == 0:
            continue
        
        d_min = int(np.floor(ages.min() / bin_size) * bin_size)
        d_max = int(np.ceil(ages.max() / bin_size) * bin_size)
        
        for b_start in range(d_min, d_max, bin_size):
            b_end = b_start + bin_size
            df_bin = df_d[(df_d['age'] >= b_start) & (df_d['age'] < b_end)]
            
            eyes_vals = ['ec', 'eo'] if 'eyes' in df_bin.columns else [None]
            
            for eyes in eyes_vals:
                df_e = df_bin[df_bin['eyes'] == eyes] if eyes else df_bin
                
                if len(df_e) < 3:
                    continue
                
                dists = []
                for _, row in df_e.iterrows():
                    try:
                        x = np.asarray(row[feat_cols].values, dtype=float)
                        if np.any(~np.isfinite(x)):
                            continue
                        d = mahalanobis(x, ref_mean, ref_cov_inv)
                        dists.append(d)
                    except:
                        continue
                
                if dists:
                    results.append({
                        'diagnosis': diag,
                        'age_bin_start': b_start,
                        'age_bin_end': b_end,
                        'eyes': eyes or 'all',
                        'n': len(dists),
                        'mean': np.mean(dists),
                        'std': np.std(dists),
                        'sem': np.std(dists) / np.sqrt(len(dists))
                    })
    
    return pd.DataFrame(results) if results else pd.DataFrame()


def plot_brain_nilearn(fig, bbox, electrode_coords, electrode_to_region,
                       auc_by_region, cmap_name='Oranges', vmin=0.5, vmax=1.0, node_size=80):
    """Plot brain with nilearn."""
    coords_list, values_list = [], []
    
    for elec, coords in electrode_coords.items():
        region = electrode_to_region.get(elec, '')
        auc_val = auc_by_region.get(region, (vmin + vmax) / 2)
        if not np.isfinite(auc_val):
            auc_val = (vmin + vmax) / 2
        coords_list.append(coords)
        values_list.append(auc_val)
    
    try:
        display = niplot.plot_markers(
            node_values=np.array(values_list),
            node_coords=np.array(coords_list),
            node_size=node_size,
            node_cmap=cmap_name,
            node_vmin=vmin,
            node_vmax=vmax,
            alpha=0.9,
            display_mode='z',
            axes=bbox,
            figure=fig,
            title=None,
            annotate=False,
            colorbar=False,
            black_bg=False
        )
        
        # Zoom OUT by expanding the axes limits
        if display is not None:
            for key, glass_ax in display.axes.items():
                if hasattr(glass_ax, 'ax'):
                    mpl_ax = glass_ax.ax
                    xlim = mpl_ax.get_xlim()
                    ylim = mpl_ax.get_ylim()
                    # Expand limits to zoom out (1.2 = 20% more space around brain)
                    factor = 1.3
                    x_center = (xlim[0] + xlim[1]) / 2
                    y_center = (ylim[0] + ylim[1]) / 2
                    x_range = (xlim[1] - xlim[0]) / 2 * factor
                    y_range = (ylim[1] - ylim[0]) / 2 * factor
                    mpl_ax.set_xlim(x_center - x_range, x_center + x_range)
                    mpl_ax.set_ylim(y_center - y_range, y_center + y_range)
                    
        return display
    except Exception as e:
        print(f"⚠️ nilearn error: {e}")
        return None


def plot_age_bars(ax, age_df: pd.DataFrame, class_diagnoses: List[str], config: Config = CONFIG):
    """Plot age-binned bars with FIXED hatching."""
    df_c = age_df[age_df['diagnosis'].isin(class_diagnoses)]
    
    if df_c.empty:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
               transform=ax.transAxes, fontsize=11, color='gray')
        ax.axis('off')
        return
    
    age_bins = sorted(df_c['age_bin_start'].unique())
    n_bins = len(age_bins)
    n_diag = len(class_diagnoses)
    
    bar_width = 0.35
    max_h = 0
    
    for d_idx, diag in enumerate(class_diagnoses):
        df_d = df_c[df_c['diagnosis'] == diag]
        color = DIAGNOSIS_COLORS.get(diag, '#888')
        
        x_positions_ec, y_values_ec = [], []
        x_positions_eo, y_values_eo = [], []
        
        for b_idx, b_start in enumerate(age_bins):
            ec = df_d[(df_d['age_bin_start'] == b_start) & (df_d['eyes'] == 'ec')]
            eo = df_d[(df_d['age_bin_start'] == b_start) & (df_d['eyes'] == 'eo')]
            
            x_base = b_idx * (n_diag * 2 * bar_width + 1.0)
            x_ec = x_base + d_idx * 2 * bar_width
            x_eo = x_ec + bar_width
            
            ec_m = ec['mean'].values[0] if not ec.empty else 0
            ec_s = ec['sem'].values[0] if not ec.empty else 0
            eo_m = eo['mean'].values[0] if not eo.empty else 0
            eo_s = eo['sem'].values[0] if not eo.empty else 0
            
            max_h = max(max_h, ec_m + ec_s, eo_m + eo_s)
            
            # EC bars - solid (no hatch)
            if ec_m > 0:
                ax.bar(x_ec, ec_m, bar_width, yerr=ec_s, capsize=2,
                      color=color, alpha=1.0, edgecolor='white',
                      linewidth=0.5,
                      error_kw={'elinewidth': 0.6, 'capthick': 0.6})
                x_positions_ec.append(x_ec)
                y_values_ec.append(ec_m)
            
            # EO bars - hatched (FIXED)
            if eo_m > 0:
                ax.bar(x_eo, eo_m, bar_width, yerr=eo_s, capsize=2,
                      facecolor=color, edgecolor='white', 
                      hatch='...', alpha=1.0, linewidth=0.5,
                      error_kw={'elinewidth': 0.6, 'capthick': 0.6})
                x_positions_eo.append(x_eo)
                y_values_eo.append(eo_m)
        
        # Connect with lines
        if len(x_positions_ec) >= 2:
            ax.plot(x_positions_ec, y_values_ec, color=color, linewidth=1.5,
                   linestyle='-', alpha=0.7, marker='o', markersize=3, zorder=5)
        
        if len(x_positions_eo) >= 2:
            ax.plot(x_positions_eo, y_values_eo, color=color, linewidth=1.5,
                   linestyle=':', alpha=0.5, marker='s', markersize=2, zorder=5)
    
    x_ticks = [b_idx * (n_diag * 2 * bar_width + 1.0) + (n_diag - 0.5) * bar_width 
               for b_idx in range(n_bins)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f'{int(b)}-{int(b+2)}' for b in age_bins], fontsize=13)
    ax.set_xlabel('Age (years)', fontsize=11)
    
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    
    ax.set_ylim(0, max_h * 1.15 if max_h > 0 else 1)
    ax.tick_params(labelsize=13)
    ax.set_ylabel('D (Mahalanobis)', fontsize=11)

def save_statistics_to_csv(stats_vs_ref: dict, stats_sex_within: dict,
                            stats_eyes_within: dict, config) -> pd.DataFrame:
    """
    Save all Supplementary Fig. S16 statistics to a CSV for reporting.
    
    Returns a tidy DataFrame with one row per diagnosis × comparison.
    
    Columns:
        diagnosis         – diagnosis label
        comparison        – 'vs_reference' | 'sex_M_vs_F' | 'eyes_EC_vs_EO'
        U_statistic       – Mann-Whitney U
        p_raw             – raw p-value
        q_bh              – BH-corrected q-value
        rank_biserial_r   – effect size (rank-biserial correlation)
        stars             – significance stars
        significant       – bool
    """
    rows = []

    for stats_dict, label in [
        (stats_vs_ref,      'vs_reference'),
        (stats_sex_within,  'sex_Male_vs_Female'),
        (stats_eyes_within, 'eyes_EC_vs_EO'),
    ]:
        for diag, s in stats_dict.items():
            rows.append({
                'diagnosis':        diag,
                'comparison':       label,
                'p_raw':            s.get('p', np.nan),
                'q_bh':             s.get('q', np.nan),
                'rank_biserial_r':  s.get('d', np.nan),   # 'd' key stores rank-biserial in your code
                'stars':            s.get('stars', ''),
                'significant':      s.get('significant', False),
            })

    df_stats = pd.DataFrame(rows)

    # Also compute n per group for the table (pull from pivot_pooled if available)
    # ... (optional – add if you pass pivot_pooled to this function)

    out_path = config.OUTPUT_DIR / 'Figure4_statistics.csv'
    df_stats.to_csv(out_path, index=False)
    print(f"\n💾 Statistics saved → {out_path}")

    # Also save a formatted summary table
    summary_path = config.OUTPUT_DIR / 'Figure4_statistics_formatted.txt'
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("FIGURE 4 – COVARIATE EFFECTS ON GROUP-LEVEL DEVIATIONS\n")
        f.write("=" * 80 + "\n\n")

        for label, group_label in [
            ('vs_reference',        'TOP PANEL  – Diagnosis vs Reference (pooled MWU on D)'),
            ('sex_Male_vs_Female',  'BOTTOM SEX – Male vs Female within-group (stratified Reference)'),
            ('eyes_EC_vs_EO',       'BOTTOM EYES – Eyes Closed vs Eyes Open within-group (stratified Reference)'),
        ]:
            f.write(f"{group_label}\n")
            f.write("-" * 70 + "\n")
            sub = df_stats[df_stats['comparison'] == label]
            for _, row in sub.iterrows():
                sig = "✓" if row['significant'] else "✗"
                f.write(
                    f"  {row['diagnosis']:<15}  "
                    f"p={row['p_raw']:.4f}  "
                    f"q={row['q_bh']:.4f}  "
                    f"r_rb={row['rank_biserial_r']:+.3f}  "
                    f"{row['stars']:<4}  {sig}\n"
                )
            f.write("\n")

    print(f"💾 Formatted summary → {summary_path}")
    return df_stats


# =============================================================================
# MAIN FIGURE CREATION
# =============================================================================

def create_figure4(df: pd.DataFrame, features: List[str],
                    electrode_coords: Dict[str, np.ndarray],
                    electrode_to_region: Dict[str, str],
                    config: Config = CONFIG, 
                    save_path: str = None,
                    show_axes: bool = True) -> plt.Figure:
    """Create Supplementary Fig. S16."""
    
    print("\n" + "="*60)
    print("🎨 Creating Supplementary Fig. S16")
    print("="*60)
    
    # Compute data
    auc_results, region_auc_df = compute_region_auc(
        df, features, electrode_to_region, config,
        classifier_type='lda', n_splits=10, binary=True)

    # Save region-wise AUC results
    if not region_auc_df.empty:
        region_csv_path = config.OUTPUT_DIR / 'regionwise_binary_auc.csv'
        region_auc_df.to_csv(region_csv_path, index=False)
        print(f"\n💾 Region-wise AUC saved → {region_csv_path}")

    age_df = compute_age_mahalanobis(df, features, bin_size=2, config=config)
    
    # Prepare Mahalanobis data
    pivot_pooled = compute_mahalanobis_pooled(df, features, config)
    pivot_sex = compute_mahalanobis_stratified(df, features, 'sex', config)
    pivot_eyes = compute_mahalanobis_stratified(df, features, 'eyes', config)
    
    diagnoses = [d for d in config.DIAGNOSTIC_ORDER
                 if d in pivot_pooled['diagnosis_display'].unique()]
    
    # Compute statistics
    stats_vs_ref = compute_statistics_vs_reference(pivot_pooled, diagnoses)
    stats_sex_within = compute_statistics_within_group(pivot_sex, diagnoses, 'sex', 'male', 'female')
    stats_eyes_within = compute_statistics_within_group(pivot_eyes, diagnoses, 'eyes', 'ec', 'eo')
    
    # Print statistics
    print("\n📊 STATISTICAL RESULTS:")
    print("\n--- vs Reference (pooled) ---")
    for diag, s in stats_vs_ref.items():
        sig = "✓" if s['significant'] else "✗"
        print(f"  {diag}: p={s['p']:.4f}, q={s['q']:.4f}, d={s['d']:.2f} {s['stars']} {sig}")
    
    print("\n--- Sex: Male vs Female (stratified Reference) ---")
    for diag, s in stats_sex_within.items():
        sig = "✓" if s['significant'] else "✗"
        print(f"  {diag}: p={s['p']:.4f}, q={s['q']:.4f}, d={s['d']:.2f} {s['stars']} {sig}")
    
    print("\n--- Eyes: EC vs EO (stratified Reference) ---")
    for diag, s in stats_eyes_within.items():
        sig = "✓" if s['significant'] else "✗"
        print(f"  {diag}: p={s['p']:.4f}, q={s['q']:.4f}, d={s['d']:.2f} {s['stars']} {sig}")
    
    
    
    results_df = save_statistics_to_csv(stats_vs_ref, stats_sex_within, stats_eyes_within, config)
    
    # Create figure - WIDER
    fig = plt.figure(figsize=(18, 15.4), facecolor='white')
    
    gs_main = gridspec.GridSpec(1, 3, figure=fig, 
                                 width_ratios=[0.45,0.47, 0.08],
                                 left=0.03, right=0.97, bottom=0.05, top=0.95,
                                 wspace=0.08)
    
    # === LEFT: Brain topomaps ===
    gs_brain = gridspec.GridSpecFromSubplotSpec(
        3, 3, subplot_spec=gs_main[0],
        width_ratios=[1, 1, 0.12],
        height_ratios=[1, 1, 1],
        hspace=0.03,
        wspace=0
    )
    
    row_info = [
        ('Neurodevelopmental', ['ADHD', 'ASD'], 'grp_nd'),
        ('Neurocognitive', ['Alzheimer', 'FTD'], 'grp_dem'),
        ('Psychiatric', ['Anxiety', 'PTSD'], 'grp_psy')
    ]
    
    displays = []
    
    for row_idx, (class_name, diag_list, cmap_name) in enumerate(row_info):
        row_aucs = []
        for diag in diag_list:
            if diag in auc_results:
                row_aucs.extend(auc_results[diag]['auc'].dropna().tolist())
        
        vmin = 0.5  # colorbar starts at chance
        vmax = min(1.0, np.nanmax(row_aucs) + 0.03) if row_aucs else 1.0
        
        if vmax - vmin < 0.1:
            mid = (vmin + vmax) / 2
            vmin, vmax = 0.5, max(vmax, 0.6)
        
        vmin, vmax = round(vmin, 2), round(vmax, 2)
        
        for col_idx, diag in enumerate(diag_list):
            ax = fig.add_subplot(gs_brain[row_idx, col_idx])
            # diagnosis label under each topomap
            ax.text(0.5, 0.02, diag, transform=ax.transAxes, ha='center', va='top', fontsize=15, color='black') if col_idx == 0 else ax.text(0.33, 0.02, diag, transform=ax.transAxes, ha='center', va='top', fontsize=15, color='black')
            
            if diag in auc_results:
                df_d = auc_results[diag]
                auc_by_region = {r['region_norm']: r['auc'] 
                                for _, r in df_d.iterrows() 
                                if np.isfinite(r['auc'])}
                
                if NILEARN_AVAILABLE:
                    x_offset = -0.03 if col_idx == 1 else 0
                    pos = ax.get_position()
                    ax.axis('off')
                    display = plot_brain_nilearn(
                        fig, (pos.x0 + x_offset, pos.y0, pos.width, pos.height),
                        electrode_coords, electrode_to_region, auc_by_region,
                        cmap_name=cmap_name, vmin=vmin, vmax=vmax, node_size=180
                    )
                    if display:
                        displays.append(display)
                else:
                    ax.axis('off')
            else:
                ax.axis('off')
        
        # Colorbar - THICKER, no edges
        ax_cb = fig.add_subplot(gs_brain[row_idx, 2])
        ax_cb.axis('off')
        pos = ax_cb.get_position()
        
        cax = fig.add_axes([pos.x0 - 0.04, pos.y0 + pos.height * 0.15, 
                            pos.width * 0.35, pos.height * 0.7])
        
        cmap = plt.get_cmap(cmap_name)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation='vertical')
        cb.outline.set_visible(False)
        
        ticks = [vmin, round((vmin + vmax) / 2, 2), vmax]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{t*100:.0f}%' for t in ticks])
        cb.ax.tick_params(labelsize=13, length=0, pad=2)
    
    # === MIDDLE: Violins + Age bars - STRETCHED VIOLINS ===
    gs_middle = gridspec.GridSpecFromSubplotSpec(
        5, 1, subplot_spec=gs_main[1],
        height_ratios=[0.28, 0.28, 0.15, 0.15, 0.14],  # Increased violin heights
        hspace=0.62  # room for the panel titles between the stacked plots
    )
    
    # Sex violin
    ax_sex = fig.add_subplot(gs_middle[0])
    plot_violin_with_stats(ax_sex, pivot_pooled, pivot_sex, diagnoses, 
                           'sex', 'male', 'female',
                           stats_vs_ref, stats_sex_within, config,
                           'Male', 'Female', show_axes=show_axes)
    
    # Eyes violin
    ax_eyes = fig.add_subplot(gs_middle[1])
    plot_violin_with_stats(ax_eyes, pivot_pooled, pivot_eyes, diagnoses,
                           'eyes', 'ec', 'eo',
                           stats_vs_ref, stats_eyes_within, config,
                           'EC', 'EO', show_axes=show_axes)
    
    # Age bar plots
    if not age_df.empty:
        for i, (cls, diags) in enumerate(config.DIAGNOSTIC_CLASSES.items()):
            ax = fig.add_subplot(gs_middle[2 + i])
            plot_age_bars(ax, age_df, diags, config)
            if i == 0:
                 ax.text(-0.09, 1.10, 'D', transform=ax.transAxes,
                        fontsize=18, fontweight='normal', color='#000000',
                        va='bottom', ha='left')
                 ax.text(-0.03, 1.10, 'Mahalanobis distance by age', transform=ax.transAxes,
                        fontsize=18, fontweight='normal', color='#000000', va='bottom', ha='left')
                 
    # === RIGHT: Legend - BIGGER with bar legend ===
    ax_legend = fig.add_subplot(gs_main[2])
    ax_legend.axis('off')
    
    y = 0.92
    fs = 14
    spacing = 0.045
    patch_w, patch_h = 0.15, 0.025
    
    # Sex legend
    ax_legend.text(0.05, y, 'Sex:', fontsize=fs, fontweight='normal', transform=ax_legend.transAxes)
    y -= spacing
    ax_legend.add_patch(plt.Rectangle((0.05, y - patch_h/2), patch_w, patch_h, alpha=1.0,
                                      facecolor='gray', edgecolor='none', 
                                      transform=ax_legend.transAxes, clip_on=False))
    ax_legend.text(0.25, y, 'Male', fontsize=fs, va='center', transform=ax_legend.transAxes)
    y -= spacing
    ax_legend.add_patch(plt.Rectangle((0.05, y - patch_h/2), patch_w, patch_h,
                                      facecolor='gray', edgecolor='white', hatch='///',alpha=1.0,
                                      linewidth=0.5,
                                      transform=ax_legend.transAxes, clip_on=False))
    
    ax_legend.text(0.25, y, 'Female', fontsize=fs, va='center', transform=ax_legend.transAxes)
    
    # Eyes legend
    y -= spacing * 1.5
    ax_legend.text(0.05, y, 'Eyes:', fontsize=fs, fontweight='normal', transform=ax_legend.transAxes)
    y -= spacing
    ax_legend.add_patch(plt.Rectangle((0.05, y - patch_h/2), patch_w, patch_h, alpha=1.0,   
                                      facecolor='gray', edgecolor='none', 
                                      
                                      transform=ax_legend.transAxes, clip_on=False))
    ax_legend.text(0.25, y, 'Closed', fontsize=fs, va='center', transform=ax_legend.transAxes)
    y -= spacing
    ax_legend.add_patch(plt.Rectangle((0.05, y - patch_h/2), patch_w, patch_h, 
                                      facecolor='gray', edgecolor='white', hatch='...',alpha=1.0,
                                      linewidth=0.5,
                                      transform=ax_legend.transAxes, clip_on=False))
    ax_legend.text(0.25, y, 'Open', fontsize=fs, va='center', transform=ax_legend.transAxes)
    
    # Significance legend
    y -= spacing * 1.5
    ax_legend.text(0.05, y, 'Significance:', fontsize=fs, fontweight='normal', transform=ax_legend.transAxes)
    y -= spacing * 0.8
    ax_legend.text(0.05, y, '***  q < 0.001', fontsize=fs-1, va='center', transform=ax_legend.transAxes)
    y -= spacing * 0.8
    ax_legend.text(0.05, y, '**   q < 0.01', fontsize=fs-1, va='center', transform=ax_legend.transAxes)
    y -= spacing * 0.8
    ax_legend.text(0.05, y, '*    q < 0.05', fontsize=fs-1, va='center', transform=ax_legend.transAxes)
    y -= spacing * 0.8
    ax_legend.text(0.05, y, 'ns   not sig.', fontsize=fs-1, va='center', transform=ax_legend.transAxes)
    
    # Diagnosis colors
    y -= spacing * 1.5
    # ax_legend.text(0.05, y, 'Diagnoses:', fontsize=fs, fontweight='normal', transform=ax_legend.transAxes)
    for diag in ['ADHD', 'ASD', 'Alzheimer', 'FTD', 'Anxiety', 'PTSD']:
        y -= spacing
        ax_legend.add_patch(plt.Rectangle((0.05, y - patch_h/2), patch_w, patch_h, 
                                          facecolor=DIAGNOSIS_COLORS[diag], edgecolor='none',
                                          transform=ax_legend.transAxes, clip_on=False))
        ax_legend.text(0.25, y, diag, fontsize=fs-1, va='center', transform=ax_legend.transAxes)
    
    
    # panel (a) anchor = invisible axis covering the whole left block
    ax_a = fig.add_subplot(gs_main[0], frame_on=False)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.patch.set_alpha(0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    age_axes = fig.axes[-len(config.DIAGNOSTIC_CLASSES):] if not age_df.empty else []
    # --- C) panel labels block: use explicit first age axis ---
    ax_0 = age_axes[0] if len(age_axes) > 0 else None

    axes_list = [ax_a, ax_sex, ax_eyes] + ([ax_0] if ax_0 is not None else [])
    labels = ['A', 'B', 'C']

    for a, lbl in zip([ax_a, ax_sex, ax_eyes], ['A', 'B', 'C']):
        if a == ax_a:
            ax_a.text(0.05, 1, lbl, transform=ax_a.transAxes,
                fontsize=18, fontweight='normal', color='#000000',
                va='bottom', ha='left')
            ax_a.text(0.13, 1, 'Regional classification accuracy (AUC)', transform=ax_a.transAxes,
                fontsize=18, fontweight='normal', color='#000000', va='bottom', ha='left')
        else:
            a.text(-0.09, 1.02, lbl, transform=a.transAxes,
                fontsize=18, fontweight='normal', color='#000000',
                va='bottom', ha='left')
            a.text(-0.03, 1.02, {'B': 'Mahalanobis distance by sex', 'C': 'Mahalanobis distance by recording condition'}[lbl],
                transform=a.transAxes, fontsize=18, fontweight='normal', color='#000000', va='bottom', ha='left')
    # Save
    
    if save_path:
        fig.savefig(save_path, dpi=config.DPI_PNG, bbox_inches='tight', facecolor='white')
        svg_path = save_path.replace('.png', '.svg')
        fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
        pdf_path = save_path.replace('.png', '.pdf')
        fig.savefig(pdf_path, dpi=config.DPI_PNG, bbox_inches='tight', facecolor='white')
        
        print(f"\n💾 Saved: {save_path}")
    
    for d in displays:
        try:
            d.close()
        except:
            pass
    

        
    print("\n✅ Supplementary Fig. S16 complete!")
    return fig


def run_analysis(config: Config = CONFIG, save: bool = True, show_axes: bool = True):
    """Run analysis pipeline."""
    
    print("\n" + "="*60)
    print("🚀 Supplementary Fig. S16 analysis")
    print("="*60)
    
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    electrode_coords, electrode_to_region = load_koessler_atlas(config.ATLAS_CSV)
    df = load_data(config)
    
    features = [f for f in config.FEATURE_ORDER
                if f.lower() in df['feature'].str.lower().unique()]
    print(f"\n📊 Features: {features}")
    
    save_path = str(config.OUTPUT_DIR / 'Figure_S16.png') if save else None
    
    fig = create_figure4(df, features, electrode_coords, electrode_to_region,
                         config, save_path, show_axes=show_axes)
    
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zscore_table", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parent.parent / "supplementary"))
    a = ap.parse_args()
    run_analysis(Config(COMBINED_CSV_PATH=Path(a.zscore_table), OUTPUT_DIR=Path(a.out_dir), ATLAS_CSV=Path(a.atlas)), save=True, show_axes=True)
# %%
