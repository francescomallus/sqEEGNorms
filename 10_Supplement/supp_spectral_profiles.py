"""Supplementary Fig. S14: spectral deviation profiles by diagnostic group.

A to C  mean z-score (+- SEM) per band and feature of the reference and of the groups of each diagnostic category; D the same for
the external site (reference and ADHD, whole-brain scores from the site transfer); E mean absolute effect size per group;
F sample sizes. Stars: Benjamini-Hochberg q within the diagnostic category (external groups: over the 10 external tests).

Inputs:  all_diags_zscores_allrows.csv (diagnoses_zscore_table.py), statistical_comparisons.csv
         (group_comparisons_table.py), the folder with tdbrain_full_panel_zscores_*.csv (SiteTransfer/tdbrain_panel.py)
Outputs: <out>/Figure_S14.png/.pdf/.svg and external_vs_reference_stats.csv (the band-power tests of the external site)

Usage:
    python supp_spectral_profiles.py --zscore_table all_diags_zscores_allrows.csv --stats statistical_comparisons.csv --panel_dir results
"""
import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "8_Transdiagnostic_PostHoc_analyses"))
from external_vs_reference_stats import load_external_pooled, external_stats

DIAGNOSTIC_CATEGORIES = {
    'Neurodevelopmental': {
        'diagnoses': ['adhd', 'asd'],
        'display_names': {'adhd': 'ADHD', 'asd': 'ASD'},
        'colors': {'adhd': '#D9776A', 'asd': '#EBB1A6'},
        'palette': ['#FDBE85', '#FD8D3C', '#E6550D', '#A63603', '#7F2704']
    },
    'Neurocognitive': {
        'diagnoses': ['alzheimer', 'frontotemporaldementia'],
        'display_names': {'alzheimer': 'AD', 'frontotemporaldementia': 'FTD'},
        'colors': {'alzheimer': '#4C9A9A', 'frontotemporaldementia': '#9CCBC8'},
        'palette': ['#A1D99B', '#74C476', '#41AB5D', '#238B45', '#005A32']
    },
    'Psychiatric': {
        'diagnoses': ['anxiety', 'ptsd'],
        'display_names': {'anxiety': 'Anxiety', 'ptsd': 'PTSD'},
        'colors': {'anxiety': '#7B6BB0', 'ptsd': '#B9AFD9'},
        'palette': ['#BCBDDC', '#9E9AC8', '#807DBA', '#6A51A3', '#4A1486']
    }
}

REFERENCE_LABELS = ['reference']

REFERENCE_DISPLAY = 'Reference'

REFERENCE_COLOR = '#9AA3B2'

MAIN_FEATURES = ['delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db']

DERIVED_FEATURES = ['paf', 'oneoverf', 'oneoverfintercept', 
                    'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']

ALL_FEATURES = MAIN_FEATURES + DERIVED_FEATURES

FEATURE_SHORT = {
    'delta_db': 'δ',
    'theta_db': 'θ',
    'alpha_db': 'α',
    'beta_db': 'β',
    'gamma_db': 'γ',
    'paf': 'PAF',
    'oneoverf': '1/f',
    'oneoverfintercept': '1/f int',
    'theta_beta_ratio_log': 'θ/β',
    'theta_alpha_ratio_log': 'θ/α',
    'fast_slow_ratio_log': 'F/S'
}

MIN_N_PER_GROUP = 10

POOLING_STAT = 'mean'  # 'mean' or 'median' for pooling across regions

DPI_PNG = 600
SHOW_PLOTS = False


def bh_fdr(pvals):
    """
    Benjamini-Hochberg FDR correction.
    Manual implementation to avoid statsmodels dependency.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    
    # Handle NaN values
    valid_mask = ~np.isnan(pvals)
    if not valid_mask.any():
        return pvals
    
    valid_pvals = pvals[valid_mask]
    n_valid = len(valid_pvals)
    
    # Sort p-values and track original order
    order = np.argsort(valid_pvals)
    sorted_pvals = valid_pvals[order]
    
    # Compute BH adjusted p-values
    adjusted = np.zeros(n_valid)
    adjusted[-1] = sorted_pvals[-1]
    for i in range(n_valid - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], sorted_pvals[i] * n_valid / (i + 1))
    
    # Ensure monotonicity
    for i in range(1, n_valid):
        if adjusted[i] < adjusted[i - 1]:
            adjusted[i] = adjusted[i - 1]
    
    # Restore original order
    result_valid = np.zeros(n_valid)
    result_valid[order] = adjusted
    
    # Put back into full array
    result = np.full(n, np.nan)
    result[valid_mask] = result_valid
    
    return np.clip(result, 0, 1)


def rank_biserial(u, n1, n2):
    """Compute rank-biserial correlation from Mann-Whitney U."""
    if n1 * n2 == 0:
        return np.nan
    return (2.0 * u) / (n1 * n2) - 1.0


def cohens_d(x, y):
    """Compute Cohen's d effect size."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_std = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std


def mwu_test(x, y):
    """
    Perform Mann-Whitney U test with effect sizes.
    Returns: u, p, rank_biserial, cohens_d
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    
    if len(x) < MIN_N_PER_GROUP or len(y) < MIN_N_PER_GROUP:
        return np.nan, np.nan, np.nan, np.nan
    
    u, p = mannwhitneyu(x, y, alternative='two-sided')
    rb = rank_biserial(u, len(x), len(y))
    d = cohens_d(x, y)
    
    return u, p, rb, d


def stars_from_q(q):
    """Return significance stars from q-value (same as diagstats)."""
    if pd.isna(q):
        return ''
    if q < 0.001:
        return '***'
    if q < 0.01:
        return '**'
    if q < 0.05:
        return '*'
    return ''


def get_pooled_z_per_subject(df, diagnosis, feature, stat='mean'):
    """
    Get z-scores pooled across regions for a given diagnosis and feature.
    Returns mean/median z per subject.
    """
    # Handle reference group
    if diagnosis.lower() == 'reference':
        sub = df[df['diagnosis'].isin(REFERENCE_LABELS)]
    else:
        sub = df[df['diagnosis'] == diagnosis.lower()]
    
    sub = sub[sub['feature'] == feature.lower()]
    
    if sub.empty:
        return np.array([])
    
    # Pool across regions: mean/median per subject
    if stat == 'median':
        pooled = sub.groupby('subject')['z'].median().dropna()
    else:
        pooled = sub.groupby('subject')['z'].mean().dropna()
    
    return pooled.values


def get_reference_z(df, feature, stat='mean'):
    """Get pooled z-scores for reference population."""
    return get_pooled_z_per_subject(df, 'reference', feature, stat)


def setup_matplotlib():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': DPI_PNG,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 1.0,
    })


def clean_axis(ax):
    """Clean axis styling (similar to zplots)."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(left=True, bottom=True)
    ax.grid(False)


def save_fig(fig, basepath, formats=['png', 'pdf', 'svg']):
    """Save figure in multiple formats."""
    for fmt in formats:
        fig.savefig(f"{basepath}.{fmt}", dpi=DPI_PNG, facecolor='white', bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def _place_stars(ax, x, mean, sem, stars, color, pad, fontsize=12):
    """Stars sit just beyond the error bar, above positive bars and below negative bars."""
    if not stars:
        return
    if mean >= 0:
        ax.text(x, mean + sem + pad, stars, ha='center', va='bottom', fontsize=fontsize, color=color)
    else:
        ax.text(x, mean - sem - pad, stars, ha='center', va='top', fontsize=fontsize, color=color)


def plot_cross_category_summary(df, stats_df, output_dir, features=None):
    """
    Create summary figure comparing all diagnostic categories plus the external test (TDBRAIN).
    """
    if features is None:
        features = MAIN_FEATURES

    _rename = {'ext-REF': 'ext_ref', 'ext-ADHD': 'ext_adhd'}
    _rename_back = {v: k for k, v in _rename.items()}
    ext = {_rename[k]: v for k, v in load_external_pooled(PANEL_DIR, features).items()}
    ext_st = external_stats(df, {_rename_back[k]: v for k, v in ext.items()}, features)
    ext_st.to_csv(os.path.join(output_dir, 'external_vs_reference_stats.csv'), index=False)
    ext_st['group'] = ext_st['group'].map(_rename)
    adhd_color = DIAGNOSTIC_CATEGORIES['Neurodevelopmental']['colors']['adhd']
    EXT_DISPLAY = {'ext_ref': 'ext-REF', 'ext_adhd': 'ext-ADHD'}
    EXT_COLOR = {'ext_ref': '#E8890C', 'ext_adhd': '#BF4A26'}

    def mean_sem(a):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) == 0:
            return 0.0, 0.0
        return float(np.mean(a)), (float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)

    # ---- panels: list of (title, [(label, color, hatch, [(mean, sem, stars)...])]) ----
    panels = []
    ref_stats = [mean_sem(get_reference_z(df, f, POOLING_STAT)) + ('',) for f in features]
    for category, cat_info in DIAGNOSTIC_CATEGORIES.items():
        groups = [(REFERENCE_DISPLAY, REFERENCE_COLOR, None, ref_stats)]
        for diag in cat_info['diagnoses']:
            vals = []
            for f in features:
                m, s = mean_sem(get_pooled_z_per_subject(df, diag, f, POOLING_STAT))
                sub = stats_df[(stats_df['group1'] == diag) & (stats_df['group2'] == 'reference') & (stats_df['feature'] == f)]
                vals.append((m, s, sub['stars'].values[0] if not sub.empty else ''))
            groups.append((cat_info['display_names'][diag], cat_info['colors'][diag], None, vals))
        panels.append(({"Neurocognitive": "Dementia"}.get(category, category), groups))
    ext_groups = [(REFERENCE_DISPLAY, REFERENCE_COLOR, None, ref_stats)]
    for name in ('ext_ref', 'ext_adhd'):
        vals = []
        for f in features:
            m, s = mean_sem(ext[name].get(f, []))
            sub = ext_st[(ext_st['group'] == name) & (ext_st['feature'] == f)]
            vals.append((m, s, sub['stars'].values[0] if not sub.empty else ''))
        ext_groups.append((EXT_DISPLAY[name], EXT_COLOR[name], '//', vals))
    panels.append(('External test (TDBRAIN)', ext_groups))

    lo = min(m - s for _, gs_ in panels for _, _, _, v in gs_ for m, s, _ in v)
    hi = max(m + s for _, gs_ in panels for _, _, _, v in gs_ for m, s, _ in v)
    rng = max(hi - lo, 0.5)
    ylim = (min(lo, 0) - 0.12 * rng, max(hi, 0) + 0.12 * rng)
    pad = 0.03 * rng

    FW, FH = 16.0, 9.4
    fig = plt.figure(figsize=(FW, FH), facecolor='white')
    def rect(x, top, w, h): return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]
    def header(x, top, letter, title, lx=None):
        lx = (x - 1.15) if lx is None else lx
        fig.text(lx / FW, 1 - top / FH, letter, fontsize=18, color='#3a3a3a', va='top')
        fig.text((lx + 0.55) / FW, 1 - (top + 0.04) / FH, title, fontsize=14, color='#3a3a3a', va='top')
    XT = [1.4, 5.3, 9.2, 13.1]; PWT, TOP1, PHT = 2.55, 0.9, 3.0
    LA, LC = XT[0] - 1.15, XT[2] - 1.15   # letter columns of A and C, shared by E and F

    for idx, (title, groups) in enumerate(panels):
        ax = fig.add_axes(rect(XT[idx], TOP1 + 0.55, PWT, PHT))
        x = np.arange(len(features))
        n_groups = len(groups)
        width = 0.8 / n_groups
        for g_idx, (label, color, hatch, vals) in enumerate(groups):
            offset = width * (g_idx + 0.5 - n_groups / 2)
            means = [v[0] for v in vals]
            sems = [v[1] for v in vals]
            ax.bar(x + offset, means, width, yerr=sems, label=label, color=color,
                   alpha=0.7 if g_idx == 0 else 0.85, capsize=3, error_kw={'linewidth': 1},
                   edgecolor='white', linewidth=1, hatch=hatch)
            for i, (m, s, st) in enumerate(vals):
                _place_stars(ax, i + offset, m, s, st, color, pad)
        ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([FEATURE_SHORT.get(f, f) for f in features], fontsize=12.5, rotation=45, ha='right')
        ax.tick_params(axis='y', labelsize=12.5)
        ax.set_ylabel('Mean z-score (±SEM)', fontsize=12.5)
        header(XT[idx], TOP1, 'ABCD'[idx], title)
        ax.legend(loc='upper right', frameon=False, fontsize=11)
        ax.set_ylim(*ylim)
        clean_axis(ax)

    # =========================================================================
    # BOTTOM LEFT: mean absolute effect size per group (signed effects cancel across features)
    # =========================================================================
    TOP2, PHB = 5.2, 3.0
    ax_effect = fig.add_axes(rect(2.55, TOP2 + 0.55, (XT[1] + PWT) - 2.55, PHB))
    eff = []
    for category, cat_info in DIAGNOSTIC_CATEGORIES.items():
        for diag in cat_info['diagnoses']:
            r = []
            for f in features:
                sub = stats_df[(stats_df['group1'] == diag) & (stats_df['group2'] == 'reference') & (stats_df['feature'] == f)]
                if not sub.empty and not pd.isna(sub['rank_biserial'].values[0]):
                    r.append(abs(sub['rank_biserial'].values[0]))
            if r:
                eff.append((cat_info['display_names'][diag], cat_info['colors'][diag], None, r))
    for name in ('ext_ref', 'ext_adhd'):
        r = [abs(v) for v in ext_st[ext_st['group'] == name]['rank_biserial'].values if not pd.isna(v)]
        if r:
            eff.append((EXT_DISPLAY[name], EXT_COLOR[name], '//', r))
    y_pos = np.arange(len(eff))
    for i, (label, color, hatch, r) in enumerate(eff):
        ax_effect.barh(i, np.mean(r), color=color, alpha=0.85, edgecolor='white', linewidth=1, hatch=hatch)
        ax_effect.scatter(r, np.full(len(r), i), s=18, color='black', zorder=3)
    ax_effect.set_yticks(y_pos)
    ax_effect.set_yticklabels([e[0] for e in eff], fontsize=12.5)
    ax_effect.tick_params(axis='x', labelsize=12.5)
    ax_effect.set_xlabel('|Rank-biserial r| against the reference', fontsize=12.5)
    ax_effect.legend(handles=[Patch(facecolor='#9AA3B2', edgecolor='white', label='Mean of the features'), Line2D([], [], marker='o', ls='', color='black', ms=5, label='One feature')], loc='upper right', frameon=False, fontsize=12.5)
    header(2.55, TOP2, 'E', 'Effect size', lx=LA)
    ax_effect.set_xlim(0, 1.0)
    ax_effect.invert_yaxis()
    clean_axis(ax_effect)

    # =========================================================================
    # BOTTOM RIGHT: Sample size summary
    # =========================================================================
    ax_n = fig.add_axes(rect(10.0, TOP2 + 0.55, (XT[3] + PWT) - 10.0, PHB))
    ref_subjects = set()
    for label in REFERENCE_LABELS:
        ref_subjects.update(df[df['diagnosis'] == label]['subject'].unique())
    ns = [(REFERENCE_DISPLAY, len(ref_subjects), REFERENCE_COLOR, None)]
    for category, cat_info in DIAGNOSTIC_CATEGORIES.items():
        for diag in cat_info['diagnoses']:
            ns.append((cat_info['display_names'][diag], len(df[df['diagnosis'] == diag]['subject'].unique()),
                       cat_info['colors'][diag], None))
    for name in ('ext_ref', 'ext_adhd'):
        n_ext = max((len(v) for v in ext[name].values()), default=0)
        ns.append((EXT_DISPLAY[name], n_ext, EXT_COLOR[name], '//'))
    y_pos = np.arange(len(ns))
    for i, (label, n, color, hatch) in enumerate(ns):
        ax_n.barh(i, n, color=color, alpha=0.85, edgecolor='white', linewidth=1, hatch=hatch)
        ax_n.text(n + 5, i, f'n={n}', va='center', fontsize=12.5)
    ax_n.set_yticks(y_pos)
    ax_n.set_yticklabels([e[0] for e in ns], fontsize=12.5)
    ax_n.tick_params(axis='x', labelsize=12.5)
    ax_n.set_xlabel('Individuals', fontsize=12.5)
    header(10.0, TOP2, 'F', 'Sample size', lx=LC)
    ax_n.invert_yaxis()
    ax_n.set_xlim(0, max(e[1] for e in ns) * 1.2)
    clean_axis(ax_n)

    # every plot reaches the left limit of its column: the leftmost element of the vertical axis (label, or tick labels) sits 0.5 pt from it
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); dpi = fig.dpi
    def reach_left(ax, col_left_in):
        bb = ax.yaxis.get_tightbbox(rend); left_in = bb.x0 / dpi
        d = left_in - (col_left_in + 0.5 / 72)
        p = ax.get_position(); ax.set_position([p.x0 - d / FW, p.y0, p.width + d / FW, p.height])
    cols = [XT[0] - 1.15, XT[1] - 1.15, XT[2] - 1.15, XT[3] - 1.15]
    for k, axk in enumerate(fig.axes[:4]): reach_left(axk, cols[k])
    reach_left(ax_effect, cols[0]); reach_left(ax_n, cols[2])
    save_fig(fig, os.path.join(output_dir, 'Figure_S14'))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zscore_table", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--panel_dir", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "supplementary"))
    a = ap.parse_args()
    PANEL_DIR = a.panel_dir
    os.makedirs(a.out, exist_ok=True)
    setup_matplotlib()
    df = pd.read_csv(a.zscore_table)
    df.columns = [c.strip().lower() for c in df.columns]
    df['diagnosis'] = df['diagnosis'].astype(str).str.strip().str.lower()
    df['feature'] = df['feature'].astype(str).str.strip().str.lower()
    df['z'] = pd.to_numeric(df['z'], errors='coerce')
    plot_cross_category_summary(df, pd.read_csv(a.stats), a.out, features=MAIN_FEATURES)
