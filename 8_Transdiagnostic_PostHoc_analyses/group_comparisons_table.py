"""Group comparisons of the whole-brain z-scores: every diagnostic group against the reference and the pairs within each
diagnostic category.

Whole-brain z is the mean z over the regions of each individual and feature. Mann-Whitney U test (two-sided), rank-biserial
correlation and Cohen's d; Benjamini-Hochberg correction within each diagnostic category. This is the table behind
Supplementary Table S5, Fig. 5 and the group comparisons of Supplementary Figs S14 and S15.

Input:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py
Output: statistical_comparisons.csv

Usage:
    python group_comparisons_table.py --zscore_table all_diags_zscores_allrows.csv --out statistical_comparisons.csv
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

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

MAIN_FEATURES = ['delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db']

DERIVED_FEATURES = ['paf', 'oneoverf', 'oneoverfintercept', 
                    'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']

ALL_FEATURES = MAIN_FEATURES + DERIVED_FEATURES

MIN_N_PER_GROUP = 10

POOLING_STAT = 'mean'  # 'mean' or 'median' for pooling across regions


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


def compute_all_comparisons(df, features=None, stat='mean'):
    """
    Compute all pairwise comparisons:
    1. Each diagnosis vs Reference
    2. Within-category pairwise comparisons
    
    Returns DataFrame with statistics.
    """
    if features is None:
        features = ALL_FEATURES
    
    results = []
    
    for category, cat_info in DIAGNOSTIC_CATEGORIES.items():
        diagnoses = cat_info['diagnoses']
        display_names = cat_info['display_names']
        
        for feature in features:
            # 1. Each diagnosis vs Reference
            ref_z = get_reference_z(df, feature, stat)
            
            for diag in diagnoses:
                diag_z = get_pooled_z_per_subject(df, diag, feature, stat)
                
                if len(diag_z) >= MIN_N_PER_GROUP and len(ref_z) >= MIN_N_PER_GROUP:
                    u, p, rb, d = mwu_test(diag_z, ref_z)
                    results.append({
                        'category': category,
                        'comparison_type': 'vs_reference',
                        'group1': diag,
                        'group2': 'reference',
                        'display1': display_names[diag],
                        'display2': REFERENCE_DISPLAY,
                        'feature': feature,
                        'n1': len(diag_z),
                        'n2': len(ref_z),
                        'mean1': np.nanmean(diag_z),
                        'mean2': np.nanmean(ref_z),
                        'std1': np.nanstd(diag_z, ddof=1),
                        'std2': np.nanstd(ref_z, ddof=1),
                        'median1': np.nanmedian(diag_z),
                        'median2': np.nanmedian(ref_z),
                        'u': u,
                        'p': p,
                        'rank_biserial': rb,
                        'cohens_d': d
                    })
            
            # 2. Within-category pairwise
            if len(diagnoses) >= 2:
                for d1, d2 in combinations(diagnoses, 2):
                    z1 = get_pooled_z_per_subject(df, d1, feature, stat)
                    z2 = get_pooled_z_per_subject(df, d2, feature, stat)
                    
                    if len(z1) >= MIN_N_PER_GROUP and len(z2) >= MIN_N_PER_GROUP:
                        u, p, rb, d_eff = mwu_test(z1, z2)
                        results.append({
                            'category': category,
                            'comparison_type': 'within_category',
                            'group1': d1,
                            'group2': d2,
                            'display1': display_names[d1],
                            'display2': display_names[d2],
                            'feature': feature,
                            'n1': len(z1),
                            'n2': len(z2),
                            'mean1': np.nanmean(z1),
                            'mean2': np.nanmean(z2),
                            'std1': np.nanstd(z1, ddof=1),
                            'std2': np.nanstd(z2, ddof=1),
                            'median1': np.nanmedian(z1),
                            'median2': np.nanmedian(z2),
                            'u': u,
                            'p': p,
                            'rank_biserial': rb,
                            'cohens_d': d_eff
                        })
    
    stats_df = pd.DataFrame(results)
    
    if stats_df.empty:
        return stats_df
    
    # Apply BH-FDR correction per category (same as diagstats)
    stats_df['q'] = np.nan
    for cat in stats_df['category'].unique():
        mask = stats_df['category'] == cat
        pvals = stats_df.loc[mask, 'p'].values
        qvals = bh_fdr(pvals)
        stats_df.loc[mask, 'q'] = qvals
    
    stats_df['stars'] = stats_df['q'].apply(stars_from_q)
    
    return stats_df

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zscore_table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.zscore_table)
    df.columns = [c.strip().lower() for c in df.columns]
    df['diagnosis'] = df['diagnosis'].astype(str).str.strip().str.lower()
    df['feature'] = df['feature'].astype(str).str.strip().str.lower()
    df['z'] = pd.to_numeric(df['z'], errors='coerce')
    stats_df = compute_all_comparisons(df, features=ALL_FEATURES, stat=POOLING_STAT)
    stats_df.to_csv(a.out, index=False)
    print(f"saved {a.out}: {len(stats_df)} comparisons, {int((stats_df['q'] < 0.05).sum())} with q < 0.05")
