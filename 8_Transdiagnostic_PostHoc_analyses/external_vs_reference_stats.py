"""Whole-brain comparison of the external site's held-out reference individuals and ADHD group with the held-out reference
of the main sites: Mann-Whitney test per feature, rank-biserial correlation and Cohen's d, Benjamini-Hochberg correction
over all tests.

Whole-brain z is the mean z over the regions of each individual and feature. Calibration individuals of the external site
are excluded (they set the site offsets).

Inputs:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py; tdbrain_full_panel_zscores_*.csv from
         SiteTransfer/tdbrain_panel.py
Output:  external_vs_reference_stats_all11.csv

Usage:
    python external_vs_reference_stats.py --zscore_table all_diags_zscores_allrows.csv --panel_dir results --out external_vs_reference_stats_all11.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from group_stats import bh_fdr, mwu_test, stars_from_q

FEATURES = ['delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db', 'paf', 'oneoverf', 'oneoverfintercept',
            'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']


def cohens_d(x, y):
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std


def load_external_pooled(panel_dir, features=FEATURES):
    parts = []
    for f in sorted(glob.glob(os.path.join(panel_dir, 'tdbrain_full_panel_zscores_*.csv'))):
        d = pd.read_csv(f, usecols=['subject', 'feature', 'affected', 'is_reference', 'is_calibration', 'z_score', 'feature_type'])
        parts.append(d.dropna(subset=['z_score']))
    d = pd.concat(parts, ignore_index=True)
    d['feature_type'] = d['feature_type'].str.lower()
    ref = d[d['is_reference'].astype(bool) & ~d['is_calibration'].astype(bool)]
    adhd = d[d['affected'] == 'adhd']
    out = {}
    for name, sub in (('ext-REF', ref), ('ext-ADHD', adhd)):
        pooled = sub.groupby(['feature_type', 'subject'])['z_score'].mean()
        out[name] = {ft: pooled.loc[ft].values for ft in features if ft in pooled.index.get_level_values(0)}
    return out


def external_stats(df, ext, features=FEATURES):
    rows = []
    for name in ('ext-REF', 'ext-ADHD'):
        for ft in features:
            x = ext[name].get(ft, np.array([]))
            ref_z = df[(df['diagnosis'] == 'reference') & (df['feature'] == ft)].groupby('subject')['z'].mean().dropna().values
            u, p, rb = mwu_test(x, ref_z)
            rows.append({'group': name, 'feature': ft, 'n': len(x), 'p': p, 'rank_biserial': rb, 'cohens_d': cohens_d(x, ref_z)})
    out = pd.DataFrame(rows)
    out['q'] = bh_fdr(out['p'].values)
    out['stars'] = out['q'].apply(stars_from_q)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zscore_table", required=True)
    ap.add_argument("--panel_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", choices=["all11", "bands"], default="all11", help="all11: the 11 features (BH over 22 tests); bands: the five band powers (BH over 10 tests)")
    a = ap.parse_args()
    df = pd.read_csv(a.zscore_table)
    df.columns = [c.strip().lower() for c in df.columns]
    df['diagnosis'] = df['diagnosis'].astype(str).str.strip().str.lower()
    df['feature'] = df['feature'].astype(str).str.strip().str.lower()
    df['z'] = pd.to_numeric(df['z'], errors='coerce')
    feats = FEATURES if a.features == 'all11' else FEATURES[:5]
    external_stats(df, load_external_pooled(a.panel_dir, feats), feats).to_csv(a.out, index=False)
    print("saved", a.out)
