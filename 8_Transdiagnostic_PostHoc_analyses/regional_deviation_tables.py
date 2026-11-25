"""Regional deviation table: z-scores of each diagnosis against the reference, per region and feature.

Mann-Whitney U test (two-sided) and rank-biserial correlation for every diagnosis x region x feature cell with at
least 5 individuals in both groups; Benjamini-Hochberg correction across all cells.

Input:  all_diags_zscores_unique.csv from diagnoses_zscore_table.py
Output: regional_deviation_summary.csv

Usage:
    python regional_deviation_tables.py --zscore_table all_diags_zscores_unique.csv --out regional_deviation_summary.csv
"""
import argparse
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DIAGS = ['adhd', 'asd', 'alzheimer', 'frontotemporaldementia', 'anxiety', 'ptsd']
DIAG_DISPLAY = {'adhd': 'ADHD', 'asd': 'ASD', 'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD',
                'anxiety': 'Anxiety', 'ptsd': 'PTSD', 'reference': 'Reference'}
FEATURES = ['paf', 'oneoverf', 'oneoverfintercept', 'delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db',
            'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']
FEAT_DISPLAY = {'paf': 'PAF', 'oneoverf': '1/f slope', 'oneoverfintercept': '1/f int.', 'delta_db': 'δ [dB]',
                'theta_db': 'θ [dB]', 'alpha_db': 'α [dB]', 'beta_db': 'β [dB]', 'gamma_db': 'γ [dB]',
                'theta_beta_ratio_log': 'θ/β', 'theta_alpha_ratio_log': 'θ/α', 'fast_slow_ratio_log': 'F/S'}


def build_table(df):
    df_filt = df[df['feature'].isin(FEATURES)].copy()
    ref = df_filt[df_filt['diagnosis'] == 'reference']
    results = []
    for diag in DIAGS:
        diag_data = df_filt[df_filt['diagnosis'] == diag]
        if len(diag_data) == 0:
            continue
        for region in sorted(diag_data['region'].unique()):
            for feature in FEATURES:
                d = diag_data[(diag_data['region'] == region) & (diag_data['feature'] == feature)]['z'].dropna()
                r = ref[(ref['region'] == region) & (ref['feature'] == feature)]['z'].dropna()
                if len(d) < 5 or len(r) < 5:
                    continue
                u_stat, p_val = stats.mannwhitneyu(d, r, alternative='two-sided')
                n1, n2 = len(d), len(r)
                rb = (2 * u_stat) / (n1 * n2) - 1
                results.append({
                    'diagnosis': DIAG_DISPLAY.get(diag, diag),
                    'region': region,
                    'feature': FEAT_DISPLAY.get(feature, feature),
                    'feature_key': feature,
                    'n_diag': n1,
                    'n_ref': n2,
                    'median_z_diag': d.median(),
                    'mean_z_diag': d.mean(),
                    'std_z_diag': d.std(),
                    'median_z_ref': r.median(),
                    'mean_z_ref': r.mean(),
                    'std_z_ref': r.std(),
                    'rank_biserial': rb,
                    'p': p_val,
                })
    out = pd.DataFrame(results)
    out['q'] = multipletests(out['p'], method='fdr_bh')[1]
    out['sig'] = ''
    out.loc[out['q'] < 0.05, 'sig'] = '*'
    out.loc[out['q'] < 0.01, 'sig'] = '**'
    out.loc[out['q'] < 0.001, 'sig'] = '***'
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zscore_table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.zscore_table)
    print(f"Loaded: {df.shape[0]} rows, {df['subject'].nunique()} subjects")
    out = build_table(df)
    out.to_csv(a.out, index=False)
    print(f"Saved: {a.out}  shape {out.shape}")
    for d in out['diagnosis'].unique():
        print(f"  {d}: {(out[out['diagnosis'] == d]['q'] < 0.05).sum()}/{(out['diagnosis'] == d).sum()} significant")
