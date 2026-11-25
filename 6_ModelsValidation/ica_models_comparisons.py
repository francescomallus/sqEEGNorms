"""Comparison of the standard and ICA preprocessing pipelines on the model evaluation metrics.

For every model and metric, the held-out values of the two pipelines are paired. Each metric is tested with a
two-sided Mann-Whitney U test (Benjamini-Hochberg corrected over metrics), with Cohen's d and the mean
difference relative to a practical threshold per metric group; a metric counts as similar when the difference
is not significant, or negligible and below half of the threshold.

Inputs:  ALL_features_SHASH_evaluation_aggregated.csv of the standard run and of the ICA run
         (valmetrics/ and valmetrics/ICA/ from zscores.py)
Output:  <out_dir>/ica_comparison_tests.csv

Usage:
    python ica_models_comparisons.py --valmetrics_dir valmetrics --out_dir ica_comparison
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import levene, mannwhitneyu
from statsmodels.stats.multitest import multipletests

parser = argparse.ArgumentParser(description="Compare standard and ICA model evaluation metrics")
parser.add_argument('--valmetrics_dir', required=True, help="Standard valmetrics directory; the ICA results are in its ICA subfolder")
parser.add_argument('--out_dir', required=True, help="Output directory")
args = parser.parse_args()

NOICA_CSV = f'{args.valmetrics_dir}/ALL_features_SHASH_evaluation_aggregated.csv'
ICA_CSV = f'{args.valmetrics_dir}/ICA/ALL_features_SHASH_evaluation_aggregated.csv'

OUT_DIR = Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_GROUPS = {
    'Z-score calibration': {
        'metrics': ['Z_Scores_Mean', 'Z_Scores_SD'],
        'threshold': 0.01, 'priority': 1,
    },
    'ML performance': {
        'metrics': ['R_Squared', 'MSE', 'RMSE', 'Mean_Error'],
        'threshold': 0.05, 'priority': 1,
    },
    'Distribution shape': {
        'metrics': ['Skewness', 'Kurtosis', 'Normality_Test_Statistic'],
        'threshold': 0.1, 'priority': 2,
    },
    'Information criteria': {
        'metrics': ['AIC', 'BIC'],
        'threshold': 10.0, 'priority': 3,
    },
}

def get_threshold(metric):
    for g in METRIC_GROUPS.values():
        if metric in g['metrics']:
            return g['threshold']
    return 1.0

def get_priority(metric):
    for g in METRIC_GROUPS.values():
        if metric in g['metrics']:
            return g['priority']
    return 4


print("=" * 80)
print("ICA vs NON-ICA COMPARISON")
print("=" * 80)

df_noica = pd.read_csv(NOICA_CSV)
df_ica = pd.read_csv(ICA_CSV)

for df in [df_noica, df_ica]:
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
    df['Value_train'] = pd.to_numeric(df['Value_train'], errors='coerce')


df_noica = df_noica[~df_noica['Metric'].isin(['MAE', 'MAPE'])].copy()
df_ica = df_ica[~df_ica['Metric'].isin(['MAE', 'MAPE'])].copy()

print(f"Non-ICA: {len(df_noica)} rows, {df_noica['feature'].nunique()} features")
print(f"ICA:     {len(df_ica)} rows, {df_ica['feature'].nunique()} features")


merged = df_noica[['feature', 'Metric', 'Value']].merge(
    df_ica[['feature', 'Metric', 'Value']],
    on=['feature', 'Metric'], suffixes=('_noica', '_ica'), how='inner')

merged['diff'] = merged['Value_ica'] - merged['Value_noica']
merged['diff_rel'] = np.where(
    merged['Value_noica'].abs() > 1e-10,
    merged['diff'] / merged['Value_noica'].abs() * 100, np.nan)

print(f"Matched pairs: {len(merged)}")


print("\n" + "=" * 80)
print("MANN-WHITNEY U TESTS (non-ICA as reference)")
print("=" * 80)

results = []
for metric in sorted(merged['Metric'].unique()):
    sub = merged[merged['Metric'] == metric].dropna(subset=['Value_noica', 'Value_ica'])
    v_noica = sub['Value_noica'].values
    v_ica = sub['Value_ica'].values
    n = len(sub)

    if n < 5:
        continue

    threshold = get_threshold(metric)


    mean_diff = np.mean(v_ica - v_noica)
    median_diff = np.median(v_ica - v_noica)


    try:
        mwu_stat, mwu_p = mannwhitneyu(v_ica, v_noica, alternative='two-sided')
    except:
        mwu_stat, mwu_p = np.nan, np.nan


    try:
        _, lev_p = levene(v_ica, v_noica)
    except:
        lev_p = np.nan


    pooled_sd = np.sqrt(((n-1)*np.std(v_ica, ddof=1)**2 + (n-1)*np.std(v_noica, ddof=1)**2) / (2*n - 2))
    cohens_d = mean_diff / pooled_sd if pooled_sd > 0 else np.nan


    ad = abs(cohens_d) if np.isfinite(cohens_d) else 0
    if ad < 0.2:   effect = 'Negligible'
    elif ad < 0.5: effect = 'Small'
    elif ad < 0.8: effect = 'Medium'
    else:          effect = 'Large'


    practical = abs(mean_diff) / threshold if threshold > 0 else np.nan

    results.append({
        'metric': metric, 'priority': get_priority(metric), 'n': n,
        'noica_mean': np.mean(v_noica), 'ica_mean': np.mean(v_ica),
        'mean_diff': mean_diff, 'median_diff': median_diff,
        'noica_sd': np.std(v_noica, ddof=1), 'ica_sd': np.std(v_ica, ddof=1),
        'mwu_p': mwu_p, 'levene_p': lev_p,
        'cohens_d': cohens_d, 'effect': effect,
        'practical': practical, 'threshold': threshold,
    })

rdf = pd.DataFrame(results).sort_values(['priority', 'metric'])


mask = rdf['mwu_p'].notna()
rdf['mwu_p_fdr'] = np.nan
if mask.sum() > 0:
    rdf.loc[mask, 'mwu_p_fdr'] = multipletests(rdf.loc[mask, 'mwu_p'], method='fdr_bh')[1]

rdf['sig_raw'] = rdf['mwu_p'] < 0.05
rdf['sig_fdr'] = rdf['mwu_p_fdr'] < 0.05


rdf['similar'] = ~rdf['sig_fdr'] | ((rdf['cohens_d'].abs() < 0.2) & (rdf['practical'] < 0.5))


print(f"\n{'Metric':<28s} {'n':>4s} {'MeanDiff':>10s} {'MWU p':>10s} {'FDR p':>10s} "
      f"{'d':>7s} {'Effect':>12s} {'Pract':>6s} {'Verdict':>10s}")
print("-" * 110)
for _, r in rdf.iterrows():
    sig = '***' if r['sig_fdr'] else 'ns'
    verdict = 'Similar' if r['similar'] else 'DIFF'
    print(f"  {r['metric']:<26s} {r['n']:4d} {r['mean_diff']:+10.5f} "
          f"{r['mwu_p']:10.4f} {r['mwu_p_fdr']:10.4f} "
          f"{r['cohens_d']:+7.3f} {r['effect']:>12s} {r['practical']:6.2f}x {verdict:>10s} {sig}")


print("\n" + "=" * 80)
print("SUMMARY BY PRIORITY")
print("=" * 80)

for p in [1, 2, 3]:
    sub = rdf[rdf['priority'] == p]
    if sub.empty:
        continue
    n_sim = sub['similar'].sum()
    n_tot = len(sub)
    print(f"\n  Priority {p}: {n_sim}/{n_tot} metrics show similar distributions ({n_sim/n_tot*100:.0f}%)")
    for _, r in sub.iterrows():
        icon = 'PASS' if r['similar'] else 'WARN'
        print(f"    [{icon}] {r['metric']:25s}: d={r['cohens_d']:+.3f} ({r['effect']}), "
              f"p_fdr={r['mwu_p_fdr']:.4f}, practical={r['practical']:.2f}x")


n_similar_total = rdf['similar'].sum()
print(f"\n  Overall: {n_similar_total}/{len(rdf)} metrics similar ({n_similar_total/len(rdf)*100:.0f}%)")

p1 = rdf[rdf['priority'] == 1]
p1_rate = p1['similar'].mean() * 100
if p1_rate >= 80:
    print(f"\n  CONCLUSION: ICA introduces MINIMAL impact on critical metrics ({p1_rate:.0f}% similar)")
elif p1_rate >= 60:
    print(f"\n  CONCLUSION: ICA introduces SMALL but acceptable differences ({p1_rate:.0f}% similar)")
else:
    print(f"\n  CONCLUSION: ICA introduces SUBSTANTIAL differences ({p1_rate:.0f}% similar)")

rdf.to_csv(OUT_DIR / 'ica_comparison_tests.csv', index=False)


print(f"\nSaved: {OUT_DIR / 'ica_comparison_tests.csv'}")
