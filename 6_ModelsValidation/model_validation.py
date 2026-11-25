"""Global performance summary of the trained normative models.

For each key metric (z-score mean and SD, skewness, kurtosis, normality statistic, R2, RMSE, MSE, BIC), the
distribution across the models of the held-out and training values and of their difference (gap = training minus
held-out).

Input:  ALL_features_SHASH_evaluation_aggregated.csv from zscores.py
        (columns Category, Metric, Value, Value_train, feature, formula)
Output: <out_dir>/global_summary.csv

Usage:
    python model_validation.py --metrics_csv valmetrics/ALL_features_SHASH_evaluation_aggregated.csv \\
        --out_dir evaluation
"""

import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description="Global performance summary of the trained models")
parser.add_argument('--metrics_csv', required=True, help="ALL_features_SHASH_evaluation_aggregated.csv")
parser.add_argument('--out_dir', required=True, help="Output directory")
args = parser.parse_args()

CSV_PATH = args.metrics_csv
OUT_DIR = Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
df['Value_train'] = pd.to_numeric(df['Value_train'], errors='coerce')


gdf = df[~df['Metric'].isin(['MAE', 'MAPE'])].copy()


gdf['gap'] = gdf['Value_train'] - gdf['Value']

n_features = gdf['feature'].nunique()
n_valid_test = gdf[(gdf['Category']=='GAMLSS') & (gdf['Metric']=='Z_Scores_Mean') & gdf['Value'].notna()]['feature'].nunique()
n_valid_train = gdf[(gdf['Category']=='GAMLSS') & (gdf['Metric']=='Z_Scores_Mean') & gdf['Value_train'].notna()]['feature'].nunique()

print(f"Loaded {len(gdf)} rows, {n_features} features")
print(f"  Valid test: {n_valid_test}/{n_features} | Valid train: {n_valid_train}/{n_features}")
print(f"  Formulas: {gdf[['feature','formula']].drop_duplicates()['formula'].value_counts().to_dict()}")


print("\n" + "=" * 80)
print("1. GLOBAL PERFORMANCE SUMMARY")
print("=" * 80)

KEY_METRICS = ['Z_Scores_Mean', 'Z_Scores_SD', 'Skewness', 'Kurtosis',
               'Normality_Test_Statistic', 'R_Squared', 'RMSE', 'MSE', 'BIC']

rows = []
for metric in KEY_METRICS:
    sub = gdf[gdf['Metric'] == metric]
    vtest = sub['Value'].dropna()
    vtrain = sub['Value_train'].dropna()
    gap = sub['gap'].dropna()
    test_iqr = vtest.quantile(0.75) - vtest.quantile(0.25)
    train_iqr = vtrain.quantile(0.75) - vtrain.quantile(0.25)
    gap_iqr = gap.quantile(0.75) - gap.quantile(0.25)

    rows.append({
        'Metric': metric,
        'n_test': len(vtest), 'n_train': len(vtrain),
        'test_mean': vtest.mean(), 'test_median': vtest.median(), 'test_sd': vtest.std(),
        'train_mean': vtrain.mean(), 'train_median': vtrain.median(), 'train_sd': vtrain.std(),
        'gap_mean': gap.mean(), 'gap_median': gap.median(),
        '|gap|_mean': gap.abs().mean(), '|gap|_p95': gap.abs().quantile(0.95),
        'test_iqr': test_iqr, 'train_iqr': train_iqr, 'gap_iqr': gap_iqr,
    })

summary = pd.DataFrame(rows)


for _, r in summary.iterrows():
    m = r['Metric']
    print(f"\n  {m}:")
    print(f"    Train: {r['train_median']:+.4f} ± {r['train_sd']:.4f} IQR={r['train_iqr']:.4f} (n={int(r['n_train'])})")
    print(f"    Test:  {r['test_median']:+.4f} ± {r['test_sd']:.4f} IQR={r['test_iqr']:.4f} (n={int(r['n_test'])})")
    print(f"    Gap:   {r['gap_median']:+.4f}  IQR={r['gap_iqr']:.4f}  |gap|={r['|gap|_mean']:.4f}  P95={r['|gap|_p95']:.4f}")

summary.to_csv(OUT_DIR / 'global_summary.csv', index=False)
