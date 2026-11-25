"""Group comparisons of the whole-brain z-scores of each diagnostic group.

Each subject's z-scores are averaged over regions and recordings; every group is compared with the reference with a
two-sided Mann-Whitney U test (rank-biserial effect size), and the two groups of each diagnostic category with each
other. P-values are corrected with the Benjamini-Hochberg procedure within each diagnostic category. The Mahalanobis
distance of each group from the reference, and between the two groups of each category, is computed on the shared features.

Inputs:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py
Outputs: <out_dir>/statistical_results.csv, mahalanobis_vs_reference.csv, mahalanobis_within_category.csv

Usage:
    python group_comparison.py --zscore_table diagnoses_stats_results/tables/all_diags_zscores_allrows.csv \
        --out_dir group_comparison
"""

import argparse
from pathlib import Path

import numpy as np

import group_stats as stats_utils
from group_config import Config, compute_subject_averaged_zscores, load_real_data

PERMUTATION_RANDOM_STATE = 42


def save_csvs(config, stats_df, mahal_ref_df, mahal_within_df):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if stats_df is not None and not stats_df.empty:
        stats_df.to_csv(config.OUTPUT_DIR / 'statistical_results.csv', index=False)
        print(f"Statistical results saved ({len(stats_df)} comparisons)")
    else:
        print("stats_df is empty, skipping statistical_results.csv")

    if mahal_ref_df is not None and not mahal_ref_df.empty:
        mahal_ref_df.to_csv(config.OUTPUT_DIR / 'mahalanobis_vs_reference.csv', index=False)
        print(f"mahalanobis_vs_reference.csv saved ({len(mahal_ref_df)} rows)")
    else:
        print("mahal_ref_df is empty, skipping mahalanobis_vs_reference.csv")

    if mahal_within_df is not None and not mahal_within_df.empty:
        mahal_within_df.to_csv(config.OUTPUT_DIR / 'mahalanobis_within_category.csv', index=False)
        print(f"mahalanobis_within_category.csv saved ({len(mahal_within_df)} rows)")
    else:
        print("mahal_within_df is empty, skipping mahalanobis_within_category.csv")


def run_analysis(config):
    features = config.FEATURE_ORDER

    df = load_real_data(config)
    if df.empty:
        print("Could not load data")
        return None

    for col in ['diagnosis', 'feature', 'subject', 'sex', 'eyes', 'site', 'region']:
        if col in df.columns:
            df[col] = df[col].astype('category')

    raw_df = df
    raw_df['diagnosis_display'] = raw_df['diagnosis'].map(config.DIAGNOSIS_MAP).astype('category')
    avg_df = compute_subject_averaged_zscores(df, stat=config.POOLING_STAT, config=config)

    available_features = [f for f in features if f in avg_df['feature'].unique()]
    print(f"\nAvailable features: {available_features}")

    stats_df = stats_utils.compute_all_statistics(avg_df, available_features, config)
    print("\nSignificant findings (q < 0.05):")
    sig = stats_df[stats_df['q'] < 0.05][['group1', 'group2', 'feature', 'r', 'stars']]
    print(sig.to_string() if not sig.empty else "   No significant findings")

    mahal_ref_df = stats_utils.compute_mahalanobis_distances_pairwise(
        avg_df, available_features, config, use_all_rows=False)
    mahal_within_df = stats_utils.compute_mahalanobis_within_category(
        avg_df, available_features, config, use_all_rows=False)

    save_csvs(config, stats_df, mahal_ref_df, mahal_within_df)
    return stats_df, mahal_ref_df, mahal_within_df


def main():
    parser = argparse.ArgumentParser(description="Group comparisons of the whole-brain z-scores")
    parser.add_argument('--zscore_table', required=True, help="all_diags_zscores_allrows.csv")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    args = parser.parse_args()

    np.random.seed(PERMUTATION_RANDOM_STATE)
    config = Config(COMBINED_CSV_PATH=Path(args.zscore_table), OUTPUT_DIR=Path(args.out_dir))
    run_analysis(config)


if __name__ == "__main__":
    main()
