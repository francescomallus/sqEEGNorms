"""Group statistics: Mann-Whitney tests with rank-biserial effect sizes and Benjamini-Hochberg correction within each diagnostic
category, and Mahalanobis distances from the reference."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from scipy.stats import mannwhitneyu

from group_config import Config


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals

    valid_mask = ~np.isnan(pvals)
    if not valid_mask.any():
        return pvals

    valid_pvals = pvals[valid_mask]
    n_valid = len(valid_pvals)

    order = np.argsort(valid_pvals)
    sorted_pvals = valid_pvals[order]

    adjusted = np.zeros(n_valid)
    adjusted[-1] = sorted_pvals[-1]
    for i in range(n_valid - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], sorted_pvals[i] * n_valid / (i + 1))

    for i in range(1, n_valid):
        if adjusted[i] < adjusted[i - 1]:
            adjusted[i] = adjusted[i - 1]

    result_valid = np.zeros(n_valid)
    result_valid[order] = adjusted

    result = np.full(n, np.nan)
    result[valid_mask] = result_valid

    return np.clip(result, 0, 1)


def rank_biserial(u: float, n1: int, n2: int) -> float:
    if n1 * n2 == 0:
        return np.nan
    return (2.0 * u) / (n1 * n2) - 1.0


def mwu_test(x: np.ndarray, y: np.ndarray, min_n: int = 10) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) < min_n or len(y) < min_n:
        return np.nan, np.nan, np.nan

    u, p = mannwhitneyu(x, y, alternative='two-sided')
    rb = rank_biserial(u, len(x), len(y))

    return u, p, rb


def stars_from_q(q: float) -> str:
    if pd.isna(q):
        return ''
    if q < 0.001:
        return '***'
    if q < 0.01:
        return '**'
    if q < 0.05:
        return '*'
    return ''


def get_feature_data(avg_df: pd.DataFrame, feature: str, diagnosis: str,
                     config: Config = None) -> np.ndarray:
    mask = (avg_df['feature'] == feature.lower()) & (avg_df['diagnosis_display'] == diagnosis)
    return avg_df.loc[mask, 'z_avg'].dropna().values


def compute_all_statistics(avg_df: pd.DataFrame, features: List[str],
                           config: Config = None) -> pd.DataFrame:
    print("📈 Computing statistical comparisons...")

    results = []

    for category, (d1, d2) in config.WITHIN_CATEGORY_PAIRS.items():
        for feature in features:
            ref_data = get_feature_data(avg_df, feature, 'Reference', config)

            for diag in (d1, d2):
                diag_data = get_feature_data(avg_df, feature, diag, config)
                u, p, rb = mwu_test(diag_data, ref_data, config.MIN_N_PER_GROUP)

                results.append({
                    'category': category,
                    'comparison_type': 'vs_reference',
                    'group1': diag, 'group2': 'Reference',
                    'feature': feature, 'n1': len(diag_data), 'n2': len(ref_data),
                    'u': u, 'p': p, 'r': rb
                })

            data1 = get_feature_data(avg_df, feature, d1, config)
            data2 = get_feature_data(avg_df, feature, d2, config)
            u, p, rb = mwu_test(data1, data2, config.MIN_N_PER_GROUP)

            results.append({
                'category': category,
                'comparison_type': 'within_category',
                'group1': d1, 'group2': d2, 'feature': feature,
                'n1': len(data1), 'n2': len(data2),
                'u': u, 'p': p, 'r': rb
            })

    stats_df = pd.DataFrame(results)

    if stats_df.empty:
        return stats_df

    stats_df['q'] = np.nan
    for category in stats_df['category'].unique():
        mask = stats_df['category'] == category
        pvals = stats_df.loc[mask, 'p'].values
        qvals = bh_fdr(pvals)
        stats_df.loc[mask, 'q'] = qvals

    stats_df['stars'] = stats_df['q'].apply(stars_from_q)

    print(f"✔️ Computed {len(stats_df)} comparisons across {stats_df['category'].nunique()} categories")
    print(f"✔️ Significant (q < 0.05): {(stats_df['q'] < 0.05).sum()}")

    return stats_df


def prepare_multivariate_data_pairwise(df, diag1, diag2, features, config=None, use_all_rows=False):
    """
    Pivot data for PAIRWISE comparison using only shared features.
    KEY DIFFERENCE: Only uses features available for BOTH diagnoses.
    """
    print(f"📊 Preparing pairwise data: {diag1} vs {diag2}...")


    diag1_internal = [k for k, v in config.DIAGNOSIS_MAP.items() if v == diag1][0]
    diag2_internal = [k for k, v in config.DIAGNOSIS_MAP.items() if v == diag2][0]


    feats1 = set(df[df['diagnosis'] == diag1_internal]['feature'].unique())
    feats2 = set(df[df['diagnosis'] == diag2_internal]['feature'].unique())
    shared_features = [f for f in features if f in feats1 and f in feats2]

    if not shared_features:
        print(f"   ⚠️ No shared features between {diag1} and {diag2}")
        return pd.DataFrame(), []

    print(f"   Shared features ({len(shared_features)}): {shared_features}")


    df_filtered = df[
        (df['diagnosis'].isin([diag1_internal, diag2_internal])) &
        (df['feature'].isin(shared_features))
    ].copy()

    if 'diagnosis_display' not in df_filtered.columns:
        df_filtered['diagnosis_display'] = df_filtered['diagnosis'].map(config.DIAGNOSIS_MAP)


    if use_all_rows and 'z' in df_filtered.columns:
        value_col = 'z'
        df_filtered['obs_id'] = df_filtered.groupby(['subject', 'diagnosis', 'feature']).cumcount()
        wide_df = df_filtered.pivot_table(
            index=['subject', 'diagnosis_display', 'obs_id'],
            columns='feature', values=value_col, aggfunc='first'
        ).reset_index()
    else:
        value_col = 'z_avg'
        wide_df = df_filtered.pivot_table(
            index=['subject', 'diagnosis_display'],
            columns='feature', values=value_col, aggfunc='first'
        ).reset_index()


    wide_df = wide_df.dropna(subset=shared_features)

    diag_counts = wide_df['diagnosis_display'].value_counts()
    print(f"   Final: {len(wide_df)} obs × {len(shared_features)} features")
    print(f"   {diag1}: {diag_counts.get(diag1, 0)}, {diag2}: {diag_counts.get(diag2, 0)}")

    return wide_df, shared_features


def compute_mahalanobis_distances_pairwise(df, features, config=None, use_all_rows=False):
    """
    UPDATED: Compute Mahalanobis using pairwise features.
    Each diagnosis vs reference uses their shared features only.
    NO DIAGNOSES ARE DROPPED.
    """
    print("📐 Computing pairwise Mahalanobis distances...")


    results = []
    diagnoses = [d for d in config.DIAGNOSTIC_ORDER if d != 'Reference']

    for diag in diagnoses:

        wide_df, shared_feats = prepare_multivariate_data_pairwise(
            df, diag, 'Reference', features, config, use_all_rows
        )

        if wide_df.empty or len(shared_feats) == 0:
            print(f"   ⚠️ Skipping {diag}: no shared features")
            continue


        ref_mask = wide_df['diagnosis_display'] == 'Reference'
        ref_data = wide_df.loc[ref_mask, shared_feats].values

        if len(ref_data) < len(shared_feats) + 1:
            print(f"   ⚠️ Skipping {diag}: insufficient reference samples")
            continue

        ref_mean = np.mean(ref_data, axis=0)
        ref_cov = np.cov(ref_data.T)
        if ref_cov.ndim == 0:
            ref_cov = np.array([[ref_cov]])


        ref_cov_reg = ref_cov + 1e-4 * np.eye(ref_cov.shape[0])
        try:
            ref_cov_inv = np.linalg.inv(ref_cov_reg)
        except:
            ref_cov_inv = np.linalg.pinv(ref_cov_reg)


        diag_mask = wide_df['diagnosis_display'] == diag
        diag_data = wide_df.loc[diag_mask, shared_feats].values

        distances = []
        for obs_vec in diag_data:
            try:
                d = mahalanobis(obs_vec, ref_mean, ref_cov_inv)
                distances.append(d)
            except:
                continue

        if distances:
            results.append({
                'diagnosis': diag,
                'mean_mahal': np.mean(distances),
                'std_mahal': np.std(distances),
                'n': len(distances),
                'n_features': len(shared_feats),
                'features_used': ', '.join([config.FEATURE_DISPLAY.get(f, f) for f in shared_feats])
            })
            print(f"   ✓ {diag}: D={np.mean(distances):.2f} ({len(shared_feats)} features)")

    return pd.DataFrame(results)


def compute_mahalanobis_within_category(df, features, config=None, use_all_rows=False):
    print("📐 Computing within-category Mahalanobis distances...")
    results = []
    for category, (d1, d2) in config.WITHIN_CATEGORY_PAIRS.items():
        wide_df, shared_feats = prepare_multivariate_data_pairwise(
            df, d1, d2, features, config, use_all_rows)
        if wide_df.empty or len(shared_feats) == 0:
            print(f"   ⚠️ Skipping {category}: no shared features")
            continue
        mask1 = wide_df['diagnosis_display'] == d1
        mask2 = wide_df['diagnosis_display'] == d2
        data1 = wide_df.loc[mask1, shared_feats].values
        data2 = wide_df.loc[mask2, shared_feats].values
        if len(data1) < len(shared_feats) + 1 or len(data2) < len(shared_feats) + 1:
            print(f"   ⚠️ Skipping {category}: insufficient samples")
            continue
        mean2 = np.mean(data2, axis=0)
        cov2 = np.cov(data2.T)
        if cov2.ndim == 0: cov2 = np.array([[cov2]])
        cov2_reg = cov2 + 1e-4 * np.eye(cov2.shape[0])
        try: cov2_inv = np.linalg.inv(cov2_reg)
        except: cov2_inv = np.linalg.pinv(cov2_reg)
        distances_1from2 = []
        for obs_vec in data1:
            try: distances_1from2.append(mahalanobis(obs_vec, mean2, cov2_inv))
            except: continue
        mean1 = np.mean(data1, axis=0)
        cov1 = np.cov(data1.T)
        if cov1.ndim == 0: cov1 = np.array([[cov1]])
        cov1_reg = cov1 + 1e-4 * np.eye(cov1.shape[0])
        try: cov1_inv = np.linalg.inv(cov1_reg)
        except: cov1_inv = np.linalg.pinv(cov1_reg)
        distances_2from1 = []
        for obs_vec in data2:
            try: distances_2from1.append(mahalanobis(obs_vec, mean1, cov1_inv))
            except: continue
        if distances_1from2 and distances_2from1:
            avg_distance = (np.mean(distances_1from2) + np.mean(distances_2from1)) / 2
            results.append({
                'category': category, 'diag1': d1, 'diag2': d2,
                'comparison': f"{d1} vs {d2}",
                'd1_from_d2_mean': np.mean(distances_1from2),
                'd1_from_d2_std': np.std(distances_1from2),
                'd2_from_d1_mean': np.mean(distances_2from1),
                'd2_from_d1_std': np.std(distances_2from1),
                'symmetric_mean': avg_distance,
                'n1': len(distances_1from2), 'n2': len(distances_2from1),
                'n_features': len(shared_feats)
            })
            print(f"   ✓ {d1} vs {d2}: D_sym={avg_distance:.2f} ({len(shared_feats)} features)")
    return pd.DataFrame(results)
