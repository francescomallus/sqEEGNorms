"""Compute z-scores and evaluate the calibration of the trained models.

For each of the 121 models: evaluates the training and held-out sets, computes z-scores of the reference
individuals (calibration, site bias) and of every diagnostic group with enough subjects, and saves the z-scores of all held-out recordings.

Inputs:  <training_dir>/cleaned/{train,test}_all_clean[_ICA].csv and the models in
         <models_dir>/PVC_formulaC[_ICA]/model_cache/saved_models (from train_models.py)
Outputs: <out_dir>/results[/ICA], zscores[/ICA] (one CSV per feature and per diagnosis) and
         valmetrics[/ICA] (evaluation metrics per feature)

Usage:
    python zscores.py --training_dir train_test_files --models_dir models \
        --out_dir zscores_output [--ica] [--only_features LIST]
"""

import argparse
import glob
import logging
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from rpy2.robjects.packages import importr
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.robjects import pandas2ri
pandas2ri.activate()

from normgamlss.gamlss_main import Gamlss

from gamlss_safe_predict import (
    safe_evaluate_detailed,
    safe_z_score,
)

parser = argparse.ArgumentParser(description="Z-scores and calibration of the trained models")
parser.add_argument('--training_dir', required=True, help="Directory with the cleaned train and test CSVs (as used by train_models.py)")
parser.add_argument('--models_dir', required=True, help="Models directory used by train_models.py")
parser.add_argument('--out_dir', required=True, help="Output directory")
parser.add_argument('--ica', action='store_true', help="Use the ICA-preprocessed models and data")
parser.add_argument('--only_features', default='', help="Comma-separated list of models to process (default: all)")
args = parser.parse_args()

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')
    print(f"R_LIBS_USER set to: {os.environ['R_LIBS_USER']}")

gamlss = importr('gamlss')
base = importr('base')
rpy2_logger.setLevel(logging.ERROR)

RUN_ICA = args.ica
ICA_TAG = '_ICA' if RUN_ICA else ''
MODEL_TAG = 'formula1'
FUNC = "SHASH"
FILTER = 10
ONLY_FEATURES = args.only_features

MODEL_ROOT = os.path.join(args.models_dir, f'PVC_formulaC{ICA_TAG}')
DATA_DIR = os.path.join(args.training_dir, 'cleaned')
MODEL_DIR = os.path.join(MODEL_ROOT, 'model_cache/saved_models')

OUT_BASE = args.out_dir

ica_suffix = '/ICA' if RUN_ICA else ''
RESULTS_DIR = os.path.join(OUT_BASE, 'results' + ica_suffix)
ZSCORES_DIR = os.path.join(OUT_BASE, 'zscores' + ica_suffix)
VALMETRICS_DIR = os.path.join(OUT_BASE, 'valmetrics' + ica_suffix)

for d in (RESULTS_DIR, ZSCORES_DIR, VALMETRICS_DIR):
    os.makedirs(d, exist_ok=True)


META_COLS = ['subject', 'age', 'sex', 'site', 'eyes', 'pct_retained',
             'fooof_r2_mean', 'rs_time_total', 'affected']

print("=" * 80)
print(f"Loading data (ICA={RUN_ICA})")
print("=" * 80)

train_df = pd.read_csv(os.path.join(DATA_DIR, f'train_all_clean{ICA_TAG}.csv'), low_memory=False)
test_df  = pd.read_csv(os.path.join(DATA_DIR, f'test_all_clean{ICA_TAG}.csv'), low_memory=False)

train_df.rename(columns={'diagnosis': 'affected'}, inplace=True, errors='ignore')
test_df.rename(columns={'diagnosis': 'affected'}, inplace=True, errors='ignore')

print(f"Train: {len(train_df)} rows, {train_df['subject'].nunique()} subjects")
print(f"Test:  {len(test_df)} rows, {test_df['subject'].nunique()} subjects")
print(f"[ICA]: {RUN_ICA}")


BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

def is_band_col(c):
    return (any(c.endswith(b) for b in BANDS)
            and "ratio" not in c.lower()
            and not c.endswith("_dB")
            and not c.endswith("PAF"))

band_cols      = [c for c in train_df.columns if is_band_col(c)]
logband_cols   = [c for c in train_df.columns if c.endswith("_dB")]
ratio_log_cols = [c for c in train_df.columns if c.endswith("_ratio_log")]
paf_cols       = [c for c in train_df.columns if c.endswith("_PAF")]
oneoverf_cols  = [c for c in train_df.columns if 'oneoverf' in c.lower()
                  and c not in META_COLS]

ALL_FEATURES = band_cols + logband_cols + ratio_log_cols + paf_cols + oneoverf_cols
DB_FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'PAF', 'oneoverf',
               'oneoverfintercept', 'theta_beta_ratio_log', 'theta_alpha_ratio_log',
               'fast_slow_ratio_log']
ALL_FEATURES = [c for c in ALL_FEATURES if c.split('Lobe_', 1)[-1] in DB_FEATURES]
if ONLY_FEATURES:
    ALL_FEATURES = [c for c in ALL_FEATURES if c in ONLY_FEATURES.split(',')]
print(f"\nFeatures: {len(ALL_FEATURES)} total")
print(f"  Bands: {len(band_cols)}, dB: {len(logband_cols)}, "
      f"Ratios(log): {len(ratio_log_cols)}, PAF: {len(paf_cols)}, 1/f: {len(oneoverf_cols)}")


model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.rds')]
print(f"\nModel files found: {len(model_files)}")


def get_feature_subtype(feat):
    s = feat.lower()
    if s.endswith("_db"):        return "logbands"
    elif "ratio" in s:           return "ratios_log"
    elif s.endswith("_paf"):     return "paf"
    elif "oneoverf" in s:        return "oneoverf"
    else:                        return "bands"


best_formulas = {feat: MODEL_TAG for feat in ALL_FEATURES}
selection_details = pd.DataFrame([
    {'feature': feat, 'subtype': get_feature_subtype(feat), 'chosen_formula': MODEL_TAG,
     'selection_reason': 'formulaC_only'}
    for feat in ALL_FEATURES
])

sel_counts = pd.Series(list(best_formulas.values())).value_counts()
print(f"\nFormula selection summary:")
for f, n in sel_counts.items():
    print(f"  {f}: {n} features")

selection_details.to_csv(os.path.join(RESULTS_DIR, 'formula_selection_details.csv'), index=False)

print("\nBy subtype:")
for st, grp in selection_details.groupby('subtype'):
    print(f"  {st}: {grp['chosen_formula'].value_counts().to_dict()}")

if 'selection_reason' in selection_details.columns:
    print("\nSelection reasons:")
    for reason, n in selection_details['selection_reason'].value_counts().items():
        print(f"  {reason}: {n}")

features = list(best_formulas.keys())
print(f"\n[Loading Models] for {len(features)} features.")


def summarize_z(z):
    z = np.asarray(z, dtype=float).ravel()
    z = z[np.isfinite(z)]
    if len(z) == 0:
        return {'n': 0, 'mean': np.nan, 'sd': np.nan, 'skew': np.nan, 'kurt': np.nan}
    return {
        'n': len(z),
        'mean': float(np.nanmean(z)),
        'sd': float(np.nanstd(z)),
        'skew': float(skew(z, nan_policy='omit')),
        'kurt': float(kurtosis(z, fisher=True, nan_policy='omit')),
    }

def concat_results(eval_dir, out_path, pattern="*.csv", skip_aggregated=True):
    csv_files = sorted(glob.glob(os.path.join(eval_dir, pattern)))
    if skip_aggregated:
        csv_files = [f for f in csv_files
                     if not os.path.basename(f).startswith("ALL_features")]
    print(f"Found {len(csv_files)} evaluation CSVs")
    if not csv_files:
        print("[WARN] No evaluation CSVs found.")
        return
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df["source_file"] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}: {e}")
    if not dfs:
        return
    all_evals = pd.concat(dfs, ignore_index=True)
    all_evals.to_csv(out_path, index=False)
    print(f"Saved aggregated evaluations ({all_evals.shape}) → {out_path}")


print("\n" + "=" * 80)
print("LOOP 1: Evaluation, z-score calibration, site bias")
print("=" * 80)

all_metrics = []
feature_broken = []
zscore_rows = []
site_bias_rows = []
t0_all = time.perf_counter()

for i, feat in enumerate(features):
    t0 = time.perf_counter()
    best_formula = best_formulas.get(feat)

    try:

        required_cols = [c for c in META_COLS + [feat] if c in train_df.columns]
        dt = train_df[required_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=[feat] + [c for c in ('age', 'sex', 'eyes', 'site', 'pct_retained', 'fooof_r2_mean', 'rs_time_total') if c in required_cols]).copy()
        df_test = test_df[required_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=[feat] + [c for c in ('age', 'sex', 'eyes', 'site', 'pct_retained', 'fooof_r2_mean', 'rs_time_total') if c in required_cols]).copy()


        if 'site' in dt.columns and 'site' in df_test.columns:
            unseen_sites = set(df_test['site'].unique()) - set(dt['site'].unique())
            if unseen_sites:
                n_before = len(df_test)
                df_test = df_test[~df_test['site'].isin(unseen_sites)].copy()
                print(f"[SITE-FILTER] {feat}: dropped {n_before - len(df_test)} test row(s) "
                      f"from site(s) unseen in train: {unseen_sites}")


        file_path = os.path.join(MODEL_DIR, f"model_{feat}_{best_formula}.rds")
        if not os.path.exists(file_path):
            print(f"[SKIP] {feat}: model not found at {file_path}")
            feature_broken.append(feat)
            continue

        gm = Gamlss.load_model(file_path)
        model_name = f'model_{feat}_{best_formula}'

        print(f"Loaded model for {feat} ({best_formula})\n")

        status_mask_train = (~dt["affected"].isin(["control", "no_diagnosis"])).values

        status_mask = (~df_test["affected"].isin(["control", "no_diagnosis"])).values

        print(f"Evaluating TRAINING, feature: {feat}, formula: {best_formula}, n: {len(dt)}")
        detail_train = safe_evaluate_detailed(
            gm,
            test_data=dt,
            affected=status_mask_train,
            train_data=dt,
            func_name=FUNC, handle_outliers=False)

        print(f"Evaluating HELD-OUT, feature: {feat}, formula: {best_formula}, n: {len(df_test)}")

        detail_test = safe_evaluate_detailed(
            gm,
            test_data=df_test, affected=status_mask,
            train_data=dt, func_name=FUNC, handle_outliers=False)

        merged = pd.concat([detail_test, detail_train.add_suffix("_train")], axis=1)
        merged['feature'] = feat
        merged['formula'] = best_formula
        merged['model_name'] = model_name
        all_metrics.append(merged)
        merged.to_csv(os.path.join(VALMETRICS_DIR, f"{feat}_{FUNC}_evaluation.csv"), index=False)



        train_ctrl = dt[dt['affected'].isin(['control', 'no_diagnosis'])].copy()
        z_train = safe_z_score(gm, train_ctrl, dt, func_name=FUNC)
        z_train_s = summarize_z(z_train)


        test_ctrl = df_test[df_test['affected'].isin(['control', 'no_diagnosis'])].copy()
        z_test = safe_z_score(gm, test_ctrl, dt, func_name=FUNC)
        z_test_s = summarize_z(z_test)

        zscore_rows.append({
            'feature': feat, 'formula': best_formula,
            'subtype': get_feature_subtype(feat),
            'train_n': z_train_s['n'], 'train_z_mean': z_train_s['mean'],
            'train_z_sd': z_train_s['sd'], 'train_z_skew': z_train_s['skew'],
            'train_z_kurt': z_train_s['kurt'],
            'test_n': z_test_s['n'], 'test_z_mean': z_test_s['mean'],
            'test_z_sd': z_test_s['sd'], 'test_z_skew': z_test_s['skew'],
            'test_z_kurt': z_test_s['kurt'],
        })


        test_ctrl_only = df_test[df_test['affected'].isin(['control', 'no_diagnosis'])].copy()
        if 'site' in test_ctrl_only.columns:
            for site_name, site_sub in test_ctrl_only.groupby('site'):
                if len(site_sub) < 3:
                    continue
                z_site = safe_z_score(gm, site_sub, dt, func_name=FUNC)
                zs = summarize_z(z_site)
                site_bias_rows.append({
                    'feature': feat, 'formula': best_formula,
                    'subtype': get_feature_subtype(feat),
                    'site': site_name, 'n': zs['n'],
                    'z_mean': zs['mean'], 'z_sd': zs['sd'],
                })


        z_all = safe_z_score(gm, df_test, dt, func_name=FUNC)
        z_out = pd.DataFrame({
            'subject': df_test['subject'].values,
            'age': df_test['age'].values,
            'sex': df_test['sex'].values,
            'site': df_test.get('site', pd.Series(np.nan, index=df_test.index)).values,
            'eyes': df_test.get('eyes', pd.Series(np.nan, index=df_test.index)).values,
            'affected': df_test['affected'].values,
            f'{feat}_z': np.asarray(z_all).ravel(),
        })
        z_out.to_csv(os.path.join(ZSCORES_DIR, f'{feat}_zscores.csv'), index=False)

        del gm
        elapsed = time.perf_counter() - t0
        if (i + 1) % 20 == 0 or (i + 1) == len(features):
            print(f"  [{i+1}/{len(features)}] {feat} ({best_formula}) — {elapsed:.1f}s")

    except Exception as e:
        print(f"[ERROR] {feat}: {e}")
        feature_broken.append(feat)
        continue


valmetrics_filename = f"ALL_features_{FUNC}_evaluation_aggregated.csv"
concat_results(VALMETRICS_DIR,
               os.path.join(VALMETRICS_DIR, valmetrics_filename),
               pattern="*_evaluation.csv")


zscore_df = pd.DataFrame(zscore_rows)
site_bias_df = pd.DataFrame(site_bias_rows)
zscore_df.to_csv(os.path.join(RESULTS_DIR, 'zscore_calibration_summary.csv'), index=False)
site_bias_df.to_csv(os.path.join(RESULTS_DIR, 'site_bias_summary.csv'), index=False)

total_time = time.perf_counter() - t0_all
print(f"\nLoop 1 done in {total_time:.0f}s. Processed: {len(features) - len(feature_broken)}/{len(features)}")
if feature_broken:
    print(f"  Broken: {feature_broken}")


print("\n" + "=" * 80)
print("LOOP 2: By-diagnosis z-scores")
print("=" * 80)

diag_rows = []

for feat in features:
    try:
        best_formula = best_formulas.get(feat)
        required_cols = [c for c in META_COLS + [feat] if c in train_df.columns]
        dt = train_df[required_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=[feat] + [c for c in ('age', 'sex', 'eyes', 'site', 'pct_retained', 'fooof_r2_mean', 'rs_time_total') if c in required_cols]).copy()
        df_test = test_df[required_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=[feat] + [c for c in ('age', 'sex', 'eyes', 'site', 'pct_retained', 'fooof_r2_mean', 'rs_time_total') if c in required_cols]).copy()

        file_path = os.path.join(MODEL_DIR, f"model_{feat}_{best_formula}.rds")
        if not os.path.exists(file_path):
            continue

        gm = Gamlss.load_model(file_path)

        counts = df_test['affected'].value_counts()
        valid_diags = counts[counts >= FILTER].index

        for diag in valid_diags:
            try:
                if diag == 'control':
                    df_sub = df_test[df_test['affected'].isin(['control', 'no_diagnosis'])].copy()
                    diag_label = 'reference'
                elif diag == 'no_diagnosis':
                    continue
                else:
                    df_sub = df_test[df_test['affected'] == diag].copy()
                    diag_label = diag

                if diag_label == 'reference':
                    print(f"  [SANITY] reference group: {df_sub['subject'].nunique()} unique subjects")

                if diag == 'alzheimer':
                    df_sub = df_sub[df_sub['age'] >= 30].copy()

                if len(df_sub) < 3:
                    continue


                z_arr = safe_z_score(gm, df_sub, dt, func_name=FUNC)
                zs = summarize_z(z_arr)
                diag_rows.append({
                    'feature': feat, 'formula': best_formula,
                    'subtype': get_feature_subtype(feat),
                    'diagnosis': diag_label,
                    'n': zs['n'], 'z_mean': zs['mean'], 'z_sd': zs['sd'],
                    'z_skew': zs['skew'], 'z_kurt': zs['kurt'],
                })


                diag_zscore_dir = os.path.join(ZSCORES_DIR, 'BY_DIAG', diag_label)
                os.makedirs(diag_zscore_dir, exist_ok=True)
                z_df = pd.DataFrame({f"{feat}_z": np.asarray(z_arr).ravel(), 'subject': df_sub['subject'].to_numpy(), 'eyes': df_sub['eyes'].to_numpy()})
                z_df.to_csv(os.path.join(diag_zscore_dir, f"{diag_label}_{feat}_{FUNC}_zscores.csv"), index=False)


            except Exception as e:
                print(f"[ERROR] {feat}/{diag_label}: {e}")
                continue

        del gm

    except Exception as e:
        print(f"[GENERAL ERROR] {feat}: {e}")
        continue


diag_df = pd.DataFrame(diag_rows)
diag_df.to_csv(os.path.join(RESULTS_DIR, 'diagnosis_zscore_summary.csv'), index=False)
print(f"\nLoop 2 done. Diagnosis summary: {len(diag_df)} rows")


print("\n" + "=" * 80)
print("CALIBRATION SUMMARY")
print("=" * 80)

if not zscore_df.empty:
    print(f"\n  Overall calibration (n={len(zscore_df)}):")
    print(f"    Z mean:  {zscore_df['test_z_mean'].mean():+.4f} ± {zscore_df['test_z_mean'].std():.4f}")
    print(f"    Z SD:    {zscore_df['test_z_sd'].mean():.4f} ± {zscore_df['test_z_sd'].std():.4f}")
    print(f"\n  By subtype:")
    for st, grp in zscore_df.groupby('subtype'):
        print(f"    {st:12s}: <z>={grp['test_z_mean'].mean():+.4f}, SD={grp['test_z_sd'].mean():.4f}")

print("\n" + "=" * 80)
print("VALIDATION COMPLETE")
print("=" * 80)
print(f"""
  ICA:      {RUN_ICA}
  Features: {len(features) - len(feature_broken)}/{len(features)} processed
  Failures: {len(feature_broken)}

  Output:
    Results:    {RESULTS_DIR}
    Z-scores:   {ZSCORES_DIR}
    ValMetrics: {VALMETRICS_DIR}

  Key files:
    - formula_selection_details.csv
    - zscore_calibration_summary.csv
    - site_bias_summary.csv
    - diagnosis_zscore_summary.csv
    - ALL_features_{FUNC}_evaluation_aggregated.csv
""")
