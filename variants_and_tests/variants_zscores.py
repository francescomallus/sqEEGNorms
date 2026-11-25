"""Per-individual z-scores of the variant models, for the training rows and the held-out rows.

Scores the models written by variants_training.py (--variant controls, ec, eo or tdbrain) with the same data selection
as the training: eyes-closed or eyes-open rows for ec and eo, training sites with fewer than 10 subjects removed, held-out
rows of sites absent from the training removed.

Inputs:  <training_dir>/cleaned/ with the training and test CSVs of the variant (see variants_training.py) and the models in
         <models_dir>/VARIANTS/<variant>/model_cache/saved_models
Outputs: <models_dir>/VARIANTS/<variant>/zscores/zscores_<variant>_<first region of --only_features | all>.csv with the
         columns subject, affected, age, sex, site, eyes, feature, set (train or heldout) and z

Usage:
    python variants_zscores.py --variant tdbrain --training_dir train_test_files --models_dir models [--only_features LIST]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '5_Z_scores_calculation'))

from normgamlss.gamlss_main import Gamlss
from gamlss_safe_predict import safe_z_score

parser = argparse.ArgumentParser(description="Z-scores of the variant models")
parser.add_argument('--variant', required=True, choices=['controls', 'ec', 'eo', 'tdbrain'])
parser.add_argument('--training_dir', required=True, help="Directory with cleaned/ (train and test CSVs)")
parser.add_argument('--models_dir', required=True, help="Directory with the models written by variants_training.py")
parser.add_argument('--only_features', default='', help="Comma-separated list of models to score (default: all 121)")
args = parser.parse_args()

VARIANT = args.variant
MIN_SUBJ_PER_SITE = 10
FUNC_NAME = 'SHASH'
X_VALS = ["age", "sex"] + ([] if VARIANT in ('ec', 'eo') else ["eyes"]) + ["site", "pct_retained", "fooof_r2_mean", "rs_time_total"]
CLEAN_DIR = os.path.join(args.training_dir, 'cleaned')
CLEAN_TRAIN_CSV = os.path.join(CLEAN_DIR, {'controls': 'train_all_clean_CONTROLONLY.csv', 'tdbrain': 'train_all_clean_TDB.csv'}.get(VARIANT, 'train_all_clean.csv'))
CLEAN_TEST_CSV = os.path.join(CLEAN_DIR, 'test_all_clean_TDB.csv' if VARIANT == 'tdbrain' else 'test_all_clean.csv')
MODEL_BASE = os.path.join(args.models_dir, 'VARIANTS', VARIANT)

DB_FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'PAF', 'oneoverf',
               'oneoverfintercept', 'theta_beta_ratio_log', 'theta_alpha_ratio_log',
               'fast_slow_ratio_log']
REGIONS = ['LeftFrontalLobe', 'RightFrontalLobe', 'MedianFrontalLobe',
           'LeftParietalLobe', 'RightParietalLobe', 'MedianParietalLobe',
           'LeftTemporalLobe', 'RightTemporalLobe',
           'LeftOccipitalLobe', 'RightOccipitalLobe', 'MedianOccipitalLobe']


def build_target_columns(df):
    y = [f"{reg}_{feat}" for reg in REGIONS for feat in DB_FEATURES]
    assert all(c in df.columns for c in y) and len(y) == 121
    if args.only_features:
        y = [c for c in y if c in args.only_features.split(',')]
    return y


def load_split(path):
    df = pd.read_csv(path, low_memory=False)
    df['subject'] = df['subject'].astype(str)
    for c in ('sex', 'eyes'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('Int64').astype(str)
    for c in ('pct_retained', 'fooof_r2_mean', 'rs_time_total', 'age'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'affected' not in df.columns:
        df['affected'] = 'control'
    return df


def main():
    df_train = load_split(CLEAN_TRAIN_CSV)
    eval_data = load_split(CLEAN_TEST_CSV)
    if VARIANT in ('ec', 'eo'):
        eyes = '0' if VARIANT == 'ec' else '1'
        df_train = df_train[df_train['eyes'] == eyes].reset_index(drop=True)
        eval_data = eval_data[eval_data['eyes'] == eyes].reset_index(drop=True)
    n_site = df_train.groupby('site')['subject'].nunique()
    thin = list(n_site[n_site < MIN_SUBJ_PER_SITE].index)
    df_train = df_train[~df_train['site'].isin(thin)].reset_index(drop=True)
    eval_data = eval_data[eval_data['site'].isin(df_train['site'].unique())].reset_index(drop=True)
    y_cols = build_target_columns(df_train)
    model_dir = os.path.join(MODEL_BASE, 'model_cache', 'saved_models')
    keep = [c for c in ('subject', 'affected', 'age', 'sex', 'site', 'eyes') if c in df_train.columns]
    rows = []
    for y in y_cols:
        hits = [f for f in os.listdir(model_dir) if f.startswith(f'model_{y}_') and f.endswith('.rds')] if os.path.isdir(model_dir) else []
        if not hits:
            print(f'[zscores] {y}: model not found'); continue
        model = Gamlss.load_model(os.path.join(model_dir, hits[0]))
        cols = X_VALS + [y]
        dt = df_train[[c for c in set(cols + keep) if c in df_train.columns]].dropna(subset=[y]).reset_index(drop=True)
        for label, d in (('train', dt), ('heldout', eval_data)):
            dd = d[[c for c in set(cols + keep) if c in d.columns]].dropna(subset=[y]).copy()
            dd = dd[dd['site'].isin(set(dt['site']))].reset_index(drop=True)
            try:
                z = safe_z_score(model, dd[[c for c in cols if c in dd.columns]], dt[[c for c in cols if c in dt.columns]], func_name=FUNC_NAME)
            except Exception as e:
                print(f'[zscores] {y} {label}: failed: {e}'); continue
            out = dd[keep].copy(); out['feature'] = y; out['set'] = label; out['z'] = np.asarray(z)
            rows.append(out)
        print(f'[zscores] {y} done')
    res = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    od = os.path.join(MODEL_BASE, 'zscores'); os.makedirs(od, exist_ok=True)
    tag = args.only_features.split(',')[0].split('_')[0] if args.only_features else 'all'
    res.to_csv(os.path.join(od, f'zscores_{VARIANT}_{tag}.csv'), index=False)
    print(f'[zscores] wrote {len(res)} rows -> {od}')


if __name__ == '__main__':
    main()
