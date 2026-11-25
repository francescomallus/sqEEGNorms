"""Re-evaluation of saved models against a held-out set, without retraining.

--set
  controls       controls-only models (VARIANTS/controls) on the held-out participants labelled 'control' only
  production     main models (PVC_formulaC) on the same held-out controls, for the comparison with the controls-only models
  production_ec  main models on the eyes-closed held-out recordings of the eyes-closed-only variant (same rows)
  production_eo  main models on the eyes-open held-out recordings of the eyes-open-only variant (same rows)
  tdbrain        models trained with the external site (VARIANTS/tdbrain), on the held-out reference individuals of the
                 external site only

The data preparation is that of variants_training.py (site filter, per-(sex, eyes) age cap on the held-out rows).

Inputs:  <training_dir>/cleaned/ with the training and test CSVs, the models in <models_dir>
Outputs: <models_dir>/VARIANTS/<set>_ctrlheldout | <set>_heldout | tdbrain_tdbheldout/evaluation_results/<feature>_evaluation.csv

Usage:
    python variants_evaluate.py --set controls --training_dir train_test_files --models_dir models [--only_features LIST]
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '4_Training'))

from normgamlss.gamlss_main import Gamlss
from eval_utils_clean import evaluate_features_clean

parser = argparse.ArgumentParser(description="Held-out evaluation of saved models")
parser.add_argument('--set', required=True, dest='SET', choices=['controls', 'production', 'production_ec', 'production_eo', 'tdbrain'])
parser.add_argument('--training_dir', required=True, help="Directory with cleaned/ (train and test CSVs)")
parser.add_argument('--models_dir', required=True, help="Directory with the models")
parser.add_argument('--only_features', default='', help="Comma-separated list of models to evaluate (default: all 121)")
args = parser.parse_args()

SET = args.SET
VARIANT = 'tdbrain' if SET == 'tdbrain' else 'controls'
MIN_SUBJ_PER_SITE = 10
FUNC_NAME = 'SHASH'
X_VALS = ["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"]
CLEAN_DIR = os.path.join(args.training_dir, 'cleaned')
CLEAN_TRAIN_CSV = os.path.join(CLEAN_DIR, {'controls': 'train_all_clean_CONTROLONLY.csv', 'tdbrain': 'train_all_clean_TDB.csv'}[VARIANT])
CLEAN_TEST_CSV = os.path.join(CLEAN_DIR, 'test_all_clean_TDB.csv' if SET == 'tdbrain' else 'test_all_clean.csv')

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


VAR_DIR = os.path.join(args.models_dir, 'VARIANTS')
if SET in ('controls', 'tdbrain'):
    train_csv, model_dir, formula_name = CLEAN_TRAIN_CSV, os.path.join(VAR_DIR, SET, 'model_cache', 'saved_models'), SET
else:
    train_csv, model_dir, formula_name = os.path.join(CLEAN_DIR, 'train_all_clean.csv'), os.path.join(args.models_dir, 'PVC_formulaC', 'model_cache', 'saved_models'), 'formula1'
if SET == 'tdbrain':
    out_base = os.path.join(VAR_DIR, 'tdbrain_tdbheldout')
else:
    out_base = os.path.join(VAR_DIR, SET + '_heldout' if SET in ('production_ec', 'production_eo') else SET + '_ctrlheldout')
eval_dir = os.path.join(out_base, 'evaluation_results')
os.makedirs(eval_dir, exist_ok=True)

df_train = load_split(train_csv)
eval_data = load_split(CLEAN_TEST_CSV)
df_cap = None
if SET in ('production_ec', 'production_eo'):
    EYE = '0' if SET == 'production_ec' else '1'
    ec_train = df_train[df_train['eyes'] == EYE]
    ec_n = ec_train.groupby('site')['subject'].nunique()
    ec_sites = set(ec_n[ec_n >= MIN_SUBJ_PER_SITE].index)
    eval_data = eval_data[(eval_data['eyes'] == EYE) & eval_data['site'].isin(ec_sites)].reset_index(drop=True)
    df_cap = ec_train[ec_train['site'].isin(ec_sites)]
y_val_columns = build_target_columns(df_train)
n_site = df_train.groupby('site')['subject'].nunique()
thin = list(n_site[n_site < MIN_SUBJ_PER_SITE].index)
df_train = df_train[~df_train['site'].isin(thin)].reset_index(drop=True)
eval_data = eval_data[eval_data['site'].isin(df_train['site'].unique())].reset_index(drop=True)
if SET == 'tdbrain':
    eval_data = eval_data[eval_data['site'].str.contains('TDBRAIN')].reset_index(drop=True)
    y_val_columns = sorted(os.path.basename(p)[len('model_'):-len('_tdbrain.rds')] for p in
                           [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.startswith('model_') and f.endswith('_tdbrain.rds')])
    if args.only_features:
        y_val_columns = [c for c in y_val_columns if c in args.only_features.split(',')]
if df_cap is None:
    df_cap = df_train
keep = pd.Series(True, index=eval_data.index)
for sex in pd.unique(df_cap['sex'].dropna()):
    for eyes in pd.unique(df_cap['eyes'].dropna()):
        tmax = df_cap.loc[(df_cap['sex'] == sex) & (df_cap['eyes'] == eyes), 'age'].max()
        if pd.isna(tmax):
            continue
        keep &= ~((eval_data['sex'] == sex) & (eval_data['eyes'] == eyes) & (eval_data['age'] > tmax))
if SET != 'tdbrain':
    eval_data = eval_data[keep].reset_index(drop=True)
n_ctrl = eval_data.loc[eval_data['affected'].isin(['control', 'no_diagnosis']) if SET == 'tdbrain' else eval_data['affected'] == 'control', 'subject'].nunique()
print(f"[{SET}] train={df_train['subject'].nunique()} subj | eval rows={len(eval_data)} | reference subjects in eval={n_ctrl} | {len(y_val_columns)} features", flush=True)

res = evaluate_features_clean(
    y_val_columns=y_val_columns, model_dir=model_dir, train_all=df_train, test_all=eval_data,
    x_vals=X_VALS, formula_name=formula_name, func_name=FUNC_NAME,
    model_loader=Gamlss.load_model,
    reference_labels=("control", "no_diagnosis") if SET != 'controls' and SET != 'production' else ("control",),
)
for y, d in res.items():
    d.rename(columns={'Value': SET}).to_csv(os.path.join(eval_dir, f'{y}_evaluation.csv'), index=False)
print(f"[{SET}] DONE {len(res)} features", flush=True)
