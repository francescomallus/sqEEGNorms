"""Write the slim, data-free copy of every trained model, for sharing and for scoring without the training data.

Uses the official NormGAMLSS function Gamlss.export_slim: the file keeps the coefficients, the site effects and each smooth curve
read off a grid of age, and no row of the data. Each model is exported with the data it was fitted on (the cleaned training table,
with the same per-model preparation as in train_models.py); the self-check of export_slim (largest difference between the rebuilt and
the fitted linear predictor on the training rows) is printed and written to slim_check.csv.

Inputs:  <models_dir>/PVC_formulaC[_ICA]/model_cache/saved_models/model_<feature>_formula1.rds (train_models.py) and
         <training_dir>/cleaned/train_all_clean[_ICA].csv
Outputs: <out_dir>/model_<feature>_formula1_slim.rds, <out_dir>/slim_check.csv

Usage:
    python export_slim_models.py --training_dir train_test_files --models_dir models --out_dir models/slim [--ica] [--only_features LIST]
"""
import argparse
import os

import numpy as np
import pandas as pd

from normgamlss.gamlss_main import Gamlss

parser = argparse.ArgumentParser(description="Export slim copies of the trained models")
parser.add_argument('--training_dir', required=True)
parser.add_argument('--models_dir', required=True)
parser.add_argument('--out_dir', required=True)
parser.add_argument('--ica', action='store_true')
parser.add_argument('--only_features', default='', help="Comma-separated list of models (default: all found)")
args = parser.parse_args()

ICA_TAG = '_ICA' if args.ica else ''
X_VALS = ["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"]
MODEL_DIR = os.path.join(args.models_dir, f'PVC_formulaC{ICA_TAG}', 'model_cache', 'saved_models')
TRAIN_CSV = os.path.join(args.training_dir, 'cleaned', f'train_all_clean{ICA_TAG}.csv')


def global_type_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Global, non-destructive type harmonization."""
    df = df.copy()

    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].str.strip()

    for c in ("sex", "site", "eyes"):
        if c in df.columns:
            df[c] = (df[c].astype(str)
                     .replace({"nan": np.nan, "None": np.nan, "": np.nan,
                               "NA": np.nan, "na": np.nan}))

    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")

    if "pct_retained" in df.columns:
        df["pct_retained"] = (pd.to_numeric(df["pct_retained"], errors="coerce")
                              .replace([np.inf, -np.inf], np.nan).clip(0, 1))

    for c in ('fooof_r2_mean', 'rs_time_total'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    return df


def filter_sparse_sites(df: pd.DataFrame, site_col: str = "site", min_n: int = 2) -> pd.DataFrame:
    """Collapse sites with < min_n subjects into 'other'."""
    if site_col not in df.columns:
        return df
    df = df.copy()
    vc = df[site_col].value_counts(dropna=False)
    sparse = set(vc[vc < min_n].index)
    if sparse:
        print(f"[CLEANING] Pooling {len(sparse)} sparse sites (<{min_n} subjects) → 'other'")
        df[site_col] = df[site_col].where(~df[site_col].isin(sparse), other="other")
    return df

def main():
    os.makedirs(args.out_dir, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    wanted = set(args.only_features.split(',')) if args.only_features else None
    rows = []
    for fname in sorted(os.listdir(MODEL_DIR)):
        if not (fname.startswith('model_') and fname.endswith('_formula1.rds')):
            continue
        feature = fname[len('model_'):-len('_formula1.rds')]
        if wanted and feature not in wanted:
            continue
        data = global_type_clean(train[[c for c in X_VALS + [feature] if c in train.columns]].dropna())
        data = data.replace([np.inf, -np.inf], np.nan).dropna()
        data = filter_sparse_sites(data, "site", 2)
        model = Gamlss.load_model(os.path.join(MODEL_DIR, fname))
        check = model.export_slim(data, os.path.join(args.out_dir, f'model_{feature}_formula1_slim.rds'))
        print(feature, check, flush=True)
        rows.append({'feature': feature, **{f'max_diff_{k}': v for k, v in (check or {}).items()}})
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'slim_check.csv'), index=False)


if __name__ == '__main__':
    main()
