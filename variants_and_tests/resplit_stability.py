"""Stability of the median trajectories across random re-splits.

For every one of the 121 models, loads the model refitted on each random re-split (variants_training.py --variant resplit)
and the model fitted on the full reference, predicts the location (mu) over a common age grid at the reference covariates,
and quantifies how much the curves differ across the re-splits within the age window all of them cover (SD and range).
The curves of the re-splits and of the full model are saved for the supplementary figures.

Inputs:  <training_dir>/cleaned/train_all_clean.csv and test_all_clean.csv; the models in <models_dir>/RESPLIT/split<k> and
         <models_dir>/PVC_formulaC, with <models_dir>/RESPLIT/split_assignments_<k>.csv (variants_training.py)
Outputs: <out_dir>/fold_stability_summary.csv (one row per model) and fold_curves.pkl (age grid and, per model, the curves
         of every re-split and of the full model)

Usage:
    python resplit_stability.py --training_dir train_test_files --models_dir models --out_dir resplit_analysis [--sex male]
"""
import argparse
import os

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
R = ro.r
import pickle

parser = argparse.ArgumentParser(description="Stability of the median trajectories across random re-splits")
parser.add_argument('--training_dir', required=True)
parser.add_argument('--models_dir', required=True)
parser.add_argument('--out_dir', required=True)
parser.add_argument('--sex', choices=['male', 'female'], default='male', help="Sex of the reference covariates")
args = parser.parse_args()

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')

N_FOLDS = 10
AGE_MIN, AGE_MAX, AGE_N = 1.0, 90.0, 300
SEX_REF = '1' if args.sex == 'male' else '0'
MODELS_DIR = args.models_dir
CLEAN_TRAIN_CSV = os.path.join(args.training_dir, 'cleaned', 'train_all_clean.csv')
CLEAN_TEST_CSV = os.path.join(args.training_dir, 'cleaned', 'test_all_clean.csv')
MODEL_BASE = os.path.join(MODELS_DIR, 'RESPLIT')
OUT_DIR = args.out_dir
HERE = os.path.dirname(os.path.abspath(__file__))
PVC_PATCH = os.path.normpath(os.path.join(HERE, '..', '5_Z_scores_calculation', 'gamlss_pvc_patched.R'))
EXTRAPOLATE = os.path.normpath(os.path.join(HERE, '..', '5_Z_scores_calculation', 'gamlss_extrapolate.R'))

REGIONS = [
    "LeftFrontalLobe", "RightFrontalLobe", "MedianFrontalLobe",
    "LeftParietalLobe", "RightParietalLobe", "MedianParietalLobe",
    "LeftTemporalLobe", "RightTemporalLobe",
    "LeftOccipitalLobe", "RightOccipitalLobe", "MedianOccipitalLobe",
]
PANEL_FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'PAF', 'oneoverf',
                  'oneoverfintercept', 'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']

R(f"""
suppressPackageStartupMessages(library(gamlss))
suppressPackageStartupMessages(library(gamlss.dist))
if (requireNamespace("gamlss.add", quietly=TRUE)) suppressPackageStartupMessages(library(gamlss.add))

source("{PVC_PATCH}")
assignInNamespace("gamlss.pvc", .patched_gamlss_pvc, ns="gamlss")
source("{EXTRAPOLATE}")

prepare_data <- function(df) {{
    if ('sex'  %in% names(df)) df$sex  <- as.factor(df$sex)
    if ('site' %in% names(df)) df$site <- as.factor(df$site)
    if ('eyes' %in% names(df)) df$eyes <- as.factor(df$eyes)
    df
}}

predict_q50_r <- function(fit_path, newdata_py, train_py) {{
    fit <- try(readRDS(fit_path), silent=TRUE)
    if (inherits(fit, "try-error")) return(NULL)
    td <- prepare_data(train_py)
    nd <- prepare_data(newdata_py)
    nd_clamped <- nd
    nd_clamped$age <- pmin(pmax(nd_clamped$age, xl_r), xr_r)
    for (nm in intersect(names(nd_clamped), names(td))) {{
        if (is.factor(td[[nm]])) nd_clamped[[nm]] <- factor(as.character(nd_clamped[[nm]]), levels=levels(td[[nm]]))
    }}
    fit$call$data <- td
    if (!is.null(fit$call$subset)) fit$call$subset <- NULL
    if (!is.null(fit$mu.coefSmo)) {{
        for (i in seq_along(fit$mu.coefSmo)) {{
            if (inherits(fit$mu.coefSmo[[i]], "lme")) fit$mu.coefSmo[[i]]$data <- td
        }}
    }}
    pa <- try(suppressWarnings(predictAll(fit, newdata=nd_clamped, type="link")), silent=TRUE)
    if (inherits(pa, "try-error")) return(NULL)
    sex_vec <- as.character(nd$sex)
    ages <- nd$age
    eta_mu <- as.numeric(pa$mu)
    eta_mu_x <- extrapolate_param(fit, "mu", ages, sex_vec, eta_mu, xl_r, xr_r)
    mu <- make.link.gamlss(fit$mu.link)$linkinv(eta_mu_x)
    data.frame(age=ages, mu=mu)
}}
""")

def build_target_columns(df):
    y = [f"{reg}_{feat}" for reg in REGIONS for feat in PANEL_FEATURES]
    assert all(c in df.columns for c in y) and len(y) == 121
    return y


def _typed(d):
    d['subject'] = d['subject'].astype(str)
    for c in ('sex', 'eyes'):
        d[c] = pd.to_numeric(d[c], errors='coerce').astype('Int64').astype(str)
    for c in ('pct_retained', 'fooof_r2_mean', 'rs_time_total', 'age'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    return d
DF_PROD = _typed(pd.read_csv(CLEAN_TRAIN_CSV, low_memory=False))                # production training set ('full' reference)
_te = pd.read_csv(CLEAN_TEST_CSV, low_memory=False)
_te = _te[_te['affected'].isin(['control', 'no_diagnosis'])]                    # reference cohort of the re-splits: training + held-out reference
df = _typed(pd.concat([pd.read_csv(CLEAN_TRAIN_CSV, low_memory=False), _te], ignore_index=True))
TRAIN_OF = {}
for _k in range(N_FOLDS):
    _a = pd.read_csv(os.path.join(MODEL_BASE, f'split_assignments_{_k}.csv'))
    TRAIN_OF[_k] = set(_a.loc[_a['set'] == 'train', 'subject'].astype(str))
def _model_path(feature, label):
    if label == 'full':
        return os.path.join(MODELS_DIR, 'PVC_formulaC', 'model_cache', 'saved_models', f'model_{feature}_formula1.rds')
    t = f"split{label.replace('fold', '')}"
    return os.path.join(MODEL_BASE, t, 'model_cache', 'saved_models', f'model_{feature}_{t}.rds')

y_val_columns = build_target_columns(df)
age_grid = np.linspace(AGE_MIN, AGE_MAX, AGE_N)
COV = ['age', 'sex', 'site', 'eyes', 'pct_retained', 'fooof_r2_mean', 'rs_time_total']

def fold_curve(feature, label, train_sub):
    """Predict q50 over age_grid for one fitted fold model. Returns (mu, xl, xr) or None."""
    cols = [c for c in COV + [feature] if c in train_sub.columns]
    tf = train_sub[cols].dropna(subset=[feature]).copy()
    if tf.empty:
        return None
    model_path = _model_path(feature, label)
    if not os.path.exists(model_path):
        return None
    xl_r, xr_r = float(tf['age'].min()), float(tf['age'].max())
    ref_site = tf['site'].mode()[0]
    newdata = pd.DataFrame({
        'age': age_grid, 'sex': SEX_REF, 'eyes': '0', 'site': ref_site,
        'pct_retained': 1.0, 'fooof_r2_mean': float(tf['fooof_r2_mean'].mean()),
        'rs_time_total': float(tf['rs_time_total'].mean()), feature: 0.0,
    })
    with localconverter(ro.default_converter + pandas2ri.converter):
        ro.globalenv['nd_py'] = newdata
        ro.globalenv['tr_py'] = tf
    ro.globalenv['xl_r'] = xl_r
    ro.globalenv['xr_r'] = xr_r
    with localconverter(ro.default_converter + pandas2ri.converter):
        res = R(f'predict_q50_r("{model_path}", nd_py, tr_py)')
    if not isinstance(res, pd.DataFrame):
        return None
    return res['mu'].to_numpy(), xl_r, xr_r


summary_rows = []
curves_by_feature = {}   # feature -> dict(label -> mu array), plus 'xl'/'xr' per fold
for fi, feature in enumerate(y_val_columns):
    fold_mus, xls, xrs = [], [], []
    per_label = {}
    for k in range(N_FOLDS):
        label = f'fold{k}'
        out = fold_curve(feature, label, df[df['subject'].isin(TRAIN_OF[k])])
        if out is not None:
            mu, xl, xr = out
            fold_mus.append(mu); xls.append(xl); xrs.append(xr)
            per_label[label] = mu
    full = fold_curve(feature, 'full', DF_PROD)
    if full is not None:
        per_label['full'] = full[0]
    curves_by_feature[feature] = per_label

    row = {'feature': feature, 'n_folds_ok': len(fold_mus)}
    if len(fold_mus) >= 2:
        M = np.vstack(fold_mus)                     # (n_ok, AGE_N)
        # restrict stability metric to the age window all folds actually cover
        lo, hi = max(xls), min(xrs)
        in_win = (age_grid >= lo) & (age_grid <= hi)
        sd_pt = M.std(axis=0, ddof=1)
        rng_pt = M.max(axis=0) - M.min(axis=0)
        if in_win.sum() >= 2:
            row.update({
                'common_age_lo': lo, 'common_age_hi': hi,
                'max_sd_common': float(sd_pt[in_win].max()),
                'mean_sd_common': float(sd_pt[in_win].mean()),
                'max_range_common': float(rng_pt[in_win].max()),
                'mean_range_common': float(rng_pt[in_win].mean()),
                'max_sd_full_grid': float(sd_pt.max()),
                'mean_sd_full_grid': float(sd_pt.mean()),
            })
    summary_rows.append(row)
    if (fi + 1) % 20 == 0:
        print(f"  processed {fi+1}/{len(y_val_columns)} features")

summary = pd.DataFrame(summary_rows)

def _final_rungs(label):
    import glob as _g
    _d = (os.path.join(MODELS_DIR, 'PVC_formulaC') if label == 'full' else os.path.join(MODEL_BASE, f"split{label.replace('fold', '')}"))
    _lgs = sorted(_g.glob(os.path.join(_d, 'ladder_log*.csv')))
    if not _lgs:
        return {}
    L = pd.concat([pd.read_csv(g, header=None, names=['feature', 'rung', 'status', 'mu_out', 'sigma_rel']) for g in _lgs], ignore_index=True)
    L = L[L['feature'] != 'feature']
    L['rung'] = pd.to_numeric(L['rung'], errors='coerce')
    L = L.dropna(subset=['feature', 'rung'])
    L['rung'] = L['rung'].astype(int)
    return L[L['status'] == 'accepted'].groupby('feature')['rung'].min().to_dict()

_full_rung = _final_rungs('full')
_fold_rungs = [_final_rungs(f'fold{k}') for k in range(N_FOLDS)]
summary['rung_full'] = summary['feature'].map(_full_rung)
summary['n_folds_rung_differs_from_full'] = [
    sum(1 for fr in _fold_rungs if fr.get(f) is not None and fr.get(f) != _full_rung.get(f))
    for f in summary['feature']]
_q = df[y_val_columns].quantile([0.02, 0.98])
summary['feature_range_p2_p98'] = summary['feature'].map((_q.loc[0.98] - _q.loc[0.02]).to_dict())
summary['rel_mean_sd'] = summary['mean_sd_common'] / summary['feature_range_p2_p98']
os.makedirs(OUT_DIR, exist_ok=True)
summary.to_csv(os.path.join(OUT_DIR, 'fold_stability_summary.csv'), index=False)
with open(os.path.join(OUT_DIR, 'fold_curves.pkl'), 'wb') as _fh:
    pickle.dump({'age_grid': age_grid, 'curves': curves_by_feature}, _fh)
print(f"[summary] wrote {len(summary)} features -> {OUT_DIR}")
