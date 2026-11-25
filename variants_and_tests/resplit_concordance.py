"""Concordance of the model parameters and centile curves across random re-splits.

For every one of the 121 models, loads the model refitted on each of the 10 random re-splits (variants_training.py
--variant resplit), predicts mu, sigma, nu, tau and the 2.5th to 97.5th centile curves (male reference covariates, eyes closed)
over a common age grid, and computes Lin's concordance correlation coefficient and the Pearson correlation between every pair
of re-splits within the age window all of them cover.

Inputs:  <training_dir>/cleaned/train_all_clean.csv and test_all_clean.csv; the models in <models_dir>/RESPLIT/split<k>, with
         <models_dir>/RESPLIT/split_assignments_<k>.csv (variants_training.py)
Outputs: <out_dir>/fold_concordance_pairs_long.csv (every pair), fold_concordance_summary.csv (minimum and median per model
         and item), fold_tau_spread.csv

Usage:
    python resplit_concordance.py --training_dir train_test_files --models_dir models --out_dir resplit_concordance
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
R = ro.r

parser = argparse.ArgumentParser(description="Concordance of the model parameters and centiles across random re-splits")
parser.add_argument('--training_dir', required=True)
parser.add_argument('--models_dir', required=True)
parser.add_argument('--out_dir', required=True)

args = parser.parse_args()

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')

N_FOLDS = 10
AGE_MIN, AGE_MAX, AGE_N = 1.0, 90.0, 300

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
    eta_s <- extrapolate_param(fit, "sigma", ages, sex_vec, as.numeric(pa$sigma), xl_r, xr_r)
    sigma <- make.link.gamlss(fit$sigma.link)$linkinv(eta_s)
    eta_n <- extrapolate_param(fit, "nu", ages, sex_vec, as.numeric(pa$nu), xl_r, xr_r)
    nu <- make.link.gamlss(fit$nu.link)$linkinv(eta_n)
    tau <- make.link.gamlss(fit$tau.link)$linkinv(as.numeric(pa$tau))
    fam <- fit$family
    qfun <- if (methods::is(fam, "gamlss.family")) fam@qfun else getFromNamespace(paste0("q", as.character(fam)[1]), "gamlss.dist")
    probs <- c(0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975)
    cm <- sapply(probs, function(pv) {{
        a <- list(p=pv, mu=mu, sigma=sigma, nu=nu, tau=tau)
        a <- a[intersect(names(a), names(formals(qfun)))]
        as.numeric(do.call(qfun, a))
    }})
    colnames(cm) <- paste0("c", probs)
    data.frame(age=ages, mu=mu, sigma=sigma, nu=nu, tau=tau, cm)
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
        'age': age_grid, 'sex': '1', 'eyes': '0', 'site': ref_site,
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
    return {c: res[c].to_numpy() for c in res.columns if c != 'age'}, xl_r, xr_r



PARAMS = [('mu', '\u03bc'), ('sigma', '\u03c3'), ('nu', '\u03bd')]
CENTS = ['c0.025', 'c0.05', 'c0.1', 'c0.25', 'c0.5', 'c0.75', 'c0.9', 'c0.95', 'c0.975']
ITEMS = [k for k, _ in PARAMS] + CENTS
LABEL = dict(PARAMS)
LABEL.update({c: f"{float(c[1:]) * 100:g}th centile" for c in CENTS})

def ccc(M):
    """Lin's concordance correlation coefficient between every pair of rows of M."""
    m = M.mean(axis=1); v = M.var(axis=1)
    K = M.shape[0]; out = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(K):
            c = ((M[i] - m[i]) * (M[j] - m[j])).mean()
            out[i, j] = 2 * c / (v[i] + v[j] + (m[i] - m[j]) ** 2)
    return out

long_rows, summ_rows, tau_rows = [], [], []
mats = {k: [] for k in ITEMS}
for feature in y_val_columns:
    per_fold, xls, xrs = {}, [], []
    for k in range(N_FOLDS):
        out = fold_curve(feature, f'fold{k}', df[df['subject'].isin(TRAIN_OF[k])])
        if out is not None:
            per_fold[k] = out[0]; xls.append(out[1]); xrs.append(out[2])
    if len(per_fold) < N_FOLDS:
        summ_rows.append({'feature': feature, 'item': 'all', 'n_folds_ok': len(per_fold)})
        continue
    lo, hi = max(xls), min(xrs)
    win = (age_grid >= lo) & (age_grid <= hi)
    for k in range(N_FOLDS):
        tau_rows.append({'feature': feature, 'fold': k, 'tau': float(per_fold[k]['tau'][0])})
    for it in ITEMS:
        M = np.vstack([per_fold[k][it][win] for k in range(N_FOLDS)])
        with np.errstate(invalid='ignore', divide='ignore'):
            C = ccc(M); P = np.corrcoef(M)
        iu = np.triu_indices(N_FOLDS, 1)
        summ_rows.append({'feature': feature, 'item': it, 'age_lo': lo, 'age_hi': hi,
                          'min_ccc': float(np.nanmin(C[iu])), 'median_ccc': float(np.nanmedian(C[iu])),
                          'min_pearson': float(np.nanmin(P[iu])), 'median_pearson': float(np.nanmedian(P[iu]))})
        if np.isfinite(C).all():
            mats[it].append(C)
        for i, j in zip(*iu):
            long_rows.append({'feature': feature, 'item': it, 'fold_i': i, 'fold_j': j, 'ccc': C[i, j], 'pearson': P[i, j]})
    print(f"  {feature} done")


os.makedirs(OUT_DIR, exist_ok=True)
pd.DataFrame(long_rows).to_csv(os.path.join(OUT_DIR, 'fold_concordance_pairs_long.csv'), index=False)
S_ = pd.DataFrame(summ_rows); S_.to_csv(os.path.join(OUT_DIR, 'fold_concordance_summary.csv'), index=False)
T_ = pd.DataFrame(tau_rows)
T_.groupby('feature')['tau'].agg(['mean', 'std', 'min', 'max']).to_csv(os.path.join(OUT_DIR, 'fold_tau_spread.csv'))
print(f"[concordance] wrote {len(S_)} summary rows -> {OUT_DIR}")
