"""Train the normative models: one GAMLSS model (SHASH family) per feature and cortical region.

The 11 features (five band powers in dB, peak alpha frequency, 1/f exponent and intercept, and the
log theta/beta, theta/alpha and fast/slow ratios) are modeled in 11 regions, giving 121 models. Each
model has age (varying by sex), eyes condition, retained epochs, FOOOF fit quality and total recording
time as covariates, and a random site intercept in the location submodel. Smoothing starts at df 6, 5, 4
and falls back to 5, 4, 3 and then 4, 3, 2 when a fit diverges. After fitting, every model is evaluated on
the held-out reference and test sets with per-feature-clean data.

Inputs:  koessler_avg_psd[_ICA]_{train,test}.csv in --training_dir (from prepare_training_files.py)
Outputs: <models_dir>/PVC_formulaC[_ICA]/ with model_cache/saved_models/model_<feature>_formula1.rds,
         evaluation_results/, ladder_log*.csv and the cleaned training files in <training_dir>/cleaned/

Usage:
    python train_models.py --training_dir train_test_files --models_dir models [--ica] \
        [--only_features LeftFrontalLobe_theta_dB,...] [--clean_only]

The cleaned tables in <training_dir>/cleaned/ are written only when all models are trained in one run (no --only_features). When the
models are trained in separate jobs, run once first: python train_models.py --training_dir ... --models_dir ... --clean_only [--ica]
"""

import argparse
import glob
import logging
import multiprocessing as mp
import os
import re
import sys

import numpy as np
import pandas as pd

from rpy2.robjects.packages import importr
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.robjects import r, pandas2ri
pandas2ri.activate()

from normgamlss.gamlss_main import Gamlss
from normgamlss.utils import add_extra_site_data, check_test_sites
from normgamlss.model_utils import run_multiple_formula_models

from eval_utils_clean import evaluate_features_clean
from model_inputs import build_manifest

parser = argparse.ArgumentParser(description="Train the GAMLSS normative models")
parser.add_argument('--training_dir', required=True, help="Directory with the train and test CSVs")
parser.add_argument('--models_dir', required=True, help="Output directory for the models")
parser.add_argument('--epoch_len', type=int, default=8, help="Epoch length in seconds")
parser.add_argument('--ica', action='store_true', help="Train on the ICA-preprocessed features")
parser.add_argument('--clean_only', action='store_true', help="Only write the cleaned training and test tables (<training_dir>/cleaned/) and stop; run once before training the models in separate jobs")
parser.add_argument('--only_features', default='', help="Comma-separated list of models to train (default: all 121)")
parser.add_argument('--ladder_tag', default='', help="Suffix of the ladder log file, used when models are trained in separate jobs")
parser.add_argument('--rung_timeout_s', type=int, default=999999999, help="Time limit of one fit in seconds (default: none)")
parser.add_argument('--num_cores', type=int, default=None, help="Worker processes (default: all cores)")
args = parser.parse_args()

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')
    print(f"R_LIBS_USER set to: {os.environ['R_LIBS_USER']}")

gamlss = importr('gamlss')
base = importr('base')
rpy2_logger.setLevel(logging.ERROR)

PVC_PATCH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          '..', '5_Z_scores_calculation', 'gamlss_pvc_patched.R'))


def apply_pvc_patch():
    r(f"""
    source("{PVC_PATCH}")
    assignInNamespace("gamlss.pvc", .patched_gamlss_pvc, ns="gamlss")
    """)


apply_pvc_patch()

EPOCH_LEN = args.epoch_len
RUN_ICA = args.ica
ICA_TAG = '_ICA' if RUN_ICA else ''

TRAINING_DIR = args.training_dir
TRAINING_FILE = f'koessler_avg_psd{ICA_TAG}_train.csv'
TEST_FILE = f'koessler_avg_psd{ICA_TAG}_test.csv'

MODEL_BASE = args.models_dir
ONLY_FEATURES = args.only_features
CLEAN_ONLY = args.clean_only
LADDER_LOG = os.path.join(MODEL_BASE, f"PVC_formulaC{ICA_TAG}", f"ladder_log{('_' + args.ladder_tag) if args.ladder_tag else ''}.csv")
RUNG_TIMEOUT_S = args.rung_timeout_s

SUBJ_SITE_THRESHOLD = 15
MULTIPROCESSING = True

def normalize_site(site_name: str) -> str:
    """Remove whitespace and normalize site names."""
    if pd.isna(site_name):
        return site_name
    s = re.sub(r'\s+', '', str(site_name))
    return s.strip()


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


def pre_training_check(df_train, df_eval, y_cols, x_vals, min_subj, label):
    """Abort before training on NaN covariates, thin training sites or unseen eval sites."""
    tr = global_type_clean(df_train)
    problems, warnings = [], []
    na = tr[x_vals].isna().sum()
    na = na[na > 0]
    if len(na):
        warnings.append(f"NaN in covariates, rows dropped per model before fitting: {na.to_dict()}")
    n_site = tr.groupby('site')['subject'].nunique()
    print(f"[CHECK {label}] train {len(tr)} rows / {tr['subject'].nunique()} subjects / {len(n_site)} sites")
    print(n_site.to_string())
    thin = n_site[n_site < min_subj]
    if len(thin):
        problems.append(f"training sites below {min_subj} subjects: {thin.to_dict()}")
    if df_eval is not None:
        unseen = set(global_type_clean(df_eval)['site'].dropna()) - set(n_site.index)
        if unseen:
            warnings.append(f"eval sites absent from training, their rows are dropped at evaluation: {sorted(unseen)}")
    for y in y_cols:
        if y not in tr.columns:
            warnings.append(f"{y} missing from training data, model skipped")
            continue
        v = tr[['site', 'subject', y]].replace([np.inf, -np.inf], np.nan).dropna(subset=[y])
        n = v.groupby('site')['subject'].nunique().reindex(n_site.index).fillna(0)
        low = n[n < min_subj]
        if len(low):
            warnings.append(f"{y}: sites below {min_subj} subjects once NaN dropped: {low.astype(int).to_dict()}")
        if v[y].nunique() < 2:
            warnings.append(f"{y} is constant or empty, model skipped")
    usable, _manifest = build_manifest(tr, global_type_clean(df_eval) if df_eval is not None else None, y_cols, x_vals, min_subj, label)
    for w in warnings:
        print(f"[CHECK {label}] WARNING {w}")
    if problems:
        for p in problems:
            print(f"[CHECK {label}] FAIL {p}")
        raise SystemExit(f"[CHECK {label}] pre-training check failed")
    print(f"[CHECK {label}] OK")
    return usable


def send_clean_to_r(df: pd.DataFrame, r_key: str = "data_r") -> str:
    """R-side hygiene: complete.cases + droplevels + factorization."""
    r.assign(r_key, pandas2ri.py2rpy(df))
    r(f"""
    suppressPackageStartupMessages(library(gamlss))
    if (requireNamespace("gamlss.add", quietly = TRUE)) {{
        suppressPackageStartupMessages(library(gamlss.add))
    }}
    {r_key} <- droplevels({r_key})
    {r_key} <- {r_key}[complete.cases({r_key}), ]
    if ('sex'  %in% names({r_key})) {r_key}$sex  <- as.factor({r_key}$sex)
    if ('site' %in% names({r_key})) {r_key}$site <- as.factor({r_key}$site)
    if ('eyes' %in% names({r_key})) {r_key}$eyes <- as.factor({r_key}$eyes)
    """)
    return r_key


def prepare_data_for_formula(df_all, r_key="data_r", standardize_age=False,
                             min_subjects_per_site=2, log=True):
    """One-shot dataset preparation for GAMLSS."""
    df = global_type_clean(df_all)
    df = df.replace([np.inf, -np.inf], np.nan)

    if standardize_age and "age" in df.columns:
        s = df["age"].std()
        if pd.notnull(s) and s > 0:
            df["age"] = (df["age"] - df["age"].mean()) / s

    if "site" in df.columns:
        df = filter_sparse_sites(df, "site", min_subjects_per_site)

    if log:
        print(f"[CLEANING] {len(df)} rows, "
              f"{df['site'].nunique() if 'site' in df else 'NA'} sites, "
              f"{df['sex'].nunique() if 'sex' in df else 'NA'} sexes, "
              f"{df['eyes'].nunique() if 'eyes' in df else 'NA'} eyes levels.")

    send_clean_to_r(df, r_key=r_key)
    return df


def load_and_clean(path):
    """Load a region-averaged CSV and apply standard cleaning."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.replace(' ', '')
    df.drop(columns=[c for c in df if 'integrated' in c.lower()], inplace=True, errors='ignore')


    if 'eyes' in df.columns:
        df['eyes'] = df['eyes'].map({'ec': 0, 'eo': 1})
        df['eyes'] = pd.to_numeric(df['eyes'], errors='coerce').astype('Int64')


    if 'site' in df.columns:
        df.loc[df['site'] == 'ds004577_unknown', 'site'] = (
            "NeurodevelopmentResearchUnit,UniversidadNacionalAutonomadeMexico_unknown")
        df['site'] = df['site'].apply(normalize_site)


    for c in ('fooof_r2_mean', 'rs_time_total', 'pct_retained'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')


    if 'rs_time_total' not in df.columns and 'og_epochs' in df.columns:
        df['rs_time_total'] = df['og_epochs'] * EPOCH_LEN

    return df.sort_values(['site','subject'], ascending=True).reset_index(drop=True)

def dedupe_by_features(df, meta_cols=None):
    """Drop rows with identical feature vectors (ignoring metadata columns)."""
    if meta_cols is None:
        meta_cols = ['subject', 'age', 'sex', 'site', 'eyes', 'pct_retained',
                     'fooof_r2_mean', 'rs_time_total', 'affected', 'diagnosis',
                     'montage', 'n_channels', 'rs_time', 'n_epochs',
                     'total_epochs', 'og_epochs']
    feat_cols = [c for c in df.columns if c not in meta_cols]
    if not feat_cols:
        print("[DEDUPE] No feature columns found, skipping dedup")
        return df
    n_before = len(df)
    df = df.drop_duplicates(subset=feat_cols, keep='first').reset_index(drop=True)
    dropped = n_before - len(df)
    if dropped > 0:
        print(f"[DEDUPE] Dropped {dropped} duplicate feature rows")
    return df


def _fit_is_sane(model_name):
    res = r(f"""
    m <- {model_name}
    y <- as.numeric(m$y); rg <- diff(range(y))
    c(max(min(y) - min(m$mu.fv), max(m$mu.fv) - max(y)) / rg, max(m$sigma.fv) / rg)
    """)
    mu_out, sig_rel = float(res[0]), float(res[1])
    ok = np.isfinite(mu_out) and np.isfinite(sig_rel) and mu_out <= 1.0 and sig_rel <= 10.0
    return ok, mu_out, sig_rel


def create_model_func_shash(model_name, x_vals, y_val, mu_formula, sigma_formula,
                            nu_formula, tau_formula, func_name='SHASH', iterations=500):
    """Factory for GAMLSS model fitting functions."""
    def model_func(data):


        apply_pvc_patch()
        cols = x_vals + [y_val]
        data_xy = prepare_data_for_formula(data[cols].dropna(), standardize_age=False)
        print(f"Fitting model {model_name}")
        rungs = [(mu_formula, sigma_formula, nu_formula)] + [
            (f['mu_formula'], f['sigma_formula'], f['nu_formula']) for f in LADDER_FALLBACKS]
        last_err = None
        for k, (mu_f, sigma_f, nu_f) in enumerate(rungs, 1):
            try:
                gamlss_model = Gamlss(model_name, x_vals, y_val)
                gamlss_model.fit(
                    r_code=f"""
                    setTimeLimit(elapsed = {RUNG_TIMEOUT_S}, transient = TRUE)
                    model <- gamlss(
                        y ~ {mu_f},
                        sigma.formula = ~ {sigma_f},
                        nu.formula = ~ {nu_f},
                        tau.formula = ~ {tau_formula},
                        family = {func_name}(),
                        method = mixed(500, 500)
                    )
                    """,
                    data=data_xy
                )
                ok, mu_out, sig_rel = _fit_is_sane(model_name)
                status = 'accepted' if ok else 'rejected_diverged'
            except Exception as e:
                ok, mu_out, sig_rel, status, last_err = False, np.nan, np.nan, 'rejected_error', e
            with open(LADDER_LOG, 'a') as fh:
                fh.write(f"{y_val},{k},{status},{mu_out:.3f},{sig_rel:.3f}\n")
            if ok:
                return gamlss_model
        raise RuntimeError(f"all df rungs failed for {y_val}") from last_err
    return model_func


def filter_sites_by_subject_count(df_train, df_test=None, threshold=10,
                                   subject_col='subject', site_col='site',
                                   remove=False, verbose=True):
    """Identify and optionally remove sites with too few subjects."""
    site_counts = (df_train.groupby(site_col)[subject_col]
                   .agg(['nunique', 'count']).reset_index())
    site_counts.columns = [site_col, 'n_unique_subjects', 'n_rows']
    site_counts = site_counts.sort_values('n_unique_subjects', ascending=False)

    sites_below = site_counts[site_counts['n_unique_subjects'] < threshold][site_col].tolist()
    sites_keep = site_counts[site_counts['n_unique_subjects'] >= threshold][site_col].tolist()

    if verbose:
        print(f"\n{'='*80}")
        print(f"SITE ANALYSIS (threshold = {threshold})")
        print(f"{'='*80}")
        print(f"Total: {len(site_counts)}, Keep: {len(sites_keep)}, Below: {len(sites_below)}")
        for _, row in site_counts.iterrows():
            status = "KEEP" if row[site_col] in sites_keep else "REMOVE"
            print(f"  {row[site_col]:50s} | {row['n_unique_subjects']:4d} subj | {status}")

    df_train_out = df_train.copy()
    df_test_out = df_test.copy() if df_test is not None else None

    if remove and sites_below:
        n_before_tr = len(df_train)
        df_train_out = df_train[df_train[site_col].isin(sites_keep)].copy()
        print(f"\n[REMOVAL] Train: {n_before_tr} → {len(df_train_out)} rows")

        if df_test is not None:
            n_before_te = len(df_test)
            df_test_out = df_test[df_test[site_col].isin(sites_keep)].copy()
            print(f"[REMOVAL] Test:  {n_before_te} → {len(df_test_out)} rows")

    return {
        'site_counts': site_counts,
        'sites_below_threshold': sites_below,
        'sites_to_keep': sites_keep,
        'df_train_filtered': df_train_out,
        'df_test_filtered': df_test_out,
    }


def concat_results(main_folder):
    """Concatenate all evaluation CSVs in a model folder."""
    eval_dir = os.path.join(main_folder, 'evaluation_results')
    out_path = os.path.join(main_folder, 'all_evaluations_aggregated.csv')
    csv_files = sorted(glob.glob(os.path.join(eval_dir, "*.csv")))
    print(f"Found {len(csv_files)} evaluation CSVs")

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df["source_file"] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}: {e}")

    if not dfs:
        raise RuntimeError("No CSVs could be read.")

    all_evals = pd.concat(dfs, ignore_index=True)
    all_evals.to_csv(out_path, index=False)
    print(f"Saved aggregated evaluations ({all_evals.shape}) → {out_path}")


BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def is_band_col(c):
    return (any(c.endswith(b) for b in BANDS)
            and "ratio" not in c.lower()
            and not c.endswith("_dB")
            and not c.endswith("PAF"))


def to_db(df, cols):
    """10*log10 transform for band power columns."""
    x = df[cols].copy()
    for c in cols:
        arr = x[c].to_numpy(dtype=float)
        arr[~np.isfinite(arr) | (arr <= 0)] = np.nan
        x[c] = 10.0 * np.log10(arr)
    x.columns = [f"{c}_dB" for c in cols]
    return x


def to_log_ratio(df, ratio_cols, eps=1e-12):
    """Natural log transform for ratio columns."""
    out = pd.DataFrame(index=df.index)
    for c in ratio_cols:
        x = pd.to_numeric(df[c], errors='coerce')
        x = x.where(np.isfinite(x))
        pos_min = np.nanmin(x[x > 0]) if np.any(x > 0) else None
        floor = max(eps, (pos_min * 1e-6) if pos_min is not None else eps)
        out[c + "_log"] = np.log(np.clip(x, floor, None))
    return out


formulaC = {
    'mu_formula':    'pvc(age, by = as.factor(sex), df = 4) + as.factor(eyes) + pct_retained + fooof_r2_mean + rs_time_total + re(random = ~1 | as.factor(site))',
    'sigma_formula': 'pvc(age, df = 3) + as.factor(sex) + as.factor(eyes) + pct_retained + fooof_r2_mean + rs_time_total',
    'nu_formula':    'pvc(age, df = 2) + as.factor(sex) + as.factor(eyes) + pct_retained ',
    'tau_formula':   '1'
}


def _make_df_formula(mu_df, sigma_df, nu_df):
    return {
        'mu_formula':    f'pvc(age, by = as.factor(sex), df = {mu_df}) + as.factor(eyes) + pct_retained + fooof_r2_mean + rs_time_total + re(random = ~1 | as.factor(site))',
        'sigma_formula': f'pvc(age, df = {sigma_df}) + as.factor(sex) + as.factor(eyes) + pct_retained + fooof_r2_mean + rs_time_total',
        'nu_formula':    f'pvc(age, df = {nu_df}) + as.factor(sex) + as.factor(eyes) + pct_retained ',
        'tau_formula':   '1'
    }

df_432_current = formulaC
df_543_proposed = _make_df_formula(5, 4, 3)
df_654 = _make_df_formula(6, 5, 4)
LADDER_FALLBACKS = [df_543_proposed, df_432_current]


print("=" * 80)
print(f"Loading data (ICA={RUN_ICA})")
print("=" * 80)

train_df = dedupe_by_features(load_and_clean(os.path.join(TRAINING_DIR, TRAINING_FILE)))
test_df  = dedupe_by_features(load_and_clean(os.path.join(TRAINING_DIR, TEST_FILE)))

train_df.rename(columns={'diagnosis': 'affected'}, inplace=True)
test_df.rename(columns={'diagnosis': 'affected'}, inplace=True)

print(f"Training: {len(train_df)} rows, {train_df['subject'].nunique()} subjects")
print(f"Test:     {len(test_df)} rows, {test_df['subject'].nunique()} subjects")

PAF_FALLBACK_FLOOR = 8.203125

def flag_no_alpha_peak(df, paf_cols, floor=PAF_FALLBACK_FLOOR, tol=1e-9, verbose=True):
    """Flag the null PAF cells that sit on the argmax-fallback floor (no real alpha peak detected)."""
    df = df.copy()
    for col in paf_cols:
        if col not in df.columns:
            continue
        mask = (df[col] - floor).abs() < tol
        n = mask.sum()
        if n and verbose:
            n_valid = df[col].notna().sum()
            print(f"[NO-PEAK] {col}: {n}/{n_valid} rows at fallback floor "
                  f"({floor}) -- nulling to NaN")
        df.loc[mask, col] = np.nan
    return df


dt, df_test = train_df.copy(), test_df.copy()


required_cols = ['subject', 'age', 'sex', 'site', 'eyes', 'pct_retained',
                 'fooof_r2_mean', 'rs_time_total', 'affected']


old_site = "UniversityofPittsburghSchoolofMedicine_ElektaNeuromagVectorview"
new_site = "UniversityofPittsburghSchoolofMedicine_ElektaNeuromagVectorviewwithEasycapcap"
dt.loc[dt['site'] == old_site, 'site'] = new_site
df_test.loc[df_test['site'] == old_site, 'site'] = new_site


for col in ['site']:
    dt[col] = pd.Categorical(dt[col])
    df_test[col] = pd.Categorical(df_test[col], categories=dt[col].cat.categories)

a = check_test_sites(dt, df_test)
if a:
    dt, df_test = add_extra_site_data(dt, df_test, fraction=0.1)

for c in ['sex', 'eyes']:
    if dt[c].dtype == 'object':
        dt[c] = pd.Categorical(dt[c].map({'f': '0', 'm': '1'}).astype(str), categories=['0', '1'])
        df_test[c] = pd.Categorical(df_test[c].map({'f': '0', 'm': '1'}).astype(str), categories=['0', '1'])
    else:
        dt[c] = pd.Categorical(dt[c].astype(int).astype(str), categories=['0', '1'])
        df_test[c] = pd.Categorical(df_test[c].astype(int).astype(str), categories=['0', '1'])


for c in ['pct_retained', 'fooof_r2_mean', 'rs_time_total']:
    dt[c] = pd.to_numeric(dt[c], errors='coerce')
    df_test[c] = pd.to_numeric(df_test[c], errors='coerce')

dt['site'] = pd.Categorical(dt['site'])
df_test['site'] = pd.Categorical(df_test['site'], categories=dt['site'].cat.categories)


band_cols    = [c for c in dt.columns if is_band_col(c)]
ratio_cols   = [c for c in dt.columns if c.endswith("_ratio")]
paf_cols     = [c for c in dt.columns if c.endswith("_PAF")]
oneoverf_cols = [c for c in dt.columns if 'oneoverf' in c.lower()]


train_db      = to_db(dt, band_cols)
test_db       = to_db(df_test, band_cols)
train_rat_log = to_log_ratio(dt, ratio_cols)
test_rat_log  = to_log_ratio(df_test, ratio_cols)


for col_list in [band_cols, paf_cols, oneoverf_cols]:
    for c in col_list:
        if c not in df_test.columns:
            print(f"[WARN] Column {c} missing in test, filling with NaN")
            df_test[c] = np.nan

train_all = pd.concat([dt[required_cols], dt[band_cols], train_db, dt[paf_cols],
                       train_rat_log, dt[oneoverf_cols]], axis=1)
test_all  = pd.concat([df_test[required_cols], df_test[band_cols], test_db,
                       df_test[paf_cols], test_rat_log, df_test[oneoverf_cols]], axis=1)

train_all = flag_no_alpha_peak(train_all, paf_cols)
test_all  = flag_no_alpha_peak(test_all, paf_cols)

print("\n[AGE-CAP] dropping test rows beyond per-(sex,eyes) training max age...")
_before_n = len(test_all)
_keep_mask = pd.Series(True, index=test_all.index)
for _sex in pd.unique(test_all['sex'].dropna()):
    for _eyes in pd.unique(test_all['eyes'].dropna()):
        _tr_max = train_all.loc[
            (train_all['sex'] == _sex) & (train_all['eyes'] == _eyes), 'age'
        ].max()
        if pd.isna(_tr_max):
            continue
        _over_mask = (
            (test_all['sex'] == _sex) & (test_all['eyes'] == _eyes) & (test_all['age'] > _tr_max)
        )
        if _over_mask.any():
            print(f"  sex={_sex} eyes={_eyes}: train max age={_tr_max}, "
                  f"dropping {_over_mask.sum()} test rows above it")
        _keep_mask &= ~_over_mask
test_all = test_all[_keep_mask].reset_index(drop=True)
print(f"[AGE-CAP] test_all: {_before_n} -> {len(test_all)} rows")


result = filter_sites_by_subject_count(
    df_train=train_all, df_test=test_all,
    threshold=SUBJ_SITE_THRESHOLD, subject_col='subject',
    site_col='site', remove=True, verbose=True
)

train_filtered = result['df_train_filtered']
test_filtered  = result['df_test_filtered']

print(f"\n[PRE-CLEANING] Train: {train_filtered['subject'].nunique()} subjects, "
      f"{train_filtered['site'].nunique()} sites")

train_filtered = prepare_data_for_formula(train_filtered, standardize_age=False)
test_filtered  = prepare_data_for_formula(test_filtered, standardize_age=False)

a = check_test_sites(train_filtered, test_filtered)
if a:
    train_filtered, test_filtered = add_extra_site_data(train_filtered, test_filtered, fraction=0.2)


clean_dir = os.path.join(TRAINING_DIR, 'cleaned')
os.makedirs(clean_dir, exist_ok=True)
if not ONLY_FEATURES:
    train_filtered.to_csv(os.path.join(clean_dir, f'train_all_clean{ICA_TAG}.csv'), index=False)
    test_filtered.to_csv(os.path.join(clean_dir, f'test_all_clean{ICA_TAG}.csv'), index=False)
    if CLEAN_ONLY:
        print(f"Cleaned tables written to {clean_dir}")
        sys.exit(0)

train_all = train_filtered.copy()
test_all  = test_filtered.copy()
print(f"[POST-CLEANING] Train: {train_all['subject'].nunique()} subjects, "
      f"{train_all['site'].nunique()} sites")


band_cols      = [c for c in train_all.columns if is_band_col(c)]
logbands       = [c for c in train_all.columns if c.endswith("_dB")]
paf_cols       = [c for c in train_all.columns if c.endswith("_PAF")]
oneoverf       = [c for c in train_all.columns if 'oneoverf' in c.lower()]
ratio_log_cols = [c for c in train_all.columns if c.endswith("_ratio_log")]

DB_FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'PAF', 'oneoverf',
               'oneoverfintercept', 'theta_beta_ratio_log', 'theta_alpha_ratio_log',
               'fast_slow_ratio_log']
REGIONS = ['LeftFrontalLobe', 'RightFrontalLobe', 'MedianFrontalLobe',
           'LeftParietalLobe', 'RightParietalLobe', 'MedianParietalLobe',
           'LeftTemporalLobe', 'RightTemporalLobe',
           'LeftOccipitalLobe', 'RightOccipitalLobe', 'MedianOccipitalLobe']
y_val_columns = [f"{reg}_{feat}" for reg in REGIONS for feat in DB_FEATURES]
assert all(c in train_all.columns for c in y_val_columns) and len(y_val_columns) == 121
if ONLY_FEATURES:
    y_val_columns = [c for c in y_val_columns if c in ONLY_FEATURES.split(',')]

print(f"\nTarget features: {len(y_val_columns)}")
print(f"  Bands: {len(band_cols)}, dB: {len(logbands)}, PAF: {len(paf_cols)}, "
      f"Ratios(log): {len(ratio_log_cols)}, 1/f: {len(oneoverf)}")


affect_mask = (~test_all["affected"].isin(["control", "no_diagnosis"])).values

num_cores = min(args.num_cores or mp.cpu_count(), len(y_val_columns))


print("\n" + "=" * 80)
print("TRAINING: ALL (EO + EC combined)")
print("=" * 80)


ACTIVE_FORMULAS = [df_654]
ACTIVE_FORMULA_NAMES = ['formula1']
main_folder_all = os.path.join(MODEL_BASE, f'PVC_formulaC{ICA_TAG}')
print(f"DF variant(s) this run: {ACTIVE_FORMULA_NAMES} -> {main_folder_all}")

os.makedirs(main_folder_all, exist_ok=True)
if not os.path.exists(LADDER_LOG):
    with open(LADDER_LOG, 'w') as fh:
        fh.write("feature,rung,status,mu_out,sigma_rel\n")

affect_mask = (~test_all["affected"].isin(["control", "no_diagnosis"])).values

y_val_columns = pre_training_check(train_all, test_all, y_val_columns,
                   ["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"],
                   SUBJ_SITE_THRESHOLD, 'main')

comparison_df, convergence_df, summary_df, eval_results = run_multiple_formula_models(
    create_model_func=create_model_func_shash,
    y_val_columns=y_val_columns,
    df_train=train_all,
    eval_data=test_all,
    affected=affect_mask,
    formulas=ACTIVE_FORMULAS,
    formula_names=ACTIVE_FORMULA_NAMES,
    x_vals=["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"],
    main_folder=main_folder_all,
    save_log=True,
    num_cores=num_cores,
    force_overwrite=True,
    save_models=True,
    use_multiprocessing=MULTIPROCESSING,
    func_name="SHASH",
)

print(f"\nModels trained for {len(y_val_columns)} targets x {len(ACTIVE_FORMULA_NAMES)} "
      f"df variant(s): {ACTIVE_FORMULA_NAMES}")


eval_dir_all = os.path.join(main_folder_all, 'evaluation_results')
os.makedirs(eval_dir_all, exist_ok=True)
save_dir_all = os.path.join(main_folder_all, 'model_cache', 'saved_models')
formula_name_list = ACTIVE_FORMULA_NAMES
per_formula_clean = {
    fname: evaluate_features_clean(
        y_val_columns=y_val_columns, model_dir=save_dir_all,
        train_all=train_all, test_all=test_all,
        x_vals=["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"],
        formula_name=fname, func_name="SHASH", model_loader=Gamlss.load_model,
    )
    for fname in formula_name_list
}
for y_val in y_val_columns:
    cols = []
    for fname in formula_name_list:
        d = per_formula_clean[fname].get(y_val)
        if d is None:
            continue
        cols.append(d.set_index(['Metric', 'Category'])['Value'].rename(fname))
    if cols:
        merged = pd.concat(cols, axis=1).reset_index()
        merged.to_csv(os.path.join(eval_dir_all, f'{y_val}_evaluation.csv'), index=False)
concat_results(main_folder_all)


print("\n" + "=" * 80)
print("BEST DF VARIANT PER FEATURE (by BIC)")
print("=" * 80)
bic_cols = [f'{fname}_BIC' for fname in formula_name_list if f'{fname}_BIC' in comparison_df.columns]
for _, row in comparison_df.iterrows():
    vals = {c.replace('_BIC', ''): row[c] for c in bic_cols if pd.notna(row[c])}
    if vals:
        best = min(vals, key=vals.get)
        print(f"  {row['y_val']:45s} best={best:15s} " + "  ".join(f"{k}={v:.1f}" for k, v in vals.items()))
