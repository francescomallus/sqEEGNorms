"""Retrain the normative models on a variant of the training set, or on a random re-split of the reference cohort.

Retrains the 121 models of the production formula (df 6, 5, 4 with the df ladder and divergence guard) and evaluates
them on the held-out participants with the per-feature-clean evaluator.

--variant
  controls  participants without a diagnosis only (train_all_clean_CONTROLONLY.csv), same held-out set as production
  ec, eo    eyes-closed or eyes-open recordings only (the eyes term is dropped from the formula)
  tdbrain   training set with the external site included (train_all_clean_TDB.csv, test_all_clean_TDB.csv)
  resplit   random re-split k (--split k, seed k): the reference cohort (training individuals plus the held-out
            reference individuals) is divided again with the production policy (a fixed proportion of the controls of
            each site, at least one, and a fixed proportion of the no_diagnosis individuals go to the held-out set),
            and the same formula is refitted; measures how much the trajectories depend on the split. The assignments
            are written to <models_dir>/RESPLIT/split_assignments_<k>.csv.

Inputs:  <training_dir>/cleaned/ with train_all_clean.csv and test_all_clean.csv (from prepare_training_files.py /
         train_models.py) and, for the variants, train_all_clean_CONTROLONLY.csv (the rows of train_all_clean.csv of the
         participants without a diagnosis), train_all_clean_TDB.csv and test_all_clean_TDB.csv (the training and test files
         with the external site added), prepared by the user in the same format
Outputs: <models_dir>/VARIANTS/<variant>/ or <models_dir>/RESPLIT/split<k>/ with model_cache/saved_models/
         model_<feature>_<variant|split k>.rds, evaluation_results/ and ladder_log*.csv

Usage:
    python variants_training.py --variant ec --training_dir train_test_files --models_dir models [--only_features LIST]
    python variants_training.py --variant resplit --split 0 --training_dir train_test_files --models_dir models
"""

import argparse
import logging
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

import rpy2.robjects as ro
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.robjects import r, pandas2ri
pandas2ri.activate()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '4_Training'))

from normgamlss.gamlss_main import Gamlss
from normgamlss.model_utils import run_multiple_formula_models

parser = argparse.ArgumentParser(description="Retrain the normative models on a training variant or a random re-split")
parser.add_argument('--variant', required=True, choices=['controls', 'ec', 'eo', 'tdbrain', 'resplit'])
parser.add_argument('--split', type=int, default=None, help="Re-split index = seed (0 to 9), with --variant resplit")
parser.add_argument('--training_dir', required=True, help="Directory with cleaned/ (train and test CSVs)")
parser.add_argument('--models_dir', required=True, help="Output directory for the models")
parser.add_argument('--only_features', default='', help="Comma-separated list of models to train (default: all 121)")
parser.add_argument('--ladder_tag', default='', help="Suffix of the ladder log file, used when models are trained in separate jobs")
parser.add_argument('--rung_timeout_s', type=int, default=999999999, help="Time limit of one fit in seconds (default: none)")
parser.add_argument('--num_cores', type=int, default=0, help="Worker processes (default: all cores)")
args = parser.parse_args()

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')
rpy2_logger.setLevel(logging.ERROR)

PVC_PATCH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          '..', '5_Z_scores_calculation', 'gamlss_pvc_patched.R'))


def apply_pvc_patch():
    ro.r(f'''
    suppressPackageStartupMessages(library(gamlss))
    if (requireNamespace("gamlss.add", quietly=TRUE)) suppressPackageStartupMessages(library(gamlss.add))
    source("{PVC_PATCH}")
    assignInNamespace("gamlss.pvc", .patched_gamlss_pvc, ns="gamlss")
    ''')


apply_pvc_patch()

VARIANT = args.variant
if VARIANT == 'resplit' and args.split is None:
    parser.error("--variant resplit needs --split")
EYES_TERM = '' if VARIANT in ('ec', 'eo') else ' + as.factor(eyes)'
FORMULA_TAG = 'df654'


def _make_df_formula(mu_df, sigma_df, nu_df):
    return {
        'mu_formula':    f'pvc(age, by = as.factor(sex), df = {mu_df}){EYES_TERM} + pct_retained + fooof_r2_mean + rs_time_total + re(random = ~1 | as.factor(site))',
        'sigma_formula': f'pvc(age, df = {sigma_df}) + as.factor(sex){EYES_TERM} + pct_retained + fooof_r2_mean + rs_time_total',
        'nu_formula':    f'pvc(age, df = {nu_df}) + as.factor(sex){EYES_TERM} + pct_retained ',
        'tau_formula':   '1'
    }


FORMULA_TO_TEST = _make_df_formula(6, 5, 4)
LADDER_FALLBACKS = [_make_df_formula(5, 4, 3), _make_df_formula(4, 3, 2)]
LADDER_LOG = None
RUNG_TIMEOUT_S = args.rung_timeout_s

MIN_SUBJ_PER_SITE = 10
FUNC_NAME = 'SHASH'
X_VALS = ["age", "sex"] + ([] if VARIANT in ('ec', 'eo') else ["eyes"]) + ["site", "pct_retained", "fooof_r2_mean", "rs_time_total"]

CLEAN_DIR = os.path.join(args.training_dir, 'cleaned')
CLEAN_TRAIN_CSV = os.path.join(CLEAN_DIR, {'controls': 'train_all_clean_CONTROLONLY.csv', 'tdbrain': 'train_all_clean_TDB.csv'}.get(VARIANT, 'train_all_clean.csv'))
CLEAN_TEST_CSV = os.path.join(CLEAN_DIR, 'test_all_clean_TDB.csv' if VARIANT == 'tdbrain' else 'test_all_clean.csv')
if VARIANT == 'resplit':
    MODEL_BASE = os.path.join(args.models_dir, 'RESPLIT', f'split{args.split}')
    ASSIGN_DIR = os.path.join(args.models_dir, 'RESPLIT')
else:
    MODEL_BASE = os.path.join(args.models_dir, 'VARIANTS', VARIANT)
CONTROL_FRAC_PER_SITE = 0.146
NODIAG_FRAC = 0.299
HEALTHY = ('control', 'no_diagnosis')

DB_FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'PAF', 'oneoverf',
               'oneoverfintercept', 'theta_beta_ratio_log', 'theta_alpha_ratio_log',
               'fast_slow_ratio_log']
REGIONS = ['LeftFrontalLobe', 'RightFrontalLobe', 'MedianFrontalLobe',
           'LeftParietalLobe', 'RightParietalLobe', 'MedianParietalLobe',
           'LeftTemporalLobe', 'RightTemporalLobe',
           'LeftOccipitalLobe', 'RightOccipitalLobe', 'MedianOccipitalLobe']


def global_type_clean(df):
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


def filter_sparse_sites(df, site_col="site", min_n=2):
    if site_col not in df.columns:
        return df
    df = df.copy()
    vc = df[site_col].value_counts(dropna=False)
    sparse = set(vc[vc < min_n].index)
    if sparse:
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
    from model_inputs import build_manifest
    usable, _manifest = build_manifest(tr, global_type_clean(df_eval) if df_eval is not None else None, y_cols, x_vals, min_subj, label)
    for w in warnings:
        print(f"[CHECK {label}] WARNING {w}")
    if problems:
        for p in problems:
            print(f"[CHECK {label}] FAIL {p}")
        raise SystemExit(f"[CHECK {label}] pre-training check failed")
    print(f"[CHECK {label}] OK")
    return usable


def send_clean_to_r(df, r_key="data_r"):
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
                             min_subjects_per_site=2, log=False):
    df = global_type_clean(df_all)
    df = df.replace([np.inf, -np.inf], np.nan)
    if "site" in df.columns:
        df = filter_sparse_sites(df, "site", min_subjects_per_site)
    send_clean_to_r(df, r_key=r_key)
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
    """Factory for GAMLSS fitting fns. Re-applies the pvc patch inside the worker
    process (harmless if already applied) before fitting, so predictAll in the
    subsequent held-out evaluation is guaranteed to use the patched smoother."""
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


def concat_results(main_folder):
    import glob
    eval_dir = os.path.join(main_folder, 'evaluation_results')
    out_path = os.path.join(main_folder, 'all_evaluations_aggregated.csv')
    csv_files = sorted(glob.glob(os.path.join(eval_dir, "*.csv")))
    if not csv_files:
        print(f"[concat] no eval CSVs in {eval_dir}")
        return
    dfs = []
    for f in csv_files:
        try:
            d = pd.read_csv(f)
            d["source_file"] = os.path.basename(f)
            dfs.append(d)
        except Exception as e:
            print(f"[concat] skip {f}: {e}")
    if dfs:
        pd.concat(dfs, ignore_index=True).to_csv(out_path, index=False)
        print(f"[concat] wrote {out_path}")


def build_target_columns(df):
    """The 121 dB-set models (11 features x 11 regions); ONLY_FEATURES restricts a run."""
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


def resplit_assignment(subject_info, seed, frac=CONTROL_FRAC_PER_SITE):
    """Set of held-out subjects under the production policy with this seed."""
    rng = np.random.RandomState(seed)
    held = []
    ctrl = subject_info[subject_info['affected'] == 'control']
    for _, g in ctrl.groupby(ctrl['site'].astype(str)):
        k = max(1, int(round(frac * len(g))))
        held += list(rng.choice(np.sort(g['subject'].values), k, replace=False))
    nd = np.sort(subject_info.loc[subject_info['affected'] == 'no_diagnosis', 'subject'].values)
    held += list(rng.choice(nd, int(round(NODIAG_FRAC * len(nd))), replace=False))
    return set(held)


def load_corpus():
    tr = pd.read_csv(CLEAN_TRAIN_CSV, low_memory=False)
    te = pd.read_csv(CLEAN_TEST_CSV, low_memory=False)
    te = te[te['affected'].isin(HEALTHY)]
    if 'affected' not in tr.columns:
        tr['affected'] = 'control'
    df = pd.concat([tr, te], ignore_index=True)
    df['subject'] = df['subject'].astype(str)
    # normalize covariate dtypes the engine expects (str categories for sex/eyes)
    for c in ('sex', 'eyes'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('Int64').astype(str)
    for c in ('pct_retained', 'fooof_r2_mean', 'rs_time_total', 'age'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def main():
    global LADDER_LOG
    if VARIANT == 'resplit':
        df = load_corpus()
        y_val_columns = build_target_columns(df)
        info = df[['subject', 'site', 'affected']].drop_duplicates('subject')
        held = resplit_assignment(info, args.split)
        df['fold'] = df['subject'].isin(held).astype(int)
        os.makedirs(ASSIGN_DIR, exist_ok=True)
        (pd.DataFrame({'subject': info['subject'], 'set': np.where(info['subject'].isin(held), 'heldout', 'train')})
         .to_csv(os.path.join(ASSIGN_DIR, f'split_assignments_{args.split}.csv'), index=False))
        label = f'split{args.split}'
        df_train = df[df['fold'] == 0].reset_index(drop=True)
        eval_data = df[df['fold'] == 1].reset_index(drop=True)
    else:
        label = VARIANT
        df_train = load_split(CLEAN_TRAIN_CSV)
        eval_data = load_split(CLEAN_TEST_CSV)
        y_val_columns = build_target_columns(df_train)
        if VARIANT in ('ec', 'eo'):
            eyes = '0' if VARIANT == 'ec' else '1'
            df_train = df_train[df_train['eyes'] == eyes].reset_index(drop=True)
            eval_data = eval_data[eval_data['eyes'] == eyes].reset_index(drop=True)
        n_site = df_train.groupby('site')['subject'].nunique()
        thin = list(n_site[n_site < MIN_SUBJ_PER_SITE].index)
        df_train = df_train[~df_train['site'].isin(thin)].reset_index(drop=True)
        eval_data = eval_data[eval_data['site'].isin(df_train['site'].unique())].reset_index(drop=True)
        print(f"[{VARIANT}] sites dropped (< {MIN_SUBJ_PER_SITE} training subjects): {thin}")

    main_folder = MODEL_BASE
    os.makedirs(main_folder, exist_ok=True)
    tag = f"_{args.ladder_tag}" if args.ladder_tag else ''
    LADDER_LOG = os.path.join(main_folder, f"ladder_log{tag if VARIANT == 'resplit' else '_' + (args.ladder_tag or 'all')}.csv")
    if not os.path.exists(LADDER_LOG):
        with open(LADDER_LOG, 'w') as fh:
            fh.write("feature,rung,status,mu_out,sigma_rel\n")

    # pvc(age, by = sex) predicts NaN beyond the training-age support of each (sex, eyes) stratum
    _n0 = len(eval_data)
    _keep = pd.Series(True, index=eval_data.index)
    for _sex in pd.unique(df_train['sex'].dropna()):
        for _eyes in pd.unique(df_train['eyes'].dropna()):
            _tmax = df_train.loc[(df_train['sex'] == _sex) & (df_train['eyes'] == _eyes), 'age'].max()
            if pd.isna(_tmax):
                continue
            _keep &= ~((eval_data['sex'] == _sex) & (eval_data['eyes'] == _eyes) & (eval_data['age'] > _tmax))
    eval_data = eval_data[_keep].reset_index(drop=True)
    print(f"[{label}] train={len(df_train)} rows / {df_train['subject'].nunique()} subj | "
          f"eval={len(eval_data)} rows / {eval_data['subject'].nunique()} subj "
          f"(age-cap dropped {_n0 - len(eval_data)} held-out rows) | {len(y_val_columns)} target features")

    num_cores = args.num_cores if args.num_cores > 0 else min(int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count())), len(y_val_columns))

    y_val_columns = pre_training_check(df_train, eval_data, y_val_columns, X_VALS, MIN_SUBJ_PER_SITE, label)

    if VARIANT == 'resplit':
        eval_arg = eval_data
        affected = np.where(eval_data["affected"].isin(["control", "no_diagnosis"]), None, eval_data["affected"])
    else:
        eval_arg, affected = None, None
    run_multiple_formula_models(
        create_model_func=create_model_func_shash,
        y_val_columns=y_val_columns,
        df_train=df_train,
        eval_data=eval_arg,
        affected=affected,
        formulas=[FORMULA_TO_TEST],
        formula_names=[label],
        x_vals=X_VALS,
        main_folder=main_folder,
        save_log=True,
        num_cores=num_cores,
        force_overwrite=True,
        save_models=True,
        use_multiprocessing=True,
        func_name=FUNC_NAME,
    )

    from eval_utils_clean import evaluate_features_clean
    eval_dir = os.path.join(main_folder, 'evaluation_results')
    os.makedirs(eval_dir, exist_ok=True)
    clean_results = evaluate_features_clean(
        y_val_columns=y_val_columns, model_dir=os.path.join(main_folder, 'model_cache', 'saved_models'),
        train_all=df_train, test_all=eval_data,
        x_vals=X_VALS, formula_name=label, func_name=FUNC_NAME,
        model_loader=Gamlss.load_model,
    )
    for y_val, d in clean_results.items():
        d.rename(columns={'Value': label}).to_csv(os.path.join(eval_dir, f'{y_val}_evaluation.csv'), index=False)
    concat_results(main_folder)
    print(f"\n[{label}] DONE. {len(y_val_columns)} features -> {main_folder}")


if __name__ == '__main__':
    main()
