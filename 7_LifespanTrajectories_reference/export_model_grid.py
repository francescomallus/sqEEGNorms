"""Evaluate the 121 production models on an age grid (sex x eyes) and write one long table:
mu, sigma, nu, tau and the centiles, at the reference covariates (most frequent training site,
retained epochs 1, mean FOOOF fit and recording time). Past the training age range mu is extrapolated
linearly and sigma/nu/tau are held constant.

Reads (below $SQEEGNORMS_ROOT): 4_Training/models, 4_Training/train_test_files/cleaned and
5_Z_scores_calculation/results/formula_selection_details.csv.
Writes: 7_LifespanTrajectories_reference/model_grid/model_grid.csv

Usage:
    SQEEGNORMS_ROOT=/path/to/project python export_model_grid.py
"""
import os, time
from pathlib import Path
import numpy as np, pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import r as R, pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
pandas2ri.activate()
rpy2_logger.setLevel(40)

if 'CONDA_PREFIX' in os.environ:
    os.environ['R_LIBS_USER'] = os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'R', 'library')

ROOT = Path(os.environ['SQEEGNORMS_ROOT'])
CODE_DIR = Path(__file__).resolve().parents[1]
PVC_PATCH = CODE_DIR / '5_Z_scores_calculation' / 'gamlss_pvc_patched.R'
EXTRAPOLATE = CODE_DIR / '5_Z_scores_calculation' / 'gamlss_extrapolate.R'
MODEL_DIR = ROOT / '4_Training' / 'models' / 'PVC_formulaC' / 'model_cache' / 'saved_models'
TRAIN_CSV = ROOT / '4_Training' / 'train_test_files' / 'cleaned' / 'train_all_clean.csv'
SELECTION_CSV = ROOT / '5_Z_scores_calculation' / 'results' / 'formula_selection_details.csv'

R("""
suppressPackageStartupMessages(library(gamlss))
suppressPackageStartupMessages(library(gamlss.dist))
if (requireNamespace("gamlss.add", quietly=TRUE))
    suppressPackageStartupMessages(library(gamlss.add))

source("@PVC_PATCH@")
assignInNamespace("gamlss.pvc", .patched_gamlss_pvc, ns="gamlss")
source("@EXTRAPOLATE@")

prepare_data <- function(df) {
    if ('sex'  %in% names(df)) df$sex  <- as.factor(df$sex)
    if ('site' %in% names(df)) df$site <- as.factor(df$site)
    if ('eyes' %in% names(df)) df$eyes <- as.factor(df$eyes)
    df
}
""".replace("@PVC_PATCH@", str(PVC_PATCH)).replace("@EXTRAPOLATE@", str(EXTRAPOLATE)))

R(r'''
export_params_r <- function(fit_path, newdata_py, train_py, probs_py) {
    fit <- try(readRDS(fit_path), silent=TRUE)
    if (inherits(fit, "try-error")) return(NULL)
    td <- prepare_data(train_py); nd <- prepare_data(newdata_py); probs <- as.numeric(probs_py)
    nd_clamped <- nd; nd_clamped$age <- pmin(pmax(nd_clamped$age, xl_r), xr_r)
    for (nm in intersect(names(nd_clamped), names(td)))
        if (is.factor(td[[nm]])) nd_clamped[[nm]] <- factor(as.character(nd_clamped[[nm]]), levels=levels(td[[nm]]))
    fit$call$data <- td
    if (!is.null(fit$call$subset)) fit$call$subset <- NULL
    if (!is.null(fit$mu.coefSmo)) for (i in seq_along(fit$mu.coefSmo)) if (inherits(fit$mu.coefSmo[[i]], "lme")) fit$mu.coefSmo[[i]]$data <- td
    pa <- try(suppressWarnings(predictAll(fit, newdata=nd_clamped, type="link")), silent=TRUE)
    if (inherits(pa, "try-error")) return(NULL)
    fam <- fit$family
    qfun <- try({ if (methods::is(fam, "gamlss.family")) fam@qfun else getFromNamespace(paste0("q", as.character(fam)[1]), "gamlss.dist") }, silent=TRUE)
    if (inherits(qfun, "try-error")) return(NULL)
    sex_vec <- as.character(nd$sex); ages <- nd$age
    ext <- function(p) if (!is.null(pa[[p]])) extrapolate_param(fit, p, ages, sex_vec, as.numeric(pa[[p]]), xl_r, xr_r) else NULL
    inv <- function(p) make.link.gamlss(fit[[paste0(p, ".link")]])$linkinv
    e <- list(mu=ext("mu"), sigma=ext("sigma"), nu=ext("nu"), tau=ext("tau"))
    val <- lapply(names(e), function(p) if (!is.null(e[[p]])) inv(p)(e[[p]]) else rep(NA_real_, length(ages))); names(val) <- names(e)
    args0 <- list(mu=val$mu, sigma=val$sigma, nu=val$nu, tau=val$tau)
    cm <- sapply(probs, function(pv) { a <- c(list(p=pv), args0); a <- a[intersect(names(a), names(formals(qfun)))]; as.numeric(do.call(qfun, a)) })
    if (is.null(dim(cm))) cm <- cbind(cm)
    colnames(cm) <- paste0("c", probs)
    data.frame(age=ages, mu=val$mu, sigma=val$sigma, nu=val$nu, tau=val$tau, cm, check.names=FALSE)
}
''')

AGE = np.arange(1.0, 90.0001, 0.25)
PROBS = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
OUT = str(ROOT / "7_LifespanTrajectories_reference" / "model_grid")
os.makedirs(OUT, exist_ok=True)
train = pd.read_csv(TRAIN_CSV, low_memory=False)
selection = pd.read_csv(SELECTION_CSV)
sel = dict(zip(selection['feature'], selection['chosen_formula']))
rows, failed = [], []
t0 = time.time()
for k, (feature, formula) in enumerate(sorted(sel.items())):
    mp = os.path.join(MODEL_DIR, f"model_{feature}_{formula}.rds")
    if not os.path.exists(mp): failed.append((feature, 'no model file')); continue
    cols = [c for c in ['age','sex','site','eyes','pct_retained','fooof_r2_mean','rs_time_total', feature] if c in train.columns]
    tf = train[cols].dropna(subset=[feature]).copy()
    if tf.empty: failed.append((feature, 'no data')); continue
    ref_site = tf['site'].mode()[0]; fo = float(tf['fooof_r2_mean'].mean()); rt = float(tf['rs_time_total'].mean())
    for sex in (0, 1):
        for eyes in (0, 1):
            nd = pd.DataFrame({'age': AGE, 'sex': str(sex), 'eyes': str(eyes), 'site': ref_site, 'pct_retained': 1.0,
                               'fooof_r2_mean': fo, 'rs_time_total': rt, feature: 0.0})
            with localconverter(ro.default_converter + pandas2ri.converter):
                R.assign("nd_py", nd); R.assign("tr_py", tf); R.assign("probs_py", ro.FloatVector(PROBS))
            R.assign("xl_r", float(tf['age'].min())); R.assign("xr_r", float(tf['age'].max()))
            try:
                res = R(f'export_params_r("{mp}", nd_py, tr_py, probs_py)')
                with localconverter(ro.default_converter + pandas2ri.converter):
                    d = ro.conversion.rpy2py(res)
            except Exception as ex:
                failed.append((feature, f'sex{sex} eyes{eyes}: {ex}')); continue
            if not isinstance(d, pd.DataFrame): failed.append((feature, f'sex{sex} eyes{eyes}: none')); continue
            region, feat = feature.split('_', 1)
            d.insert(0, 'eyes', eyes); d.insert(0, 'sex', sex); d.insert(0, 'feature', feat); d.insert(0, 'region', region)
            d['train_age_min'] = float(tf['age'].min()); d['train_age_max'] = float(tf['age'].max()); d['reference_site'] = ref_site
            rows.append(d)
    print(f"{k+1}/{len(sel)} {feature} {time.time()-t0:.0f}s", flush=True)
G = pd.concat(rows, ignore_index=True)
G.rename(columns={f"c{p}": f"centile_{p*100:g}" for p in PROBS}).to_csv(f"{OUT}/model_grid.csv", index=False)
pd.DataFrame(failed, columns=['feature', 'problem']).to_csv(f"{OUT}/model_grid_failed.csv", index=False)
print("rows", len(G), "models", G[['region','feature']].drop_duplicates().shape[0], "failed", len(failed))
