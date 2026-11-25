"""
site_transfer.py -- one-shot site transfer of a trained SHASH GAMLSS model: one model file + one calibration sample.
No training data file, no predict()/predictAll(), no other project file: everything is read from the fitted .rds.

    from site_transfer import manual_site_transfer
    res = manual_site_transfer("model_<feature>_formula1.rds", calibration_df, y_col="<feature>",
                               heldout=heldout_df)          # defaults: params_adjusted=3, shrinkage="offset"

Input data frames: one row per individual, numeric columns age, sex (0/1), eyes (0/1), pct_retained, fooof_r2_mean, rs_time_total and the
feature y_col. The site is never used: the site term of the model is set to its population value (random intercept 0 = the lme fixed intercept).

Steps
  1. Each calibration individual is scored with the model: predicted mu, sigma, nu, tau (site term at its population value).
  2. The offsets of the first `params_adjusted` parameters of (mu, sigma, nu, tau) are estimated on the calibration sample:
     mu_c(delta) = mu_c + delta_mu (identity link), theta_c(delta) = theta_c * exp(delta_theta) for sigma, nu, tau (log links).
  3. The adjusted parameters score the calibration and the held-out individuals: z = Phi^-1(F_SHASH(y | adjusted parameters)).

params_adjusted  1 = mu | 2 = mu, sigma | 3 = mu, sigma, nu | 4 = mu, sigma, nu, tau. Default 3 (best at small calibration samples; tau has no covariates in the models); the production pipeline uses 4.
shrinkage
  None      maximum likelihood offsets, no prior.
  "offset"  the offset of mu gets the Gaussian prior N(0, sigma_u^2), sigma_u = SD of the site random intercept stored in the model;
            offsets of sigma, nu, tau (if adjusted) have no prior.
  "all"     also Gaussian priors N(0, s_theta^2) on the adjusted log offsets of sigma, nu, tau. The model has no random site effect for
            them, so s_theta is estimated post hoc from the model's own training data: every training site with at least n_min_sites
            rows is treated as a new site (site term at its population value, model frozen), its offsets (the same parameters, no
            prior) are estimated, and s_theta is the SD of those offsets across the sites. This needs the FULL model with its stored
            training data (y, fitted parameters, site of every row): a slim model raises SlimModelError; use "offset" or None there.
            With params_adjusted = 1 there is nothing to add and "all" equals "offset".

Returns a dict: offsets (four values, 0 for parameters not adjusted), priors, calibration and heldout (adjusted parameters, y, z),
summary (mean, SD, skewness, excess kurtosis of z), converged.
save_path (optional): where to write the ADJUSTED MODEL: a directory (file <model name>_site_adjusted.rds) or a path ending in .rds. It is a copy of the model whose intercepts
include the estimated offsets (mu: + delta_mu; sigma, nu, tau: + delta on the log scale), with the settings under $site_transfer. Its predictions (coefficients) are the adjusted
parameters; its stored fitted values (.fv, .lp) still belong to the original model. The path is returned as res["adjusted_model_path"].

This file is self-contained: copy it anywhere. Inputs are the model file and the data frames, nothing else is read.
Run with the `gamlss` conda env (rpy2 + R packages gamlss, nlme). Do not run with python -O (the guards are asserts).
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm, skew, kurtosis

import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

AGE_EXTRAPOLATION = "linear"

# ─────────────────────────────── P-SPLINE BASIS (gamlss::pvc's bbase, ported 1:1) ───────────────────────────────

def bbase(x, xl, xr, ndx, deg):
    """Truncated-power B-spline basis — exact port of gamlss:::pvc's inner bbase()."""
    x = np.asarray(x, dtype=float)
    dx = (xr - xl) / ndx
    n_knots = ndx + 2 * deg + 1
    knots = (xl - deg * dx) + dx * np.arange(n_knots)
    P = np.where(x[:, None] > knots[None, :], (x[:, None] - knots[None, :]) ** deg, 0.0)
    D = np.diff(np.eye(len(knots)), n=deg + 1, axis=0) / (math.gamma(deg + 1) * dx ** deg)
    return ((-1) ** (deg + 1)) * (P @ D.T)


def pvc_ndx(ages):
    lx = len(ages)
    inter = 10 if lx < 99 else 20
    no_dist = len(np.unique(ages))
    return no_dist if no_dist <= inter else inter


def pspline_smooth(age, xmin, xmax, ndx, deg, coef, label, mode=AGE_EXTRAPOLATION):
    """
    Evaluate bbase(age) @ coef, handling age outside [xmin, xmax] (the
    training knot support) explicitly rather than letting the truncated-
    power basis silently decay toward zero out there, which would give a
    systematically biased mu/sigma/nu with no error or NaN.

    mode="linear": continue the fitted curve's own value+slope at the
        boundary (estimated by a small finite difference safely inside the
        support) in a straight line. This is the textbook natural
        extrapolation of a 2nd-order-penalized P-spline (gamlss's
        pvc.control default order=2): the difference penalty minimizes
        curvature, so points beyond the data are penalty-driven toward
        whatever continues the boundary's local linear trend -- recoverable
        purely from the already-fitted basis+coefficients, no training data.
    mode="clamp": flatten to the boundary value (0 slope) -- more
        conservative fallback.
    """
    age = np.asarray(age, dtype=float)
    assert np.isfinite(age).all(), f"{label}: non-finite age reached the P-spline basis"

    below, above = age < xmin, age > xmax
    n_outside = int(below.sum() + above.sum())
    if n_outside:
        print(f"[extrapolation:{mode}] {label}: {n_outside}/{len(age)} subjects outside "
              f"training age support [{xmin:.2f}, {xmax:.2f}].")

    inside_age = np.clip(age, xmin, xmax)
    val = bbase(inside_age, xmin, xmax, ndx, deg) @ coef

    if mode == "clamp" or n_outside == 0:
        return val
    if mode != "linear":
        raise ValueError(f"unknown AGE_EXTRAPOLATION mode: {mode}")

    h = (xmax - xmin) / 1000.0  # small step, safely inside the support
    if below.any():
        v0 = float((bbase(np.array([xmin]), xmin, xmax, ndx, deg) @ coef)[0])
        v1 = float((bbase(np.array([xmin + h]), xmin, xmax, ndx, deg) @ coef)[0])
        slope = (v1 - v0) / h
        val[below] = v0 + slope * (age[below] - xmin)
    if above.any():
        v0 = float((bbase(np.array([xmax - h]), xmin, xmax, ndx, deg) @ coef)[0])
        v1 = float((bbase(np.array([xmax]), xmin, xmax, ndx, deg) @ coef)[0])
        slope = (v1 - v0) / h
        val[above] = v1 + slope * (age[above] - xmax)
    return val


# ─────────────────────────────── R MODEL INTROSPECTION ───────────────────────────────

def get_coef_dict(model_name, param):
    cf = robjects.r(f'coef({model_name}, what="{param}")')
    names = list(robjects.r(f'names(coef({model_name}, what="{param}"))'))
    vals = np.asarray(cf)
    d = {}
    for n, v in zip(names, vals):
        if not (isinstance(v, float) and np.isnan(v)):
            d[n] = float(v)
    return d


def get_pvc_by_sex(model_name, param, which):
    """Factor-by pvc term: returns (ages, sex_factor, levels, coef[46]).

    `levels` comes from R's own `levels(as.factor(by))`, NOT
    `sorted(unique(by))` on the Python side -- the 46-long coef vector's
    block order is whatever gamlss's FbyX()/ExpandD() walked (R's stored
    factor level order), which is not guaranteed to be alphabetical (a
    `factor(x, levels=...)` or `relevel()` upstream would silently break a
    Python-side sort). For plain 0/1 factors the two happen to agree, but
    this way agreement is guaranteed rather than assumed."""
    g = f'getSmo({model_name}, what="{param}", which={which})'
    ages = np.asarray(robjects.r(f'{g}$x'))
    by = np.asarray(robjects.r(f'as.character({g}$by)'))
    levels = [str(l) for l in robjects.r(f'levels(as.factor({g}$by))')]
    coef = np.asarray(robjects.r(f'as.vector({g}$coef)'))
    return ages, by, levels, coef


def get_pvc_plain(model_name, param, age_colname, which):
    """Non-factor pvc term: returns (ages, coef[r])."""
    with localconverter(robjects.default_converter + pandas2ri.converter):
        design_col = robjects.r(f'{model_name}${param}.x[,"{age_colname}"]')
        ages = np.asarray(design_col)
    coef = np.asarray(robjects.r(f'as.vector(getSmo({model_name}, what="{param}", which={which})$coef)'))
    return ages, coef


def get_lme_fixed_intercept(model_name, param, which):
    return float(robjects.r(f'getSmo({model_name}, what="{param}", which={which})$coefficients$fixed[[1]]')[0])


def find_pvc_age_colname(model_name, param):
    """Non-factor pvc term's design-matrix placeholder column holds the raw
    ages directly -- find it by name instead of hardcoding e.g. 'pvc(age, df
    = 5)' per parameter (which breaks the moment df or the feature changes)."""
    cols = list(robjects.r(f'colnames({model_name}${param}.x)'))
    matches = [c for c in cols if c.startswith("pvc(")]
    assert len(matches) == 1, f"{param}: expected exactly one pvc(...) design column, found {matches}"
    return matches[0]


# ─────────────────────────────── AUTO-DETECT PER-PARAMETER MODEL STRUCTURE ───────────────────────────────

def detect_param_structure(model_name, param):
    """
    Inspect what's actually fitted for this distribution parameter, instead
    of hardcoding "mu has pvc(by=sex)+re(site), sigma/nu have plain pvc,
    tau has nothing" -- so a different feature/formula (different dfs, a
    parameter with no smoother at all, no re() term, etc.) is handled
    automatically rather than needing a new hardcoded branch.

    Returns {"age_smoother": None | {"kind": "factor_by"|"plain", "which": int,
             "age_colname": str|None},
             "site_re": None | {"which": int}}
    "which" is the 1-indexed position gamlss stores it at in
    `<param>.coefSmo` / passes to `getSmo(..., which=)`.
    """
    has_coefsmo = bool(robjects.r(f'!is.null({model_name}${param}.coefSmo)')[0])
    if not has_coefsmo:
        return {"age_smoother": None, "site_re": None}

    n_smo = int(robjects.r(f'length({model_name}${param}.coefSmo)')[0])
    classes = [str(c) for c in robjects.r(
        f'sapply({model_name}${param}.coefSmo, function(z) class(z)[1])')]
    assert len(classes) == n_smo

    age_smoother, site_re = None, None
    for i, cls in enumerate(classes, start=1):  # getSmo(which=) is 1-indexed
        if cls == "lme":
            assert site_re is None, f"{param}: more than one lme (re()) term -- extend this function"
            site_re = {"which": i}
        elif cls in ("pvc", "list"):
            assert age_smoother is None, f"{param}: more than one age smoother -- extend this function"
            is_factor = bool(robjects.r(
                f'!is.null(getSmo({model_name}, what="{param}", which={i})$by)')[0])
            age_colname = None if is_factor else find_pvc_age_colname(model_name, param)
            age_smoother = {"kind": "factor_by" if is_factor else "plain",
                             "which": i, "age_colname": age_colname}
        else:
            raise ValueError(
                f"{param}: unrecognized smoother class '{cls}' at position {i} -- "
                f"this model has a term type manual_predict_all() doesn't know how "
                f"to reconstruct yet, extend detect_param_structure()."
            )
    return {"age_smoother": age_smoother, "site_re": site_re}


# ─────────────────────────────── PARAMETRIC PIECE (shared) ───────────────────────────────

def parametric_terms(coef_dict, newdata, include_raw_age=None, age_colname=None):
    """Intercept + sex1 + eyes1 + pct_retained + fooof_r2_mean + rs_time_total
    (+ raw-age linear term for sigma/nu's non-factor pvc placeholder column).

    Any fitted coefficient this function doesn't recognize is a silent-bias
    risk (a real term's whole effect would just be dropped from the linear
    predictor with no error, no NaN) -- so every key actually applied is
    tracked in `consumed` and anything left over raises loudly instead of
    vanishing. This is what makes "different formula shape" a safe claim to
    make about this engine rather than an unenforced hope."""
    n = len(newdata)
    consumed = {"(Intercept)"}
    lp = np.full(n, coef_dict.get("(Intercept)", 0.0))
    for cname, col, level in (("as.factor(sex)1", "sex", 1), ("as.factor(eyes)1", "eyes", 1)):
        if cname in coef_dict:
            v = pd.to_numeric(newdata[col], errors="raise").values  # loud on unmapped strings
            lp = lp + coef_dict[cname] * (v == level)
            consumed.add(cname)
    for cname in ("pct_retained", "fooof_r2_mean", "rs_time_total"):
        if cname in coef_dict:
            lp = lp + coef_dict[cname] * pd.to_numeric(newdata[cname], errors="raise").values
            consumed.add(cname)
    if include_raw_age is not None:
        lp = lp + coef_dict[include_raw_age] * newdata[age_colname].values
        consumed.add(include_raw_age)
    unused = set(coef_dict) - consumed
    if unused:
        raise ValueError(
            f"parametric_terms(): model has fitted coefficient(s) this function "
            f"doesn't know how to apply -- they would be SILENTLY DROPPED, "
            f"biasing every prediction: {sorted(unused)}. Extend parametric_terms() "
            f"to handle them before trusting this model's output."
        )
    return lp


# ─────────────────────────────── GENERIC PER-PARAMETER PREDICT ───────────────────────────────
# One function, driven entirely by detect_param_structure() -- no more
# hardcoded "mu works like X, sigma/nu work like Y, tau works like Z". A
# parameter with no smoother at all (tau) just gets parametric-only, for free.

def predict_param(model_name, param, newdata, age_extrapolation=AGE_EXTRAPOLATION):
    struct = detect_param_structure(model_name, param)
    age_smo = struct["age_smoother"]

    include_raw_age = age_smo["age_colname"] if (age_smo and age_smo["kind"] == "plain") else None
    coef_dict = get_coef_dict(model_name, param)
    lin = parametric_terms(coef_dict, newdata, include_raw_age=include_raw_age, age_colname="age")

    smooth = np.zeros(len(newdata))
    if age_smo and age_smo["kind"] == "factor_by":
        # NOTE: hardcodes the by-variable as newdata["sex"] -- true for every
        # term in this project's production formula family (df654), which is
        # always pvc(age, by=as.factor(sex), ...). If a future formula uses a
        # different by= variable, this is the one spot to generalize further.
        ages_train, by_train, levels, coef_smo = get_pvc_by_sex(model_name, param, age_smo["which"])
        xl, xr = ages_train.min(), ages_train.max()
        xmax, xmin = xr + 0.01 * (xr - xl), xl - 0.01 * (xr - xl)
        ndx = pvc_ndx(ages_train)
        r = ndx + 3
        assert coef_smo.shape[0] == len(levels) * r, (
            f"{param}: unexpected coef length {coef_smo.shape[0]} vs {len(levels)}*{r}"
        )
        ages = newdata["age"].values
        by_str = newdata["sex"].astype(int).astype(str).values
        covered = np.isin(by_str, levels)
        assert covered.all(), (
            f"{param}: {(~covered).sum()} subject(s) have sex value(s) outside the "
            f"training pvc(by=sex) levels {levels}: {np.unique(by_str[~covered])}"
        )
        for i, lvl in enumerate(levels):
            mask = by_str == lvl
            if mask.any():
                block = coef_smo[i * r:(i + 1) * r]
                smooth[mask] = pspline_smooth(ages[mask], xmin, xmax, ndx, 3, block,
                                               f"{param} (sex={lvl})", mode=age_extrapolation)

    elif age_smo and age_smo["kind"] == "plain":
        ages_train, coef_smo = get_pvc_plain(model_name, param, age_smo["age_colname"], age_smo["which"])
        xl, xr = ages_train.min(), ages_train.max()
        xmax, xmin = xr + 0.01 * (xr - xl), xl - 0.01 * (xr - xl)
        ndx = pvc_ndx(ages_train)
        assert coef_smo.shape[0] == ndx + 3, f"{param}: unexpected coef length {coef_smo.shape[0]} vs {ndx + 3}"
        # Extrapolation policy applies only to the B-spline piece -- the
        # raw-age linear term already folded into `lin` above (via
        # include_raw_age) extrapolates fine on its own and must stay on
        # the true age, not be clamped/bent too.
        smooth = pspline_smooth(newdata["age"].values, xmin, xmax, ndx, 3, coef_smo, param, mode=age_extrapolation)

    site_re_val = 0.0
    if struct["site_re"]:
        # Population-average fixed intercept: a genuinely new site was never
        # in training, so BLUP=0 for this unobserved group is the textbook
        # out-of-sample value (the calibration refit absorbs the rest).
        site_re_val = get_lme_fixed_intercept(model_name, param, struct["site_re"]["which"])

    link_val = lin + smooth + site_re_val
    link = robjects.r(f'{model_name}${param}.link')[0]
    return apply_link(link_val, link)


def apply_link(value, link):
    if link == "identity":
        return value
    if link == "log":
        return np.exp(value)
    if link == "logit":
        return 1 / (1 + np.exp(-value))
    if link == "inverse":
        return 1 / value
    if link == "sqrt":
        return value ** 2
    raise ValueError(f"unsupported link: {link}")


def manual_predict_all(model_name, newdata, age_extrapolation=AGE_EXTRAPOLATION):
    param_names = list(robjects.r(f"{model_name}$parameters"))
    preds = {p: predict_param(model_name, p, newdata, age_extrapolation=age_extrapolation) for p in param_names}
    return pd.DataFrame({f"{p}_pred": v for p, v in preds.items()})





# ─────────────────────────────── SITE TRANSFER ───────────────────────────────

MODEL = "st_model_"
COVARIATES = ["age", "sex", "eyes", "pct_retained", "fooof_r2_mean", "rs_time_total"]
OFFSET_NAMES = ("delta_mu", "delta_log_sigma", "delta_log_nu", "delta_log_tau")
BOUND = 3.0          # bound of the log offsets of sigma, nu, tau in every fit
_R = {}


class SlimModelError(ValueError):
    """shrinkage='all' was requested for a slim model (exported without its training data)."""


def _r_funcs():
    if not _R:
        robjects.r("suppressPackageStartupMessages({library(gamlss); library(nlme)})")
        _R["d"] = robjects.r("function(y, mu, s, n, t) gamlss.dist::dSHASH(y, mu, s, n, t, log = TRUE)")
        _R["p"] = robjects.r("function(y, mu, s, n, t) gamlss.dist::pSHASH(y, mu, s, n, t)")
    return _R["d"], _R["p"]


def _load(model_path):
    _r_funcs()
    path = os.path.expanduser(model_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: '{model_path}'")
    robjects.globalenv["st_model_path_"] = robjects.StrVector([path])
    robjects.r(f"{MODEL} <- readRDS(st_model_path_)")
    family = str(robjects.r(f"{MODEL}$family")[0])
    if family != "SHASH":
        raise ValueError(f"site transfer needs a SHASH model, this one is {family}")
    for p, link in zip(("mu", "sigma", "nu", "tau"), ("identity", "log", "log", "log")):
        got = str(robjects.r(f"{MODEL}${p}.link")[0])
        if got != link:
            raise ValueError(f"{p} link is '{got}', expected '{link}'")


def _site_re_which():
    site_re = detect_param_structure(MODEL, "mu")["site_re"]
    if site_re is None:
        raise ValueError("this model has no site random intercept in mu: sigma_u is not defined, use shrinkage=None")
    return site_re["which"]


def _sigma_u():
    w = _site_re_which()
    return float(robjects.r(f"as.numeric(nlme::VarCorr(getSmo({MODEL}, what='mu', which={w}))[1, 'StdDev'])")[0])


def _fit_offsets(y, mu, sg, nu, ta, k, sd_u=None, s=None):
    """First k offsets of (d_mu, ln sigma, ln nu, ln tau), the others fixed at 0, maximizing sum log SHASH(y | mu + d_mu, sigma e^., nu e^., tau e^.)
    minus d_mu^2 / (2 sd_u^2) if sd_u is given and minus sum d_theta^2 / (2 s_theta^2) over the adjusted log offsets if s (length k - 1) is given.
    Returns (the four offsets, converged)."""
    dS, _ = _r_funcs()
    fv = robjects.FloatVector
    y = np.asarray(y, dtype=float)
    r = y - mu
    sc = np.std(r) + 1e-9
    b = abs(np.median(r)) + 6 * sc

    def nll(p):
        q = np.zeros(4)
        q[:k] = p
        d = q[0] * sc
        if not np.all(np.isfinite(q)):
            return 1e10
        try:
            ll = np.asarray(dS(fv(y), fv(mu + d), fv(sg * np.exp(q[1])), fv(nu * np.exp(q[2])), fv(ta * np.exp(q[3]))))
        except Exception:
            return 1e10      # parameters the density rejects (optimiser step outside the valid region)
        out = -np.sum(np.where(np.isfinite(ll), ll, -1e6))
        if sd_u is not None:
            out += d ** 2 / (2 * sd_u ** 2)
        if s is not None and k > 1:
            out += np.sum(np.square(q[1:k]) / (2 * np.square(s)))
        return out

    if k == 1:
        res = minimize_scalar(lambda x: nll(np.array([x / sc])), bounds=(-b, b), method="bounded", options={"xatol": 1e-6})
        return np.array([res.x, 0.0, 0.0, 0.0]), True
    res = minimize(nll, np.zeros(k), method="L-BFGS-B", bounds=[(-b / sc, b / sc)] + [(-BOUND, BOUND)] * (k - 1))
    q = np.zeros(4)
    q[:k] = res.x
    q[0] *= sc
    return q, bool(res.success)


def s_theta_from_model(k, n_min=30):
    """Prior SDs of the adjusted log offsets of sigma, nu, tau (k - 1 values) from the model alone: every training site with at least n_min rows is
    treated as a new site (site term at its population value, model frozen), its first k offsets are estimated without a penalty on its rows, and
    s_theta is the SD (ddof = 1) of the log offsets across the sites. Returns (s array, sites DataFrame)."""
    w = _site_re_which()
    g = f"getSmo({MODEL}, what='mu', which={w})"
    full = bool(robjects.r(f"!is.null({MODEL}$y) && length({MODEL}$y) > 0 && !is.null({MODEL}$mu.fv) && !is.null({MODEL}$sigma.fv) && !is.null({MODEL}$nu.fv) && !is.null({MODEL}$tau.fv) && !is.null({g}$groups)")[0])
    if not full:
        raise SlimModelError("shrinkage='all' needs a full model that still holds its training data (y, fitted parameters, site of each row); this model looks slim. Use shrinkage='offset' or None.")
    y = np.asarray(robjects.r(f"as.numeric({MODEL}$y)"))
    blup = np.asarray(robjects.r(f"as.numeric(nlme::ranef({g})[as.character({g}$groups[[1]]), 1])"))
    mu = np.asarray(robjects.r(f"as.numeric({MODEL}$mu.fv)")) - blup
    sg, nu, ta = (np.asarray(robjects.r(f"as.numeric({MODEL}${p}.fv)")) for p in ("sigma", "nu", "tau"))
    code = np.asarray(robjects.r(f"as.integer(as.factor(as.character({g}$groups[[1]])))"))
    rows = []
    for c in np.unique(code):
        i = code == c
        if i.sum() < n_min:
            continue
        d, ok = _fit_offsets(y[i], mu[i], sg[i], nu[i], ta[i], k)
        rows.append(dict(site_code=int(c), n=int(i.sum()), **dict(zip(OFFSET_NAMES, d)), converged=ok, at_bound=bool(np.any(np.abs(d[1:k]) >= BOUND - 0.01))))
    sites = pd.DataFrame(rows)
    if len(sites) < 2:
        raise ValueError(f"s_theta needs at least 2 training sites with >= {n_min} rows, found {len(sites)}")
    if sites.at_bound.any():
        warnings.warn(f"{int(sites.at_bound.sum())} of {len(sites)} training-site fits are at the bound of the log offsets: s_theta is inflated by them", RuntimeWarning)
    return np.array([sites[OFFSET_NAMES[j]].std(ddof=1) for j in range(1, k)]), sites


def _prepare(df, y_col, label):
    missing = [c for c in COVARIATES + [y_col] if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")
    d = df.dropna(subset=COVARIATES + [y_col]).copy()
    if len(d) < len(df):
        print(f"{label}: dropped {len(df) - len(d)} individual(s) with missing values")
    return d


def _adjust(pred, d):
    out = pred.copy()
    out["mu_pred"] = out["mu_pred"] + d[0]
    out["sigma_pred"] = out["sigma_pred"] * np.exp(d[1])
    out["nu_pred"] = out["nu_pred"] * np.exp(d[2])
    out["tau_pred"] = out["tau_pred"] * np.exp(d[3])
    return out


def _z(adj, y):
    """z = Phi^-1(F_SHASH(y | adjusted parameters)) = r = (exp(tau asinh(w)) - exp(-nu asinh(w))) / 2 with w = (y - mu) / sigma: exact, no probability, no bound on |z|."""
    a_ = np.arcsinh((np.asarray(y, dtype=float) - adj["mu_pred"].values) / adj["sigma_pred"].values)
    return 0.5 * (np.exp(adj["tau_pred"].values * a_) - np.exp(-adj["nu_pred"].values * a_))


def _score(df, y_col, d, age_extrapolation=AGE_EXTRAPOLATION):
    pred = _adjust(manual_predict_all(MODEL, df.reset_index(drop=True), age_extrapolation=age_extrapolation), d)
    pred.index = df.index
    pred[y_col] = df[y_col].values
    pred["z"] = _z(pred, df[y_col].values)
    return pred


def _stats(z, label):
    z = np.asarray(z, dtype=float)
    return dict(set=label, n=len(z), mean=float(np.mean(z)), sd=float(np.std(z, ddof=1)), skew=float(skew(z)), excess_kurtosis=float(kurtosis(z)))


def _save_adjusted_model(model_path, save_path, d, k, shrinkage, priors, n_cal):
    """Copy of the loaded model with the offsets added to the intercepts (mu: + delta_mu, sigma/nu/tau: + delta on the log scale); settings stored in $site_transfer."""
    p = os.path.expanduser(save_path)
    if not p.endswith(".rds"):
        os.makedirs(p, exist_ok=True); p = os.path.join(p, os.path.splitext(os.path.basename(model_path))[0] + "_site_adjusted.rds")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    robjects.r(f"st_adj_ <- {MODEL}")
    for par, delta in zip(("mu", "sigma", "nu", "tau"), d):
        if delta != 0.0:
            robjects.r(f'st_adj_${par}.coefficients[["(Intercept)"]] <- st_adj_${par}.coefficients[["(Intercept)"]] + {float(delta):.17g}')
    robjects.globalenv["st_meta_"] = robjects.ListVector({"offsets": robjects.FloatVector([float(x) for x in d]), "offset_names": robjects.StrVector(list(OFFSET_NAMES)),
                                                          "params_adjusted": robjects.IntVector([int(k)]), "shrinkage": robjects.StrVector([str(shrinkage)]),
                                                          "sigma_u": robjects.FloatVector([float(priors["sigma_u"]) if priors["sigma_u"] is not None else float("nan")]),
                                                          "n_calibration": robjects.IntVector([int(n_cal)]), "source_model": robjects.StrVector([os.path.basename(model_path)])})
    robjects.r("st_adj_$site_transfer <- st_meta_")
    robjects.globalenv["st_adj_path_"] = robjects.StrVector([p])
    robjects.r("saveRDS(st_adj_, st_adj_path_)")
    return p


def manual_site_transfer(model_path, calibration, y_col, heldout=None, params_adjusted=3, shrinkage="offset", age_extrapolation=AGE_EXTRAPOLATION, n_min_sites=30, save_path=None):
    """See the module docstring. calibration / heldout: DataFrames of healthy individuals of the new site (heldout optional, scored with the
    offsets estimated on the calibration sample only). n_min_sites: minimum rows of a training site for s_theta (shrinkage="all" only)."""
    if params_adjusted not in (1, 2, 3, 4):
        raise ValueError("params_adjusted must be 1, 2, 3 or 4")
    if shrinkage not in (None, "offset", "all"):
        raise ValueError("shrinkage must be None, 'offset' or 'all'")
    k = params_adjusted
    _load(model_path)
    cal = _prepare(calibration, y_col, "calibration")
    pred = manual_predict_all(MODEL, cal.reset_index(drop=True), age_extrapolation=age_extrapolation)
    mu, sg, nu, ta = (pred[f"{p}_pred"].values for p in ("mu", "sigma", "nu", "tau"))
    y = cal[y_col].values.astype(float)
    priors = {"sigma_u": None, "s_theta": None}
    sd_u, s = None, None
    if shrinkage is not None:
        sd_u = priors["sigma_u"] = _sigma_u()
    if shrinkage == "all" and k >= 2:
        s, sites = s_theta_from_model(k, n_min_sites)
        priors["s_theta"] = dict(zip(("sigma", "nu", "tau")[:k - 1], s))
        priors["training_sites"] = sites
    d, ok = _fit_offsets(y, mu, sg, nu, ta, k, sd_u=sd_u, s=s)
    offsets = dict(zip(OFFSET_NAMES, d))
    print(f"manual_site_transfer[params_adjusted={k}, shrinkage={shrinkage}]: " + ", ".join(f"{n}={v:.4f}" for n, v in offsets.items()) + f" (calibration n={len(cal)}, converged={ok})")
    out = {"offsets": offsets, "priors": priors, "converged": ok, "calibration": _score(cal, y_col, d, age_extrapolation)}
    rows = [_stats(out["calibration"]["z"], "calibration")]
    if heldout is not None:
        held = _prepare(heldout, y_col, "heldout")
        out["heldout"] = _score(held, y_col, d, age_extrapolation)
        rows.append(_stats(out["heldout"]["z"], "heldout"))
    out["summary"] = pd.DataFrame(rows)
    if save_path is not None:
        out["adjusted_model_path"] = _save_adjusted_model(model_path, save_path, d, k, shrinkage, priors, len(cal))
    return out
