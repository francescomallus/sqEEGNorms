"""Site transfer by calibration sample size with a FIXED held-out set (defined once by site_transfer_fixed_sets.py).

Cached predictions of the main models; calibration samples of size N are drawn age-stratified from the individuals that are not in
the held-out set (seed 1000 * rep + N); every N is scored on the same held-out individuals. Methods: none (no site adjustment) and
np_k1 to np_k4_offset (1 to 4 offsets with the shrinkage prior N(0, sigma_u^2) on the location offset; np_k4_offset = main site
transfer).

Inputs:  <cache_dir>/preds_<Region>.csv and sigma_u_<Region>.csv (site_transfer_cache.py), <held_dir>/heldout_subjects_s<split>.csv
         (site_transfer_fixed_sets.py), train_all_clean.csv (--train_csv, for the training age range of each model)
Output:  <out_dir>/<Region>_fixed_s<split>_stats.csv

Usage:
    python site_transfer_sweep.py --cache_dir cache --held_dir methods_comparison_fixed --out_dir methods_comparison_fixed \\
        --train_csv train_all_clean.csv --region LeftFrontalLobe [--ns 20,50,100,262,436] [--reps 10] [--split 1]
"""
import argparse
import os
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr
from scipy.stats import norm, skew, kurtosis

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cache_dir", required=True); ap.add_argument("--held_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--train_csv", required=True); ap.add_argument("--region", required=True)
ap.add_argument("--ns", default="20,50,100,262,436"); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--split", type=int, default=1)
A = ap.parse_args()
region = A.region
NS = [int(x) for x in A.ns.split(",")]
REPS = A.reps
SPLIT = A.split
OUT = A.out_dir; os.makedirs(OUT, exist_ok=True)
OPTIONS = [("none", 0)] + [(f"np_k{k}_offset", k) for k in (1, 2, 3, 4)]

def _rc(y, mu, s, nu, tau):
    z = (y - mu) / s; a = np.arcsinh(z); ep = np.exp(tau * a); en = np.exp(-nu * a)
    return z, 0.5 * (ep - en), 0.5 * (tau * ep + nu * en)
def logpdf(y, mu, s, nu, tau):      # gamlss.dist::dSHASH(log = TRUE)
    with np.errstate(all="ignore"):
        z, r, c = _rc(y, mu, s, nu, tau); return -np.log(s) - 0.5 * np.log(2 * np.pi) - 0.5 * np.log1p(z * z) + np.log(c) - 0.5 * r * r
def zscore(y, mu, s, nu, tau):      # Phi^-1(pSHASH), p clipped as in production
    return norm.ppf(np.clip(ndtr(_rc(y, mu, s, nu, tau)[1]), 1e-6, 0.999999))
def fit(y, mu, sg, nu, ta, k, su=None):
    """first k offsets of (d_mu, ln sigma, ln nu, ln tau); su: prior SD of d_mu. Returns (4 offsets, converged)."""
    r = y - mu; sc = np.std(r) + 1e-9; b = abs(np.median(r)) + 6 * sc
    def neg(p):
        q = np.zeros(4); q[:k] = p; d = q[0] * sc
        ll = logpdf(y, mu + d, sg * np.exp(q[1]), nu * np.exp(q[2]), ta * np.exp(q[3])); v = -np.sum(np.where(np.isfinite(ll), ll, -1e6))
        if su is not None: v += d ** 2 / (2 * su ** 2)
        return v
    if k == 1:
        res = minimize_scalar(lambda x: neg(np.array([x / sc])), bounds=(-b, b), method="bounded", options={"xatol": 1e-6}); return np.array([res.x, 0.0, 0.0, 0.0]), True
    res = minimize(neg, np.zeros(k), method="L-BFGS-B", bounds=[(-b / sc, b / sc)] + [(-3, 3)] * (k - 1)); q = np.zeros(4); q[:k] = res.x; q[0] *= sc; return q, bool(res.success)
def stratified_subjects(subj_age, n, rng, n_bins=10):
    bins = pd.qcut(subj_age.rank(method="first"), q=min(n_bins, len(subj_age)), labels=False); out = []
    for b in np.unique(bins):
        members = subj_age.index[bins == b].values; kk = int(round(n * len(members) / len(subj_age)))
        out += list(rng.choice(members, size=min(kk, len(members)), replace=False))
    while len(out) < n:
        rest = np.setdiff1d(subj_age.index.values, out); out.append(rng.choice(rest))
    return set(out[:n])
def stats(z):
    z = z[np.isfinite(z)]
    return dict(z_mean=float(np.mean(z)), z_sd=float(np.std(z, ddof=1)), z_skew=float(skew(z)), z_exkurt=float(kurtosis(z)), cov95=float(np.mean(np.abs(z) < 1.96)), n_eval=int(len(z)))

preds = pd.read_csv(os.path.join(A.cache_dir, f"preds_{region}.csv"))
TRAIN_FULL = pd.read_csv(A.train_csv)
sig_u = pd.read_csv(os.path.join(A.cache_dir, f"sigma_u_{region}.csv")).set_index("feature")
HELD = set(pd.read_csv(os.path.join(A.held_dir, f"heldout_subjects_s{SPLIT}.csv"))["subject"])
rows = []
for feature, d in preds.groupby("feature"):
    if sig_u.loc[feature, "mu_link"] != "identity":
        print(f"[SKIP] {feature}: mu link {sig_u.loc[feature, 'mu_link']}", flush=True); continue
    su = float(sig_u.loc[feature, "sigma_u"])
    _tr = TRAIN_FULL.dropna(subset=[feature]); amin, amax = float(_tr["age"].min()), float(_tr["age"].max()) - 0.3
    d = d[(d["age"] >= amin) & (d["age"] <= amax)]
    ref = d[d["is_reference"] & d["y"].notna()].copy(); ev = ref[ref["subject"].isin(HELD)]; pool = ref[~ref["subject"].isin(HELD)]
    pool_age = pool.groupby("subject")["age"].mean()
    for n in NS:
        n_use = min(n, len(pool_age))
        for rep in range(REPS if n_use < len(pool_age) else 1):
            rng = np.random.default_rng(1000 * rep + n); cs = stratified_subjects(pool_age, n_use, rng); cal = pool[pool["subject"].isin(cs)]
            y, mu, sg, nu, ta = (cal[c].values for c in ("y", "mu", "sigma", "nu", "tau"))
            for name, k in OPTIONS:
                o, ok = (np.zeros(4), True) if k == 0 else fit(y, mu, sg, nu, ta, k, su=su)
                z = zscore(ev["y"].values, ev["mu"].values + o[0], ev["sigma"].values * np.exp(o[1]), ev["nu"].values * np.exp(o[2]), ev["tau"].values * np.exp(o[3]))
                rows.append(dict(feature=feature, region=region, split=SPLIT, N=n, rep=rep, method=name, n_cal=len(cs), converged=ok, **stats(z)))
    print(f"[OK] {feature}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{region}_fixed_s{SPLIT}_stats.csv"), index=False); print("DONE", region, flush=True)
