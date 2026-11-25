"""Cache the frozen-model predictions for the external site, once per feature-region model.

For every model of the given regions: mu, sigma, nu, tau of every row of the external site (site term at its population value,
as in site_transfer.py), the observed value, and the SD of the site random intercept of the trained model (sigma_u, from the lme
behind re(random = ~1 | site) in mu) together with the empirical SD of its BLUPs over the training sites as a sanity check.

Inputs:  the models (--model_dir) and site_transfer_ready.csv and test_set_ready.csv (--tdbrain_dir)
Outputs: <cache_dir>/preds_<Region>.csv, <cache_dir>/sigma_u_<Region>.csv

Usage:
    python site_transfer_cache.py --model_dir models/PVC_formulaC/model_cache/saved_models --tdbrain_dir features --cache_dir cache LeftFrontalLobe [RightFrontalLobe ...]
"""
import argparse
import os
import numpy as np, pandas as pd
import rpy2.robjects as ro

from normgamlss.gamlss_main import Gamlss
from site_transfer import manual_predict_all, detect_param_structure

parser = argparse.ArgumentParser(description="Cache the frozen-model predictions for the external site")
parser.add_argument("--model_dir", required=True)
parser.add_argument("--tdbrain_dir", required=True)
parser.add_argument("--cache_dir", required=True)
parser.add_argument("regions", nargs="+")
args = parser.parse_args()
MODEL_DIR, TDBRAIN_DIR = args.model_dir, args.tdbrain_dir
os.makedirs(args.cache_dir, exist_ok=True)
NEW_SITE = "TDBRAIN"
X_VALS = ["age", "sex", "eyes", "site", "pct_retained", "fooof_r2_mean", "rs_time_total"]
EYES_MAP = {"ec": 0, "eo": 1}
HEALTHY = ("control", "no_diagnosis")
SUFFIXES = ["delta_dB", "theta_dB", "alpha_dB", "beta_dB", "gamma_dB", "PAF", "oneoverf", "oneoverfintercept",
            "theta_beta_ratio_log", "theta_alpha_ratio_log", "fast_slow_ratio_log"]

df2 = pd.concat([pd.read_csv(f"{TDBRAIN_DIR}/site_transfer_ready.csv"), pd.read_csv(f"{TDBRAIN_DIR}/test_set_ready.csv")], ignore_index=True)
df2["is_reference"] = df2["affected"].isin(HEALTHY)
site = df2[df2["site"] == NEW_SITE].copy()
if not pd.api.types.is_numeric_dtype(site["eyes"]):
    site["eyes"] = site["eyes"].map(EYES_MAP)
    assert site["eyes"].notna().all()
site = site.dropna(subset=X_VALS).reset_index(drop=True)

for region in args.regions:
    rows, su = [], []
    for suf in SUFFIXES:
        feature = f"{region}_{suf}"
        path = os.path.join(MODEL_DIR, f"model_{feature}_formula1.rds")
        if not os.path.exists(path) or feature not in site.columns:
            continue
        model = Gamlss.load_model(path)
        mn = model.model_name
        link = str(ro.r(f"{mn}$mu.link")[0])
        pred = manual_predict_all(mn, site)
        which = detect_param_structure(mn, "mu")["site_re"]["which"]
        lme = f"getSmo({mn}, what='mu', which={which})"
        sd_b = float(ro.r(f"as.numeric(nlme::VarCorr({lme})[1, 'StdDev'])")[0])
        sd_blup = float(ro.r(f"sd(as.numeric(unlist(nlme::ranef({lme}))))")[0])
        n_sites = int(ro.r(f"length(as.numeric(unlist(nlme::ranef({lme}))))")[0])
        su.append(dict(feature=feature, mu_link=link, sigma_u=sd_b, sd_blup=sd_blup, n_sites=n_sites))
        d = site[["subject", "eyes", "age", "is_reference", feature]].rename(columns={feature: "y"}).copy()
        d["feature"] = feature
        for p in ("mu", "sigma", "nu", "tau"):
            d[p] = pred[f"{p}_pred"].values
        rows.append(d)
        print(f"[OK] {feature} link={link} sigma_u={sd_b:.4f} sd(BLUP)={sd_blup:.4f} n_sites={n_sites}", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(args.cache_dir, f"preds_{region}.csv"), index=False)
    pd.DataFrame(su).to_csv(os.path.join(args.cache_dir, f"sigma_u_{region}.csv"), index=False)
