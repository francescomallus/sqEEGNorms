"""Whole-brain grand-mean trajectories of every feature, normalized to a 0-100 scale, for the sparklines of Fig. 5.

For each feature and sex, the median (50th centile) curves of the 11 regions at eyes closed are normalized with the range of
the whole-brain mean median curve over 1 to 78 years (both sexes), 100 x (q50 - min) / (max - min), and the scale parameter
sigma with the same range; the 11 normalized curves are averaged. The curves are interpolated to 300 ages from 1 to 90 years.

Input:  model_grid.csv from export_model_grid.py, or the two files split by sex (model_grid_female.csv, model_grid_male.csv) as shared
Output: <out_dir>/<feature>_<female|male>_grand_mean.csv (columns age, q50_normalized, sigma_normalized)

Usage:
    python grand_mean_curves.py --model_grid model_grid/model_grid.csv --out_dir grand_mean_curves
    python grand_mean_curves.py --model_grid model_grid_female.csv model_grid_male.csv --out_dir grand_mean_curves
"""
import argparse
import os

import numpy as np
import pandas as pd

REGIONS = ["LeftFrontalLobe", "RightFrontalLobe", "MedianFrontalLobe",
           "LeftParietalLobe", "RightParietalLobe", "MedianParietalLobe",
           "LeftTemporalLobe", "RightTemporalLobe",
           "LeftOccipitalLobe", "RightOccipitalLobe", "MedianOccipitalLobe"]
FEATURES = ['delta_dB', 'theta_dB', 'alpha_dB', 'beta_dB', 'gamma_dB', 'theta_beta_ratio_log', 'theta_alpha_ratio_log',
            'fast_slow_ratio_log', 'oneoverf', 'oneoverfintercept', 'PAF']
AGE_GRID = np.linspace(1.0, 90.0, 300)
AGE_SUPPORT_MAX = 78
SEXES = {0: 'female', 1: 'male'}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model_grid", nargs="+", required=True)
ap.add_argument("--out_dir", required=True)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

parts = []
for p in args.model_grid:
    g = pd.read_csv(p, usecols=lambda c: c in ("region", "feature", "sex", "eyes", "age", "sigma", "centile_50"))
    if "sex" not in g.columns:
        g["sex"] = 0 if "female" in os.path.basename(p) else 1
    parts.append(g)
grid = pd.concat(parts, ignore_index=True)
grid = grid[grid.eyes == 0]
for feature in FEATURES:
    q50, sig = {}, {}
    for sex in SEXES:
        q, s = [], []
        for region in REGIONS:
            d = grid[(grid.feature == feature) & (grid.sex == sex) & (grid.region == region)].sort_values("age")
            if d.empty:
                continue
            q.append(np.interp(AGE_GRID, d.age.values, d.centile_50.values))
            s.append(np.interp(AGE_GRID, d.age.values, d.sigma.values))
        q50[sex], sig[sex] = np.array(q), np.array(s)
    gm = [np.nanmean(q50[sex], axis=0) for sex in SEXES]
    gs = np.concatenate([g[AGE_GRID <= AGE_SUPPORT_MAX] for g in gm])
    gmin, grng = float(np.nanmin(gs)), float(np.nanmax(gs) - np.nanmin(gs))
    for sex, label in SEXES.items():
        pd.DataFrame({'age': AGE_GRID,
                      'q50_normalized': np.nanmean((q50[sex] - gmin) / grng * 100, axis=0),
                      'sigma_normalized': np.nanmean(sig[sex] / grng * 100, axis=0)}
                     ).to_csv(os.path.join(args.out_dir, f'{feature}_{label}_grand_mean.csv'), index=False)
    print(feature, "done")
