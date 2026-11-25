"""Defines ONCE the fixed held-out reference set of the external site for the site-transfer comparison by calibration sample size.

All reference individuals of the cached predictions (all 11 regions) are ranked by age and split into 10 age strata. The held-out
set is drawn age-stratified with a fixed seed (20261105 + split - 1) and has size = (all reference individuals) - (largest
calibration size), so that every calibration size can be drawn from the remaining individuals.

Inputs:  <cache_dir>/preds_*.csv (site_transfer_cache.py)
Output:  <out_dir>/heldout_subjects_s<split>.csv (subject, age)

Usage:
    python site_transfer_fixed_sets.py --cache_dir cache --out_dir methods_comparison_fixed [--max_n 436] --split 1
"""
import argparse
import os, glob
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cache_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--max_n", type=int, default=436); ap.add_argument("--split", type=int, required=True, help="1 to 10")
A = ap.parse_args()
MAX_N, SPLIT = A.max_n, A.split; SEED = 20261105 + SPLIT - 1
OUT = A.out_dir; os.makedirs(OUT, exist_ok=True)
d = pd.concat([pd.read_csv(f, usecols=["subject", "age", "is_reference", "y"]) for f in sorted(glob.glob(os.path.join(A.cache_dir, "preds_*.csv")))])
d = d[d["is_reference"] & d["y"].notna()]; age = d.groupby("subject")["age"].mean()
n_all = len(age); n_held = n_all - MAX_N; print("reference individuals", n_all, "| held-out", n_held, "| max calibration", MAX_N)
bins = pd.qcut(age.rank(method="first"), q=10, labels=False); rng = np.random.default_rng(SEED); out = []
for b in range(10):
    m = age.index[bins == b].values; out += list(rng.choice(m, size=int(round(n_held * len(m) / n_all)), replace=False))
rest = np.setdiff1d(age.index.values, out)
while len(out) < n_held: x = rng.choice(rest); out.append(x); rest = rest[rest != x]
out = out[:n_held]; h = age.loc[out].rename("age").reset_index(); h.to_csv(os.path.join(OUT, f"heldout_subjects_s{SPLIT}.csv"), index=False)
print("saved", len(h), "held-out individuals | age: held-out median %.1f (range %.1f-%.1f) | rest median %.1f" % (h.age.median(), h.age.min(), h.age.max(), age.drop(h.subject).median()))
