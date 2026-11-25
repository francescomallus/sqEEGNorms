"""Re-split concordance without the excluded split(s).

Rebuilds the concordance summary from fold_concordance_pairs_long.csv (resplit_concordance.py) leaving out every pair that
involves an excluded split. The summary is first rebuilt from all pairs and must reproduce fold_concordance_summary.csv.

Usage:
    python resplit_exclude.py --concordance_dir resplit_concordance --exclude 2
Output: <concordance_dir>/fold_concordance_summary_no_split<k>.csv (the excluded indices joined by '_')
"""
import argparse
import os

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Re-split concordance without the excluded split(s)")
parser.add_argument('--concordance_dir', required=True)
parser.add_argument('--exclude', type=int, nargs='+', required=True, help="Indices of the splits to leave out")
args = parser.parse_args()

EXCLUDED_SPLITS = set(args.exclude)
D = args.concordance_dir
pl = pd.read_csv(os.path.join(D, "fold_concordance_pairs_long.csv")); old = pd.read_csv(os.path.join(D, "fold_concordance_summary.csv"))


def summ(p):
    g = p.groupby(["feature", "item"]).agg(min_ccc=("ccc", "min"), median_ccc=("ccc", "median"), min_pearson=("pearson", "min"), median_pearson=("pearson", "median")).reset_index()
    return g


chk = old.merge(summ(pl), on=["feature", "item"], suffixes=("_o", "_n"))
dif = max(np.abs(chk[c + "_o"] - chk[c + "_n"]).max() for c in ("min_ccc", "median_ccc", "min_pearson", "median_pearson"))
print("validation rows", len(chk), "of", len(old), "max abs diff vs existing summary", dif); assert len(chk) == len(old) and dif < 1e-9
keep = pl[~pl.fold_i.isin(EXCLUDED_SPLITS) & ~pl.fold_j.isin(EXCLUDED_SPLITS)]
new = summ(keep); new.insert(2, "age_lo", old.age_lo.iloc[0]); new.insert(3, "age_hi", old.age_hi.iloc[0])
out = os.path.join(D, "fold_concordance_summary_no_split" + "_".join(map(str, sorted(EXCLUDED_SPLITS))) + ".csv")
new.to_csv(out, index=False); print("written", len(new), "rows; pairs kept", len(keep), "of", len(pl), "excluded", sorted(EXCLUDED_SPLITS))
