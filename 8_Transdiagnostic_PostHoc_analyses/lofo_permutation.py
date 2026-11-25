"""Permutation test of the leave-one-feature-out change in AUC (binary LDA, each diagnosis vs reference).

Labels are permuted across subjects (same scheme as the classifier permutation test); for every permutation the
full-feature and each leave-one-out cross-validated AUC are recomputed on the same permuted labels, so the null is
the distribution of delta-AUC = AUC(all) - AUC(feature left out) when features carry no label information. The
observed AUCs use 10 x 10 cross-validation, the null 3 x 10 per permutation.

Inputs:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py
Outputs: <out_dir>/res_<index>.json per diagnosis and, after assembling, lofo_permutation.csv

Usage:
    python lofo_permutation.py --zscore_table all_diags_zscores_allrows.csv --out_dir lofo --diag_index 0
    python lofo_permutation.py --zscore_table all_diags_zscores_allrows.csv --out_dir lofo
"""
import argparse, json, os
import numpy as np, pandas as pd
import classifiers_utils as cu
import supplementary_classifiers as M
from group_config import Config, load_data, make_config
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
N_REP, N_FOLD = 10, 10; NULL_REP = 3
DIAGS = [d for d in Config().DIAGNOSTIC_ORDER if d != 'Reference']

def cv_auc(X, y, groups, n_rep=None):
    aucs = []
    for rep in range(n_rep or N_REP):
        oy, op = [], []
        for tr, te in StratifiedGroupKFold(n_splits=N_FOLD, shuffle=True, random_state=rep).split(X, y, groups=groups):
            sc = StandardScaler().fit(X[tr]); ytr, yte = y[tr], y[te]
            if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2: continue
            clf = LDA(solver='lsqr', shrinkage='auto').fit(sc.transform(X[tr]), ytr)
            op.append(clf.decision_function(sc.transform(X[te]))); oy.append(yte)
        aucs.append(roc_auc_score(np.concatenate(oy), np.concatenate(op)))
    return float(np.mean(aucs))

def deltas(X, y, groups, n_rep=None):
    base = cv_auc(X, y, groups, n_rep)
    return base, np.array([base - cv_auc(np.delete(X, j, axis=1), y, groups, n_rep) for j in range(X.shape[1])])

def one_perm(X, y, groups, subs, ysub, seed):
    rng = np.random.RandomState(seed); perm = rng.permutation(ysub)
    m = dict(zip(subs, perm)); yp = np.array([m[g] for g in groups])
    return deltas(X, yp, groups, NULL_REP)[1]

def run(idx, C, OUT, N_PERM, n_jobs):
    diag = DIAGS[idx]
    raw_df, avg_df, features = load_data(config=C); avg_df['region'] = 'all_avg'
    wide, feats = cu.prepare_multivariate_data_pairwise(avg_df, diag, 'Reference', features, C, M.USE_ALL_ROWS)
    X = wide[feats].values; y = (wide['diagnosis_display'] == diag).astype(int).values; groups = wide['subject'].values
    base, obs = deltas(X, y, groups)
    print(diag, "n", len(y), "base AUC", round(base, 3), flush=True)
    subs = np.unique(groups); first = pd.Series(y, index=groups).groupby(level=0).first(); ysub = first.loc[subs].values
    null = np.array(Parallel(n_jobs=n_jobs)(delayed(one_perm)(X, y, groups, subs, ysub, 5000 + i) for i in range(N_PERM)))
    p = (1 + (np.abs(null) >= np.abs(obs)[None, :]).sum(0)) / (1 + N_PERM)
    json.dump(dict(diag=diag, features=feats, base_auc=base, delta=obs.tolist(), p=p.tolist(), null_mean=null.mean(0).tolist(), null_sd=null.std(0).tolist(), n_perm=N_PERM), open(f"{OUT}/res_{idx}.json", "w"))
    print("saved", diag, flush=True)

def assemble(OUT):
    from statsmodels.stats.multitest import multipletests
    R = [json.load(open(f"{OUT}/res_{i}.json")) for i in range(len(DIAGS))]
    rows = []
    for r in R:
        for f, d, p, m, s in zip(r['features'], r['delta'], r['p'], r['null_mean'], r['null_sd']):
            rows.append(dict(diagnosis=r['diag'], feature=f, base_auc=r['base_auc'], delta_auc=d, null_mean=m, null_sd=s, p=p, n_permutations=r['n_perm']))
    t = pd.DataFrame(rows); t['p_FDR'] = multipletests(t['p'], method='fdr_bh')[1]
    t.to_csv(f"{OUT}/lofo_permutation.csv", index=False); print(t[t.p_FDR < .05].round(4).to_string(index=False)); print(len(t), "cells")

def main():
    parser = argparse.ArgumentParser(description="Permutation test of the leave-one-feature-out change in AUC")
    parser.add_argument('--zscore_table', required=True, help="all_diags_zscores_allrows.csv")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    parser.add_argument('--diag_index', type=int, default=None,
                        help=f"Run one diagnosis (0 to {len(DIAGS) - 1}); omit to assemble the results of all diagnoses")
    parser.add_argument('--n_perm', type=int, default=10000)
    parser.add_argument('--n_jobs', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.diag_index is None:
        assemble(args.out_dir)
    else:
        C = make_config(args.zscore_table, args.out_dir)
        run(args.diag_index, C, args.out_dir, args.n_perm, args.n_jobs)


if __name__ == "__main__":
    main()
