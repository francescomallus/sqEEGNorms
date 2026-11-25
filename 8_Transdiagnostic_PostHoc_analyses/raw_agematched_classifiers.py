"""Raw-feature LDA classification with age-matched references.

For every comparison the two groups are matched on age: in each 2-year age bin both groups are down-sampled to the
smaller count, so the two age distributions are identical. The reference pool is all reference individuals
(training and held-out), eyes closed, one recording per individual. Features are the 11 spectral features averaged
across the region columns of the training files; classification is a shrinkage LDA with 10 x 10 cross-validation,
and the p value comes from a label-permutation null of the cross-validated AUC.

Inputs:  test_all_clean.csv and train_all_clean.csv (written by 4_Training)
Outputs: <out_dir>/res_<index>.json per comparison (with the ROC curve) and, after assembling,
         raw_agematched_classifiers.csv

Usage:
    python raw_agematched_classifiers.py run --idx 0 --test_csv test_all_clean.csv --train_csv train_all_clean.csv --out_dir raw_agematched
    python raw_agematched_classifiers.py assemble --out_dir raw_agematched
"""
import argparse, json, os, re
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
from joblib import Parallel, delayed

N_REP, N_FOLD, BIN = 10, 10, 2
COMPS = [("ADHD", "Reference"), ("ASD", "Reference"), ("Alzheimer", "Reference"), ("FTD", "Reference"),
         ("Anxiety", "Reference"), ("PTSD", "Reference"),
         ("ADHD", "ASD"), ("Alzheimer", "FTD"), ("Anxiety", "PTSD")]
DIAGNOSIS_MAP = {'control': 'Reference', 'no_diagnosis': 'Reference',
                 'adhd': 'ADHD', 'asd': 'ASD',
                 'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD',
                 'anxiety': 'Anxiety', 'ptsd': 'PTSD'}
FEATS = ['paf', 'oneoverf', 'oneoverfintercept',
         'delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db',
         'theta_beta_ratio_log', 'theta_alpha_ratio_log', 'fast_slow_ratio_log']
FEATURE_COL_PATTERNS = {'paf': r'PAF$', 'oneoverf': r'oneoverf$', 'oneoverfintercept': r'oneoverfintercept$',
                        'delta_db': r'delta_dB$', 'theta_db': r'theta_dB$', 'alpha_db': r'alpha_dB$',
                        'beta_db': r'beta_dB$', 'gamma_db': r'gamma_dB$',
                        'theta_beta_ratio_log': r'theta_beta_ratio_log$',
                        'theta_alpha_ratio_log': r'theta_alpha_ratio_log$',
                        'fast_slow_ratio_log': r'fast_slow_ratio_log$'}


def _normalize_eyes(v):
    if pd.isna(v):
        return np.nan
    s = re.sub(r'\.0$', '', str(v).strip().lower())
    if s in ('0', 'ec', 'closed'):
        return 0
    if s in ('1', 'eo', 'open'):
        return 1
    return np.nan


def load_and_prepare(csv_path):
    """One row per subject and eyes condition, each feature averaged across its region columns."""
    raw = pd.read_csv(csv_path, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    raw['affected_norm'] = raw['affected'].astype(str).str.strip().str.lower()
    raw = raw[raw['affected_norm'].isin(DIAGNOSIS_MAP)].copy()
    raw['diagnosis_display'] = raw['affected_norm'].map(DIAGNOSIS_MAP)
    raw['diagnosis'] = raw['affected_norm']
    raw['eyes_num'] = raw['eyes'].map(_normalize_eyes)
    raw['eyes_label'] = raw['eyes_num'].map({0: 'EC', 1: 'EO'})
    raw['age'] = pd.to_numeric(raw['age'], errors='coerce')
    cols = list(raw.columns)
    for feat, pat in FEATURE_COL_PATTERNS.items():
        matched = [c for c in cols if re.match(r'.*_' + pat, c)]
        if not matched:
            print(f"WARNING: no columns found for feature '{feat}' (pattern: {pat})")
            raw[feat] = np.nan
        else:
            raw[feat] = raw[matched].apply(pd.to_numeric, errors='coerce').mean(axis=1)
    df = raw[['subject', 'age', 'site', 'eyes_num', 'eyes_label', 'diagnosis', 'diagnosis_display'] + FEATS].copy()
    df.dropna(subset=FEATS, how='all', inplace=True)
    return df


def load(test_csv, train_csv):
    test = load_and_prepare(test_csv)
    train = load_and_prepare(train_csv)
    df = pd.concat([test, train[train.diagnosis_display == "Reference"]], ignore_index=True)
    return df[df.eyes_label == "EC"].dropna(subset=FEATS + ["age"]).drop_duplicates("subject")


def match(a, b, seed):
    rng = np.random.RandomState(seed)
    a = a.assign(bin=(a.age // BIN).astype(int)); b = b.assign(bin=(b.age // BIN).astype(int))
    ia, ib = [], []
    for k in sorted(set(a.bin) & set(b.bin)):
        ga, gb = a[a.bin == k], b[b.bin == k]
        n = min(len(ga), len(gb))
        ia += list(rng.choice(ga.index, n, replace=False)); ib += list(rng.choice(gb.index, n, replace=False))
    return a.loc[ia], b.loc[ib]


def cv_auc(X, y, want_roc=False):
    aucs, tprs, bas = [], [], []
    grid = np.linspace(0, 1, 101)
    for rep in range(N_REP):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(N_FOLD, shuffle=True, random_state=rep).split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LDA(solver="lsqr", shrinkage="auto").fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.decision_function(sc.transform(X[te]))
        aucs.append(roc_auc_score(y, oof)); bas.append(balanced_accuracy_score(y, oof > 0))
        if want_roc:
            fpr, tpr, _ = roc_curve(y, oof); tprs.append(np.interp(grid, fpr, tpr))
    return (float(np.mean(aucs)), grid, np.mean(tprs, axis=0), float(np.mean(bas)), float(np.std(bas))) if want_roc else float(np.mean(aucs))


def null_auc(X, y, seed):
    return cv_auc(X, np.random.RandomState(seed).permutation(y))


def run(idx, test_csv, train_csv, out_dir, n_perm, n_jobs):
    os.makedirs(out_dir, exist_ok=True)
    g, r = COMPS[idx]
    df = load(test_csv, train_csv)
    A, B = match(df[df.diagnosis_display == g], df[df.diagnosis_display == r], seed=42)
    X = np.vstack([A[FEATS].values, B[FEATS].values]); y = np.r_[np.ones(len(A)), np.zeros(len(B))].astype(int)
    obs, grid, tpr, ba, ba_sd = cv_auc(X, y, want_roc=True)
    print(f"{g} vs {r}: n={len(A)}+{len(B)} age {A.age.min():.0f}-{A.age.max():.0f} AUC={obs:.3f}", flush=True)
    null = np.array(Parallel(n_jobs=n_jobs)(delayed(null_auc)(X, y, 1000 + i) for i in range(n_perm)))
    p = (1 + np.sum(null >= obs)) / (1 + n_perm)
    res = dict(group=g, ref=r, n_group=len(A), n_ref=len(B), age_min=float(A.age.min()), age_max=float(A.age.max()),
               auc=obs, ba=ba, ba_sd=ba_sd, null_mean=float(null.mean()), null_sd=float(null.std()), p=float(p), n_perm=n_perm,
               fpr=grid.tolist(), tpr=tpr.tolist())
    json.dump(res, open(f"{out_dir}/res_{idx}.json", "w"))
    print("saved", idx, "p", p, flush=True)


def assemble(out_dir):
    from statsmodels.stats.multitest import multipletests
    R = [json.load(open(f"{out_dir}/res_{i}.json")) for i in range(len(COMPS))]
    q = multipletests([x["p"] for x in R], method="fdr_bh")[1]
    for x, qq in zip(R, q): x["q"] = float(qq)
    tab = pd.DataFrame([{k: v for k, v in x.items() if k not in ("fpr", "tpr")} for x in R])
    tab.rename(columns={"q": "p_FDR"}).to_csv(f"{out_dir}/raw_agematched_classifiers.csv", index=False)
    print("assembled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "assemble"])
    ap.add_argument("--idx", type=int, help="comparison index 0-8 (run)")
    ap.add_argument("--test_csv"); ap.add_argument("--train_csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--n_jobs", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "run":
        if a.idx is None or not (a.test_csv and a.train_csv):
            ap.error("run needs --idx, --test_csv and --train_csv")
        run(a.idx, a.test_csv, a.train_csv, a.out_dir, a.n_perm, a.n_jobs)
    else:
        assemble(a.out_dir)
