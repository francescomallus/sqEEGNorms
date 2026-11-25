"""Per-model input handling before fitting, shared by training, evaluation and z-scoring.

clean_model_frames() cleans the rows of one model (one feature): infinite values count as missing, training
rows with a missing response or covariate are dropped for that model only, evaluation rows with missing
values or from a site without training rows are dropped, and a model whose response is missing, constant
or empty is skipped. build_manifest() applies this to all models before any fit, writes one row per model
to manifests/model_input_manifest_<label>_<job>.csv and returns the usable responses.
"""
import os
import numpy as np, pandas as pd

MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'manifests')


def clean_model_frames(train, test, y_val, x_vals, extra_test_cols=()):
    """Return (clean train, clean test, info) for one model; never raises on missing values."""
    info = dict(feature=y_val, status='ok', reason='')
    if y_val not in train.columns:
        return None, None, dict(info, status='skipped', reason='response missing from training data')
    cols = [c for c in list(x_vals) + [y_val] if c in train.columns]
    cov = [c for c in cols if c != y_val]
    dt = train[cols].replace([np.inf, -np.inf], np.nan)
    info['train_rows_in'] = len(dt)
    info['train_rows_dropped_nan_response'] = int(dt[y_val].isna().sum())
    info['train_rows_dropped_nan_covariate'] = int((dt[y_val].notna() & dt[cov].isna().any(axis=1)).sum()) if cov else 0
    dt = dt.dropna(subset=cols)
    info['train_rows_kept'] = len(dt)
    info['train_sites'] = int(dt['site'].nunique()) if 'site' in dt.columns else np.nan
    if len(dt) == 0:
        return dt, None, dict(info, status='skipped', reason='no complete training rows')
    if dt[y_val].nunique() < 2:
        return dt, None, dict(info, status='skipped', reason='response constant')
    if test is None:
        return dt, None, info
    tcols = cols + [c for c in extra_test_cols if c in test.columns and c not in cols]
    dtest = test[[c for c in tcols if c in test.columns]].copy()
    num = [c for c in cols if c in dtest.columns]
    dtest[num] = dtest[num].replace([np.inf, -np.inf], np.nan)
    info['eval_rows_in'] = len(dtest)
    keep = dtest[[c for c in cols if c in dtest.columns]].notna().all(axis=1)
    info['eval_rows_dropped_nan'] = int((~keep).sum())
    dtest = dtest[keep]
    if 'site' in dt.columns and 'site' in dtest.columns:
        unseen = ~dtest['site'].isin(dt['site'].unique())
        info['eval_rows_dropped_unseen_site'] = int(unseen.sum())
        dtest = dtest[~unseen]
    else:
        info['eval_rows_dropped_unseen_site'] = 0
    info['eval_rows_kept'] = len(dtest)
    if len(dtest) == 0:
        info['status'], info['reason'] = 'no_eval_rows', 'no complete evaluation rows'
    return dt, dtest, info


def build_manifest(train, test, y_cols, x_vals, min_subj, label):
    """Clean every model's inputs before fitting; write the manifest; return (usable responses, manifest)."""
    rows, usable = [], []
    for y in y_cols:
        dt, dtest, info = clean_model_frames(train, test, y, x_vals)
        if dt is not None and 'site' in dt.columns and 'subject' in train.columns:
            n = train.loc[dt.index, 'subject'].groupby(train.loc[dt.index, 'site']).nunique()
            info['train_sites_below_min_subjects'] = int((n < min_subj).sum())
        rows.append(info)
        if info['status'] != 'skipped':
            usable.append(y)
    man = pd.DataFrame(rows)
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    tag = f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'local'))}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    out = os.path.join(MANIFEST_DIR, f"model_input_manifest_{label}_{tag}.csv")
    man.to_csv(out, index=False)
    bad = man[man.status != 'ok']
    print(f"[MODEL INPUTS {label}] {len(man)} models: {int((man.status == 'ok').sum())} ok, {int((man.status == 'skipped').sum())} skipped, "
          f"{int((man.status == 'no_eval_rows').sum())} without evaluation rows -> {out}")
    for _, r in bad.iterrows():
        print(f"[MODEL INPUTS {label}] {r['feature']}: {r['status']} ({r['reason']})")
    return usable, man
