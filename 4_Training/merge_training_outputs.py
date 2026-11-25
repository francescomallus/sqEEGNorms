"""Merge the per-model outputs of a training run.

Concatenates the evaluation CSVs, collects the per-model fit results into comparison, convergence and
summary tables, and summarizes which degrees-of-freedom rung (6,5,4 / 5,4,3 / 4,3,2) each model accepted.

Usage:
    python merge_training_outputs.py <models_dir>/PVC_formulaC[_ICA]
"""

import os, sys, glob, pickle
import pandas as pd

root = sys.argv[1]
eval_dir = os.path.join(root, 'evaluation_results')
cache_dir = os.path.join(root, 'model_cache')
rds = sorted(glob.glob(os.path.join(cache_dir, 'saved_models', '*.rds')))
print('rds models:', len(rds))

dfs = []
for f in sorted(glob.glob(os.path.join(eval_dir, '*.csv'))):
    d = pd.read_csv(f)
    d['source_file'] = os.path.basename(f)
    dfs.append(d)
pd.concat(dfs, ignore_index=True).to_csv(os.path.join(root, 'all_evaluations_aggregated.csv'), index=False)
print('evaluation CSVs:', len(dfs))

comp, conv, summ = [], [], []
for f in sorted(g for g in glob.glob(os.path.join(cache_dir, '*_result.pkl')) if not g.endswith('_eval_result.pkl')):
    y_val = os.path.basename(f)[:-len('_result.pkl')]
    with open(f, 'rb') as fh:
        results = pickle.load(fh)
    row, crow = {'y_val': y_val}, {'y_val': y_val}
    for r in results:
        row[f"{r['formula']}_AIC"] = r['AIC']
        row[f"{r['formula']}_BIC"] = r['BIC']
        crow[f"{r['formula']}_convergence"] = r['converged']
    ba = min(results, key=lambda x: x['AIC'])
    bb = min(results, key=lambda x: x['BIC'])
    row['best_formula_AIC'] = f"{ba['formula']} ({ba['AIC']:.2f})"
    row['best_formula_BIC'] = f"{bb['formula']} ({bb['BIC']:.2f})"
    comp.append(row); conv.append(crow)
    summ.append({'y_val': y_val, 'best_AIC_formula': ba['formula'], 'best_AIC_value': ba['AIC'],
                 'best_BIC_formula': bb['formula'], 'best_BIC_value': bb['BIC']})
pd.DataFrame(comp).to_csv(os.path.join(root, 'comparison_df.csv'), index=False)
pd.DataFrame(conv).to_csv(os.path.join(root, 'convergence_df.csv'), index=False)
pd.DataFrame(summ).to_csv(os.path.join(root, 'summary_df.csv'), index=False)
print('result pickles:', len(comp))

lgs = sorted(glob.glob(os.path.join(root, 'ladder_log*.csv')))
if lgs:
    L = pd.concat([pd.read_csv(g, header=None, names=['feature', 'rung', 'status', 'mu_out', 'sigma_rel'], on_bad_lines='skip') for g in lgs], ignore_index=True)
    L = L[L['feature'] != 'feature'].copy()
    L['rung'] = pd.to_numeric(L['rung'], errors='coerce')
    L = L[L['rung'].isin([1, 2, 3]) & L['status'].notna()].copy()
    L['rung'] = L['rung'].astype(int)
    acc = L[L['status'] == 'accepted'].groupby('feature')['rung'].min().rename('final_rung')
    att = L.groupby('feature')['rung'].max().rename('attempts')
    S = pd.concat([att, acc], axis=1).reset_index()
    S['df'] = S['final_rung'].map({1: '6,5,4', 2: '5,4,3', 3: '4,3,2'})
    S.to_csv(os.path.join(root, 'ladder_summary.csv'), index=False)
    print('final rung counts:', S['final_rung'].value_counts(dropna=False).to_dict())
    print('features with NO accepted rung:', S[S['final_rung'].isna()]['feature'].tolist())
miss = sorted(set(os.path.basename(f)[:-len('_result.pkl')] for f in glob.glob(os.path.join(cache_dir, '*_result.pkl')) if not f.endswith('_eval_result.pkl')) -
              set(os.path.basename(f)[len('model_'):-len('_formula1.rds')] for f in rds))
print('features with result but no saved model:', miss)
