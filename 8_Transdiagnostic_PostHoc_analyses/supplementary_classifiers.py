"""Classifiers for the diagnostic groups, with label-permutation tests.

Trains, on the subject-level z-scores, (1) a multiclass one-versus-rest classifier over the six groups and the
reference, (2) a binary classifier of each group against the reference and (3) a binary classifier within each
diagnostic category (ADHD vs ASD, Alzheimer vs FTD, anxiety vs PTSD), all with subject-grouped cross-validation.
Each comparison is tested with label permutations.

Inputs:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py
Outputs: <out_dir>/Supplementary_Table_AllClassifiers.csv, Supplementary_Table_PermutationTests.csv

Usage:
    python supplementary_classifiers.py --zscore_table diagnoses_stats_results/tables/all_diags_zscores_allrows.csv \
        --out_dir supplementary_classifiers [--n_permutations 10000]
"""

import argparse

import numpy as np
import pandas as pd

import classifiers_utils
from group_config import load_data, make_config

CLASSIFIER_TYPE = 'lda'
N_CV_FOLDS = 10
N_PERMUTATIONS = 10000
USE_ALL_ROWS = False


def _sig_stars(p):
    """Convert p-value to significance stars."""
    if p is None or np.isnan(p):
        return ''
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    return ''


def _format_pvalue(p):
    """Format p-value for display."""
    if p is None or np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return f'{p:.2e}'
    return f'{p:.4f}'


def _train_pairwise(df, diag1, diag2, features, config, classifier,
                    use_all_rows, n_splits):
    """Dispatch to train_lda_pairwise or train_logistregr_pairwise."""
    if classifier == 'logistic':
        return classifiers_utils.train_logistregr_pairwise(
            df, diag1, diag2, features, config,
            use_all_rows=use_all_rows, n_splits=n_splits,
        )
    else:
        return classifiers_utils.train_lda_pairwise(
            df, diag1, diag2, features, config,
            use_all_rows=use_all_rows, n_splits=n_splits,solver='lsqr', shrinkage='auto'
        )


def run_all_classifiers(raw_df, features, config=None,
                        classifier=CLASSIFIER_TYPE,
                        n_cv_folds=N_CV_FOLDS,
                        use_all_rows=USE_ALL_ROWS):
    """
    Train and evaluate every classifier variant.

    Returns
    -------
    results : dict
        'multiclass'       – ClassifierResult
        'vsref'            – dict[diag] → pairwise result dict
        'within_category'  – dict[label] → pairwise result dict
    """
    results = {}
    mv_source = raw_df


    print("\n" + "=" * 60)
    print("1) MULTICLASS CLASSIFIER (1-vs-All OvR)")
    print("=" * 60)
    multiclass_result = classifiers_utils.train_multiclass_classifier(
        mv_source,
        features=features,
        config=config,
        use_all_rows=use_all_rows,
        n_splits=n_cv_folds,
        classifier_type=classifier,
        solver='lsqr', shrinkage='auto',
        target_classes=config.DIAGNOSTIC_ORDER,
    )
    results['multiclass'] = multiclass_result


    print("\n" + "=" * 60)
    print("2) BINARY CLASSIFIERS – each Diagnosis vs Reference")
    print("=" * 60)
    vsref = {}
    for diag in config.DIAGNOSTIC_ORDER:
        if diag == config.REFERENCE_DISPLAY:
            continue
        print(f"   Training {diag} vs Reference ...")
        res = _train_pairwise(
            mv_source, 'Reference', diag, features, config,
            classifier, use_all_rows, n_cv_folds,
        )
        if res:
            vsref[diag] = res
            print(f"   📈 AUC = {res['mean_auc']:.3f} ± {res['std_auc']:.3f}")
        else:
            print(f"   ⚠️ {diag} vs Reference: insufficient data, skipped")
    results['vsref'] = vsref


    print("\n" + "=" * 60)
    print("3) BINARY CLASSIFIERS – within-category pairwise")
    print("=" * 60)
    within = {}
    for cat_label, (d1, d2) in config.WITHIN_CATEGORY_PAIRS.items():
        print(f"   Training {d1} vs {d2} ({cat_label}) ...")
        res = _train_pairwise(
            mv_source, d1, d2, features, config,
            classifier, use_all_rows, n_cv_folds,
        )
        if res:
            within[f'{d1} vs {d2}'] = res
            print(f"   📈 AUC = {res['mean_auc']:.3f} ± {res['std_auc']:.3f}")
        else:
            print(f"   ⚠️ {d1} vs {d2}: insufficient data, skipped")
    results['within_category'] = within

    return results


def run_all_permutation_tests(raw_df, features, results,
                               config=None,
                               classifier=CLASSIFIER_TYPE,
                               n_cv_folds=N_CV_FOLDS,
                               n_permutations=N_PERMUTATIONS,
                               use_all_rows=USE_ALL_ROWS):
    """
    Run permutation_test_classifier for ALL comparison types.

    For multiclass, also computes micro-average and macro-average AUC
    permutation p-values by post-processing the per-class null distributions.

    Augments `results` dict in-place.
    """
    perm_results = {}


    print("\n" + "=" * 60)
    print(f"PERMUTATION TESTS: Binary vs Reference ({n_permutations:,} perms)")
    print("=" * 60)
    for diag in config.DIAGNOSTIC_ORDER:
        if diag == config.REFERENCE_DISPLAY:
            continue
        if diag not in results.get('vsref', {}):
            continue
        print(f"\n   🔄 {diag} vs Reference ...")
        perm = classifiers_utils.permutation_test_classifier(
            raw_df,
            target_classes=[config.REFERENCE_DISPLAY, diag],
            features=features,
            config=config,
            classifier_type=classifier,
            solver='lsqr', shrinkage='auto',
            use_all_rows=use_all_rows,
            n_permutations=n_permutations,
            n_splits=n_cv_folds,
            verbose=True,
        )
        perm_results[f'{diag}_vs_Ref'] = perm


        p = perm['p_values_auc'].get(diag, np.nan)
        results['vsref'][diag]['perm_pvalue'] = p
        results['vsref'][diag]['perm_result'] = perm
        print(f"   ✅ {diag} vs Ref: p = {_format_pvalue(p)} {_sig_stars(p)}")


    print("\n" + "=" * 60)
    print(f"PERMUTATION TESTS: Within-category pairwise ({n_permutations:,} perms)")
    print("=" * 60)
    for cat_label, (d1, d2) in config.WITHIN_CATEGORY_PAIRS.items():
        label = f'{d1} vs {d2}'
        if label not in results.get('within_category', {}):
            continue
        print(f"\n   🔄 {label} ({cat_label}) ...")
        perm = classifiers_utils.permutation_test_classifier(
            raw_df,
            target_classes=[d1, d2],
            features=features,
            config=config,
            classifier_type=classifier,
            use_all_rows=use_all_rows,
            n_permutations=n_permutations,
            n_splits=n_cv_folds,
            verbose=True,
        )
        perm_results[label] = perm


        p = perm['p_values_auc'].get(d1, np.nan)
        results['within_category'][label]['perm_pvalue'] = p
        results['within_category'][label]['perm_result'] = perm
        print(f"   ✅ {label}: p = {_format_pvalue(p)} {_sig_stars(p)}")


    print("\n" + "=" * 60)
    print(f"PERMUTATION TESTS: Multiclass OvR ({n_permutations:,} perms)")
    print("=" * 60)
    perm = classifiers_utils.permutation_test_classifier(
        raw_df,
        target_classes=config.DIAGNOSTIC_ORDER,
        features=features,
        config=config,
        classifier_type=classifier,
        use_all_rows=use_all_rows,
        solver='lsqr', shrinkage='auto',
        n_permutations=n_permutations,
        n_splits=n_cv_folds,
        verbose=True,
    )


    classes = perm['classes']
    n_perm = perm['n_permutations']


    null_macro = np.zeros(n_perm, dtype=np.float32)
    obs_macro = 0.0
    for c in classes:
        null_macro += perm['null_distributions_auc'][c]
        obs_macro += perm['observed_auc'][c]
    null_macro /= len(classes)
    obs_macro /= len(classes)

    p_macro = (np.sum(null_macro >= obs_macro) + 1) / (n_perm + 1)

    perm['observed_auc']['macro-average'] = obs_macro
    perm['null_distributions_auc']['macro-average'] = null_macro
    perm['p_values_auc']['macro-average'] = p_macro
    perm['mean_null_auc']['macro-average'] = float(np.mean(null_macro))
    perm['std_null_auc']['macro-average'] = float(np.std(null_macro))


    mc_result = results.get('multiclass')
    if mc_result is not None and hasattr(mc_result, 'roc_data'):
        roc_data = mc_result.roc_data
        if 'micro-average' in roc_data:
            obs_micro = roc_data['micro-average']['auc']
        else:
            obs_micro = obs_macro
    else:
        obs_micro = obs_macro


    class_counts = {}
    for c in classes:

        class_counts[c] = 1.0
    if mc_result is not None and hasattr(mc_result, 'roc_data'):
        for c in classes:
            if c in mc_result.roc_data and 'n_positive' in mc_result.roc_data[c]:
                class_counts[c] = mc_result.roc_data[c]['n_positive']

    total_count = sum(class_counts.values())
    weights = {c: class_counts[c] / total_count for c in classes}

    null_micro = np.zeros(n_perm, dtype=np.float32)
    for c in classes:
        null_micro += weights[c] * perm['null_distributions_auc'][c]

    p_micro = (np.sum(null_micro >= obs_micro) + 1) / (n_perm + 1)

    perm['observed_auc']['micro-average'] = obs_micro
    perm['null_distributions_auc']['micro-average'] = null_micro
    perm['p_values_auc']['micro-average'] = p_micro
    perm['mean_null_auc']['micro-average'] = float(np.mean(null_micro))
    perm['std_null_auc']['micro-average'] = float(np.std(null_micro))

    perm_results['multiclass'] = perm


    if mc_result is not None:
        mc_result.perm_result = perm
        mc_result.perm_pvalues = perm['p_values_auc']
        mc_result.perm_pvalue_accuracy = perm['p_value_accuracy']
        for cls, p_cls in perm['p_values_auc'].items():
            print(f"   ✅ {cls} (OvR): p = {_format_pvalue(p_cls)} {_sig_stars(p_cls)}")
        print(f"   ✅ Overall accuracy: p = {_format_pvalue(perm['p_value_accuracy'])} "
              f"{_sig_stars(perm['p_value_accuracy'])}")

    results['perm_results'] = perm_results
    return results


def _build_accuracy_summary(multiclass_result, vsref, within, config):
    """Each entry: label → {'balanced_accuracy', 'n_classes', 'color', 'perm_pvalue'}"""
    summary = {}

    if hasattr(multiclass_result, 'roc_data'):

        for cls in classifiers_utils.sort_diagnoses(list(multiclass_result.roc_data.keys())):
            if cls in ('micro-average', 'macro-average'):
                continue
            roc = multiclass_result.roc_data[cls]
            p = None
            if hasattr(multiclass_result, 'perm_pvalues'):
                p = multiclass_result.perm_pvalues.get(cls, None)
            summary[f'{cls} (OvR)'] = {
                'balanced_accuracy': roc['auc'],
                'n_classes': multiclass_result.n_classes,
                'perm_pvalue': p,
            }


        if 'micro-average' in multiclass_result.roc_data:
            roc_micro = multiclass_result.roc_data['micro-average']
            p_micro = None
            if hasattr(multiclass_result, 'perm_pvalues'):
                p_micro = multiclass_result.perm_pvalues.get('micro-average', None)
            summary['Micro-average (OvR)'] = {
                'balanced_accuracy': roc_micro['auc'],
                'n_classes': multiclass_result.n_classes,
                'perm_pvalue': p_micro,
            }


        if 'macro-average' in multiclass_result.roc_data:
            roc_macro = multiclass_result.roc_data['macro-average']
            p_macro = None
            if hasattr(multiclass_result, 'perm_pvalues'):
                p_macro = multiclass_result.perm_pvalues.get('macro-average', None)
            summary['Macro-average (OvR)'] = {
                'balanced_accuracy': roc_macro['auc'],
                'n_classes': multiclass_result.n_classes,
                'perm_pvalue': p_macro,
            }

    for diag in classifiers_utils.sort_diagnoses(list(vsref.keys())):
        res = vsref[diag]
        summary[f'{diag} vs Ref'] = {
            'balanced_accuracy': res['mean_auc'],
            'n_classes': 2,
            'perm_pvalue': res.get('perm_pvalue', None),
            'n_splits_used': res.get('n_splits', None),
        }

    for label, res in within.items():
        d1 = label.split(' vs ')[0].strip()
        summary[label] = {
            'balanced_accuracy': res['mean_auc'],
            'n_classes': 2,
            'perm_pvalue': res.get('perm_pvalue', None),
            'n_splits_used': res.get('n_splits', None),
        }

    return summary


def save_results(results, config):
    """Save the summary CSV and the permutation results CSV."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


    rows = []
    for label, info in results['accuracy_summary'].items():
        p = info.get('perm_pvalue', None)
        sig = _sig_stars(p) if p is not None else ''
        rows.append({
            'comparison': label,
            'AUC': info['balanced_accuracy'],
            'n_classes': info['n_classes'],
            'type': 'multiclass_OvR' if info['n_classes'] > 2 else 'binary',
            'perm_pvalue': p,
            'significance': sig if sig else 'n.s.' if p is not None else '',
            'n_splits_used': info.get('n_splits_used', None),
        })
    df_out = pd.DataFrame(rows)
    csv_path = config.OUTPUT_DIR / 'Supplementary_Table_AllClassifiers.csv'
    df_out.to_csv(csv_path, index=False)
    print(f"💾 Saved {csv_path}")


    if 'perm_results' in results:
        perm_rows = []
        for label, perm in results['perm_results'].items():
            if label == 'multiclass':
                for cls, p in perm['p_values_auc'].items():
                    perm_rows.append({
                        'comparison': f'{cls} (OvR)',
                        'observed_auc': perm['observed_auc'].get(cls, np.nan),
                        'mean_null_auc': perm['mean_null_auc'].get(cls, np.nan),
                        'std_null_auc': perm['std_null_auc'].get(cls, np.nan),
                        'p_value': p,
                        'significance': _sig_stars(p) or 'n.s.',
                        'n_permutations': perm['n_permutations'],
                        'type': 'multiclass_OvR',
                    })

                perm_rows.append({
                    'comparison': 'Overall accuracy (multiclass)',
                    'observed_auc': perm['observed_accuracy'],
                    'mean_null_auc': perm['mean_null_accuracy'],
                    'std_null_auc': perm['std_null_accuracy'],
                    'p_value': perm['p_value_accuracy'],
                    'significance': _sig_stars(perm['p_value_accuracy']) or 'n.s.',
                    'n_permutations': perm['n_permutations'],
                    'type': 'multiclass_accuracy',
                })
            else:
                for cls, p in perm['p_values_auc'].items():
                    perm_rows.append({
                        'comparison': label,
                        'class': cls,
                        'observed_auc': perm['observed_auc'].get(cls, np.nan),
                        'mean_null_auc': perm['mean_null_auc'].get(cls, np.nan),
                        'std_null_auc': perm['std_null_auc'].get(cls, np.nan),
                        'p_value': p,
                        'significance': _sig_stars(p) or 'n.s.',
                        'n_permutations': perm['n_permutations'],
                        'type': 'binary',
                    })
        perm_df = pd.DataFrame(perm_rows)
        perm_csv = config.OUTPUT_DIR / 'Supplementary_Table_PermutationTests.csv'
        perm_df.to_csv(perm_csv, index=False)
        print(f"💾 Saved {perm_csv}")

    print(f"\n✅ All supplementary results saved to: {config.OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Classifiers of the diagnostic groups with permutation tests")
    parser.add_argument('--zscore_table', required=True, help="all_diags_zscores_allrows.csv")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    parser.add_argument('--n_permutations', type=int, default=N_PERMUTATIONS)
    parser.add_argument('--n_cv_folds', type=int, default=N_CV_FOLDS)
    args = parser.parse_args()

    config = make_config(args.zscore_table, args.out_dir)
    raw_df, avg_df, features = load_data(config=config)
    avg_df['region'] = 'all_avg'

    results = run_all_classifiers(
        avg_df, features, config=config, classifier=CLASSIFIER_TYPE,
        n_cv_folds=args.n_cv_folds, use_all_rows=USE_ALL_ROWS)

    results = run_all_permutation_tests(
        avg_df, features, results, config=config, classifier=CLASSIFIER_TYPE,
        n_cv_folds=args.n_cv_folds, n_permutations=args.n_permutations, use_all_rows=USE_ALL_ROWS)

    results['accuracy_summary'] = _build_accuracy_summary(
        results['multiclass'], results['vsref'], results['within_category'], config)

    save_results(results, config)


if __name__ == "__main__":
    main()
