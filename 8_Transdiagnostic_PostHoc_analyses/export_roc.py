"""Cross-validated ROC curves of the binary classifiers (each group against the reference, and within each category).

Inputs:  all_diags_zscores_allrows.csv from diagnoses_zscore_table.py
Outputs: <out_dir>/roc_binary_cv.json with the mean ROC curve, AUC and balanced accuracy of each comparison

Usage:
    python export_roc.py --zscore_table diagnoses_stats_results/tables/all_diags_zscores_allrows.csv \
        --out_dir supplementary_classifiers
"""

import argparse
import json
from pathlib import Path

import supplementary_classifiers as M
from group_config import load_data, make_config


def main():
    parser = argparse.ArgumentParser(description="Cross-validated ROC curves of the binary classifiers")
    parser.add_argument('--zscore_table', required=True, help="all_diags_zscores_allrows.csv")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    args = parser.parse_args()

    C = make_config(args.zscore_table, args.out_dir)
    raw_df, avg_df, features = load_data(config=C)
    avg_df['region'] = 'all_avg'
    out = {}

    def run(a, b, key):
        r = M._train_pairwise(avg_df, a, b, features, C, M.CLASSIFIER_TYPE, M.USE_ALL_ROWS, M.N_CV_FOLDS)
        if r:
            out[key] = dict(fpr=[float(x) for x in r['mean_fpr']], tpr=[float(x) for x in r['mean_tpr']],
                            auc=float(r['mean_auc']), std=float(r['std_auc']), ba=r['mean_ba'], ba_sd=r['std_ba'])

    for d in C.DIAGNOSTIC_ORDER:
        if d != C.REFERENCE_DISPLAY:
            run('Reference', d, f'{d} vs Reference')
    for cat, (d1, d2) in C.WITHIN_CATEGORY_PAIRS.items():
        run(d1, d2, f'{d1} vs {d2}')

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(C.OUTPUT_DIR) / 'roc_binary_cv.json', 'w'))
    print({k: round(v['auc'], 3) for k, v in out.items()})


if __name__ == "__main__":
    main()
