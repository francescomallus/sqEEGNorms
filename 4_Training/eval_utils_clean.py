"""Per-feature-clean held-out evaluation of fitted models.

For each model, rows with missing values in the response or a covariate, and evaluation rows from sites
absent from that model's training data, are dropped for that model only before evaluate_detailed is called.
Without this, a single missing value in a shared evaluation frame turns the whole metric set of a feature into NaN.
"""
import os
import numpy as np
import pandas as pd


def evaluate_features_clean(y_val_columns, model_dir, train_all, test_all, x_vals,
                             formula_name='formula1', func_name='SHASH',
                             handle_outliers=True, transform=True,
                             affected_col='affected', model_loader=None,
                             reference_labels=("control", "no_diagnosis"),
                             verbose=False):
    """
    Re-evaluate already-fitted, already-saved models with per-feature-clean
    train/test data. Returns {y_val: pandas.DataFrame} in the same
    Category/Metric/Value shape run_combined_evaluation() produces, so callers
    can drop the result straight into their existing concat/save logic.

    Parameters
    ----------
    y_val_columns : list[str]
    model_dir : str
        Directory holding model_{y_val}_{formula_name}.rds files.
    train_all, test_all : pandas.DataFrame
        Full (uncleaned) training/held-out frames, same ones passed to
        run_multiple_formula_models originally.
    x_vals : list[str]
        Covariate columns (age, sex, eyes, site, ...).
    model_loader : callable, optional
        Injected Gamlss.load_model (avoids importing normgamlss here).
    reference_labels : tuple[str], default ("control", "no_diagnosis")
        `affected_col` values treated as the healthy reference population
        (mapped to None -> included in the calibration/Z-score computation).
        Everything else keeps its own label (excluded from reference, scored
        as a clinical group instead). Default matches every existing caller's
        prior hardcoded behavior unchanged. Pass ("control",) to evaluate
        against a control-only reference (excluding no_diagnosis from the
        calibration population) without touching the underlying test_all.
    """
    if model_loader is None:
        raise ValueError("model_loader (Gamlss.load_model) must be provided")
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from model_inputs import clean_model_frames

    results = {}
    dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness',
                      'Kurtosis', 'Normality_Test_Statistic', 'MAE', 'MSE', 'RMSE',
                      'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
    dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2

    for y_val in y_val_columns:
        model_path = os.path.join(model_dir, f"model_{y_val}_{formula_name}.rds")
        if not os.path.exists(model_path):
            print(f"[eval_utils_clean] {y_val}: model not found, skipping")
            continue

        cols = x_vals + [y_val]
        dt, dtest, info = clean_model_frames(train_all, test_all, y_val, x_vals,
                                             extra_test_cols=([affected_col] if affected_col in test_all.columns else []))
        if dt is None or dtest is None or len(dtest) == 0:
            print(f"[eval_utils_clean] {y_val}: {info['status']} ({info.get('reason', '')}), metrics set to NaN")
            results[y_val] = pd.DataFrame({'Category': dummy_categories, 'Metric': dummy_metrics, 'Value': [np.nan] * len(dummy_metrics)})
            continue
        print(f"[eval_utils_clean] {y_val}: rows dropped before evaluation: train {info['train_rows_in'] - info['train_rows_kept']}, "
              f"eval NaN {info['eval_rows_dropped_nan']}, eval unseen site {info['eval_rows_dropped_unseen_site']}")


        if 'site' in dt.columns and 'site' in dtest.columns:
            unseen_sites = set(dtest['site'].unique()) - set(dt['site'].unique())
            if unseen_sites:
                n_before = len(dtest)
                dtest = dtest[~dtest['site'].isin(unseen_sites)].copy()
                print(f"[eval_utils_clean] {y_val}: dropped {n_before - len(dtest)} "
                      f"test row(s) from site(s) unseen in train: {unseen_sites}")

        affected = None
        if affected_col in dtest.columns:
            affected = (~dtest[affected_col].isin(reference_labels)).values
            dtest = dtest.drop(columns=[affected_col])

        try:
            model = model_loader(model_path)
            eval_result = model.evaluate_detailed(
                test_data=dtest, train_data=dt, func_name=func_name,
                handle_outliers=handle_outliers, transform=transform,
                verbose=verbose, affected=affected
            )
            results[y_val] = eval_result
            print(f"[eval_utils_clean] {y_val}: evaluated clean, "
                  f"train n={len(dt)}, test n={len(dtest)}")
        except Exception as e:
            print(f"[eval_utils_clean] {y_val}: evaluation failed: {e}")
            results[y_val] = pd.DataFrame({'Category': dummy_categories,
                                            'Metric': dummy_metrics,
                                            'Value': [np.nan] * len(dummy_metrics)})
    return results
