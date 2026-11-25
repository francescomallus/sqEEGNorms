"""Replacements for Gamlss.predict_all() and the methods built on it, for models fitted with pvc() smoothers.

Gamlss.predict_all() calls R's predictAll(), which fails for models with pvc() terms ("$ operator is
invalid for atomic vectors"). The functions here reimplement predict_all, z_score, evaluate, evaluate_ml and
evaluate_detailed with a fallback to R's per-parameter predict().
They are adapted from the corresponding methods of normgamlss (Sharma et al., MIT license) and call back
into the unchanged Gamlss class; models without pvc() terms give the same results as the original methods.

On import, the patched gamlss.pvc from gamlss_pvc_patched.R (same folder) replaces gamlss::gamlss.pvc for
the R session, which fixes the predict-time handling of fixed-df terms with a factor `by` variable.
"""

import re
import numpy as np
import pandas as pd

import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr


gamlss = importr('gamlss')
stats = importr('stats')


import os as _os
_pvc_patch_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'gamlss_pvc_patched.R')
robjects.r(f'source("{_pvc_patch_path}")')
robjects.r('assignInNamespace("gamlss.pvc", .patched_gamlss_pvc, ns="gamlss")')


def _build_safe_predictall_rcode(model_name, test_data_name, train_data_name,
                                  type_val, param_names):
    """
    Build the R code block that replaces the plain

        m_predicted <- predictAll(model, newdata=..., data=..., type=..., se.fit=FALSE)

    call with a tryCatch: on success, behaves exactly like the original.
    On the specific `l$beta`/atomic-vector error (pvc()-shaped models),
    falls back to per-parameter predict(). Any other error re-raises
    unchanged via stop(e).
    """
    predictall_lines = "\n        ".join(
        f"{p}_pred <- m_predicted${p}" for p in param_names
    )
    fallback_lines = "\n            ".join(
        f'{p}_pred <<- predict({model_name}, what="{p}", newdata={test_data_name}, '
        f'data={train_data_name}, type="{type_val}", se.fit=FALSE)'
        for p in param_names
    )
    df_call = "data.frame(" + ", ".join(f"{p}_pred" for p in param_names) + ")"

    r_code = f"""
    .gamlss_safe_fallback_used <- FALSE
    tryCatch({{
        m_predicted <- predictAll({model_name},
                                newdata = {test_data_name},
                                data = {train_data_name},
                                type = "{type_val}",
                                se.fit = FALSE)
        {predictall_lines}
    }}, error = function(e) {{
        msg <- conditionMessage(e)
        if (grepl("beta", msg, fixed = TRUE) && grepl("atomic", msg, fixed = TRUE)) {{
            .gamlss_safe_fallback_used <<- TRUE
            {fallback_lines}
        }} else {{
            stop(e)
        }}
    }})
    {df_call}
    """
    return r_code


def safe_predict_all(gamlss_obj, test_data, train_data, transform=True, verbose=False):
    """
    Drop-in replacement for `Gamlss.predict_all()`.

    Identical to the original for models where `predictAll()` succeeds
    (e.g. pb()-only models). For pvc()-fitted models, where the aggregate
    `predictAll()` call crashes with the `l$beta`/atomic-vector R error,
    transparently falls back to per-parameter `predict()` calls instead.

    Returns
    -------
    pandas.DataFrame with one `{param}_pred` column per model parameter
    (mu, sigma, nu, tau — whichever the model has), exactly as
    `Gamlss.predict_all()` would.
    """
    import io
    from contextlib import redirect_stdout, redirect_stderr

    type_val = "response" if transform else "link"
    train_data_name = f"{gamlss_obj.model_name}_traindata"
    test_data_name = f"{gamlss_obj.model_name}_newdata"

    x_vals = gamlss_obj.x_vals
    y_val = gamlss_obj.y_val
    columns = x_vals + [y_val]

    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_train_data = robjects.conversion.py2rpy(train_data.loc[:, columns])
        r_test_data = robjects.conversion.py2rpy(test_data.loc[:, x_vals])
        robjects.globalenv[train_data_name] = r_train_data
        robjects.globalenv[test_data_name] = r_test_data

        captured_output = io.StringIO()
        with redirect_stdout(captured_output), redirect_stderr(captured_output):
            available_params = robjects.r(f"{gamlss_obj.model_name}$parameters")
            param_names = list(available_params)
            link_funcs = []
            for param in param_names:
                link_func = robjects.r(f"{gamlss_obj.model_name}${param}.link")[0]
                link_funcs.append(link_func)

            r_code = _build_safe_predictall_rcode(
                gamlss_obj.model_name, test_data_name, train_data_name,
                type_val, param_names
            )

            predictions = robjects.r(r_code)

            fallback_used = bool(robjects.r(".gamlss_safe_fallback_used")[0])

        if verbose:
            print("Model summary:")
            summary = robjects.r(f"capture.output(summary({gamlss_obj.model_name}))")
            for line in summary:
                print(line)

            print("\nLink functions:")
            for param, link_func in zip(param_names, link_funcs):
                print(f"{param}_link: {link_func}")

            print("\nTransformations applied:" if transform else "\nNo transformations applied.")

            if fallback_used:
                print("\n[gamlss_safe_predict] predictAll() crashed (pvc()-shaped model) — "
                      "used per-parameter predict() fallback instead.")


        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        robjects.r('if (exists(".gamlss_safe_fallback_used")) rm(.gamlss_safe_fallback_used)')
        robjects.r('if (exists("m_predicted")) rm(m_predicted)')
        for param in param_names:
            robjects.r(f'if (exists("{param}_pred")) rm({param}_pred)')

        return predictions


def safe_z_score(gamlss_obj, test_data, train_data, func_name='SHASH'):
    """Drop-in replacement for `Gamlss.z_score()`."""
    func_name_p = 'p' + func_name
    predictions = safe_predict_all(gamlss_obj, test_data, train_data, transform=True)
    param_names = predictions.columns

    train_data_name = f"{gamlss_obj.model_name}_traindata"
    test_data_name = f"{gamlss_obj.model_name}_newdata"

    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_train_data = robjects.conversion.py2rpy(train_data)
        r_test_data = robjects.conversion.py2rpy(test_data)
        robjects.globalenv[train_data_name] = r_train_data
        robjects.globalenv[test_data_name] = r_test_data

        for param in param_names:
            param_pred = predictions[param].values
            robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)

        param_names_clean = [name.replace('_pred', '') for name in param_names]
        param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

        r_code = f"""
        m_quantiles <- {func_name_p}({test_data_name}$y, {param_inputs})

        # Bound the quantiles to avoid infinite z-scores
        m_quantiles_bounded <- pmax(pmin(m_quantiles, 0.999999), 0.000001)

        z_scores <- qnorm(m_quantiles_bounded, mean = 0, sd = 1)
        z_scores
        """
        r_code = re.sub(r'\by\b', gamlss_obj.y_val, r_code)

        z_scores = robjects.r(r_code)

    robjects.r(f'rm({train_data_name})')
    robjects.r(f'rm({test_data_name})')
    for param in param_names:
        robjects.r(f'rm({param})')

    return np.array(z_scores)




def safe_evaluate(gamlss_obj, test_data, train_data, func_name='SHASH', handle_outliers=True, affected=None,
                   affected_col_name='affected'):
    """Drop-in replacement for `Gamlss.evaluate()`."""
    import os
    import io
    from contextlib import redirect_stdout, redirect_stderr

    filtered_test_data = gamlss_obj._filter_healthy_subjects(test_data, affected, affected_col_name)

    x_vals = gamlss_obj.x_vals
    y_val = gamlss_obj.y_val
    columns = x_vals + [y_val]

    predictions = safe_predict_all(gamlss_obj, filtered_test_data, train_data, transform=True)
    z_scores = safe_z_score(gamlss_obj, filtered_test_data, train_data, func_name)

    param_names = predictions.columns

    train_data_name = f"{gamlss_obj.model_name}_traindata"
    test_data_name = f"{gamlss_obj.model_name}_newdata"

    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_train_data = robjects.conversion.py2rpy(train_data.loc[:, columns])
        r_test_data = robjects.conversion.py2rpy(filtered_test_data.loc[:, columns])
        robjects.globalenv[train_data_name] = r_train_data
        robjects.globalenv[test_data_name] = r_test_data
        robjects.globalenv['z_scores'] = robjects.FloatVector(z_scores)

        for param in param_names:
            param_pred = predictions[param].values
            robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)

        param_names_clean = [name.replace('_pred', '') for name in param_names]
        param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

        n_samples = len(z_scores)

        captured_output = io.StringIO()
        with redirect_stdout(captured_output), redirect_stderr(captured_output):
            r_code = f"""
            library(gamlss.dist)

            # 1. Z-scores statistics (already calculated)
            z_mean <- mean(z_scores)
            z_sd <- sd(z_scores)

            # 2. Calculate logarithmic score using density function
            log_densities <- d{func_name}({test_data_name}${gamlss_obj.y_val}, {param_inputs}, log=TRUE)

            # Apply censoring for extreme values if handle_outliers is True
            log_densities_final <- log_densities
            """

            if handle_outliers:
                r_code += """
                log_densities_final[abs(z_scores) > 2.326348] <- log(0.02)
                """

            r_code += f"""
            logscore <- mean(log_densities_final)

            # 3. Calculate skewness and kurtosis of z-scores (bias-corrected formulas)
            n <- length(z_scores)
            m1 <- mean(z_scores)
            m2 <- sum((z_scores - m1)^2)
            m3 <- sum((z_scores - m1)^3)
            m4 <- sum((z_scores - m1)^4)
            s1 <- sd(z_scores)

            # Bias-corrected skewness
            skewness <- n * m3 / ((n-1) * (n-2) * s1^3)

            # Bias-corrected excess kurtosis
            kurtosis <- (n * (n+1) * m4 - 3 * m2^2 * (n-1)) / ((n-1) * (n-2) * (n-3) * s1^4)

            # 4. Adaptive normality test based on sample size
            if (n <= 5000) {{
                normality_stat <- shapiro.test(z_scores)$statistic
            }} else {{
                if (!require(nortest, quietly=TRUE)) {{
                    install.packages("nortest", quiet=TRUE)
                    library(nortest, quietly=TRUE)
                }}
                normality_stat <- ad.test(z_scores)$statistic
            }}

            # Create results data frame
            results <- data.frame(
                Metric = c("Z_Scores_Mean", "Z_Scores_SD", "Logarithmic_Score", "Skewness", "Kurtosis", "Normality_Test_Statistic"),
                Value = c(z_mean, z_sd, logscore, skewness, kurtosis, as.numeric(normality_stat))
            )
            results
            """

            r_code = re.sub(r'\by\b', gamlss_obj.y_val, r_code)

            results_r = robjects.r(r_code)

    with localconverter(robjects.default_converter + pandas2ri.converter):
        results_df = robjects.conversion.rpy2py(results_r)

    robjects.r(f'rm({train_data_name})')
    robjects.r(f'rm({test_data_name})')
    robjects.r('rm(z_scores)')
    for param in param_names:
        robjects.r(f'rm({param})')

    return results_df


def safe_evaluate_ml(gamlss_obj, test_data, train_data, transform=True, verbose=False, affected=None,
                      affected_col_name='affected'):
    """Drop-in replacement for `Gamlss.evaluate_ml()`."""

    filtered_test_data = gamlss_obj._filter_healthy_subjects(test_data, affected, affected_col_name)

    predictions = safe_predict_all(gamlss_obj, filtered_test_data, train_data, transform=transform, verbose=verbose)

    if 'mu_pred' in predictions.columns:
        y_pred = predictions['mu_pred'].values
    elif 'mu' in predictions.columns:
        y_pred = predictions['mu'].values
    else:
        y_pred = predictions.iloc[:, 0].values
        if verbose:
            print(f"Warning: 'mu' parameter not found. Using {predictions.columns[0]} for predictions.")

    y_true = filtered_test_data[gamlss_obj.y_val].values

    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: observed values ({len(y_true)}) vs predicted values ({len(y_pred)})")

    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
        if verbose:
            print("Warning: All observed values are zero. MAPE cannot be calculated.")

    mean_error = np.mean(y_pred - y_true)

    results_df = pd.DataFrame({
        'Metric': ['MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error'],
        'Value': [mae, mse, rmse, r_squared, mape, mean_error]
    })

    if verbose:
        print("ML Evaluation Metrics:")
        print(f"MAE: {mae:.6f}")
        print(f"MSE: {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"R²: {r_squared:.6f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"Mean Error (Bias): {mean_error:.6f}")

    return results_df


def safe_evaluate_detailed(gamlss_obj, test_data, train_data, func_name='SHASH', handle_outliers=True,
                            transform=True, verbose=False, affected=None, affected_col_name='affected'):
    """Drop-in replacement for `Gamlss.evaluate_detailed()`."""
    if verbose:
        print("=" * 60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("=" * 60)

    try:
        if verbose:
            print("\n1. GAMLSS-SPECIFIC METRICS")
            print("-" * 30)

        gamlss_metrics = safe_evaluate(
            gamlss_obj,
            test_data=test_data,
            train_data=train_data,
            func_name=func_name,
            handle_outliers=handle_outliers,
            affected=affected,
            affected_col_name=affected_col_name,
        )

        if verbose:
            for _, row in gamlss_metrics.iterrows():
                print(f"{row['Metric']}: {row['Value']:.6f}")

    except Exception as e:
        if verbose:
            print(f"Error calculating GAMLSS metrics: {e}")
        gamlss_metrics = pd.DataFrame({
            'Metric': ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score',
                       'Skewness', 'Kurtosis', 'Normality_Test_Statistic'],
            'Value': [np.nan] * 6
        })

    try:
        if verbose:
            print("\n2. MACHINE LEARNING METRICS")
            print("-" * 30)

        ml_metrics = safe_evaluate_ml(
            gamlss_obj,
            test_data=test_data,
            train_data=train_data,
            transform=transform,
            verbose=verbose if verbose else False,
            affected=affected,
            affected_col_name=affected_col_name,
        )

    except Exception as e:
        if verbose:
            print(f"Error calculating ML metrics: {e}")
        ml_metrics = pd.DataFrame({
            'Metric': ['MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error'],
            'Value': [np.nan] * 6
        })

    try:
        if verbose:
            print("\n3. INFORMATION CRITERIA")
            print("-" * 30)

        import io
        from contextlib import redirect_stdout, redirect_stderr

        captured_output = io.StringIO()
        with redirect_stdout(captured_output), redirect_stderr(captured_output):
            aic = stats.AIC(robjects.r[gamlss_obj.model_name])[0]
            bic = stats.BIC(robjects.r[gamlss_obj.model_name])[0]

        info_criteria = pd.DataFrame({
            'Metric': ['AIC', 'BIC'],
            'Value': [aic, bic]
        })

        if verbose:
            print(f"AIC: {aic:.2f}")
            print(f"BIC: {bic:.2f}")

    except Exception as e:
        if verbose:
            print(f"Error calculating Information Criteria: {e}")
        info_criteria = pd.DataFrame({
            'Metric': ['AIC', 'BIC'],
            'Value': [np.nan, np.nan]
        })

    combined_results = pd.DataFrame({
        'Category': (
            ['GAMLSS'] * len(gamlss_metrics) +
            ['ML'] * len(ml_metrics) +
            ['Information_Criteria'] * len(info_criteria)
        ),
        'Metric': (
            gamlss_metrics['Metric'].tolist() +
            ml_metrics['Metric'].tolist() +
            info_criteria['Metric'].tolist()
        ),
        'Value': (
            gamlss_metrics['Value'].tolist() +
            ml_metrics['Value'].tolist() +
            info_criteria['Value'].tolist()
        )
    })

    if verbose:
        print("\n" + "=" * 60)
        print("SUMMARY BY CATEGORY")
        print("=" * 60)

        for category in ['GAMLSS', 'ML', 'Information_Criteria']:
            category_data = combined_results[combined_results['Category'] == category]
            print(f"\n{category.replace('_', ' ')} METRICS:")
            print("-" * 20)

            for _, row in category_data.iterrows():
                metric_name = row['Metric']
                value = row['Value']

                if pd.isna(value):
                    print(f"{metric_name}: N/A")
                elif metric_name == 'MAPE':
                    print(f"{metric_name}: {value:.2f}%")
                elif metric_name in ['AIC', 'BIC']:
                    print(f"{metric_name}: {value:.2f}")
                else:
                    print(f"{metric_name}: {value:.6f}")

        print("\n" + "=" * 60)

        print("\nINTERPRETATION GUIDANCE:")
        print("-" * 25)
        print("GAMLSS Metrics:")
        print("  • Z_Scores should have mean ≈ 0, SD ≈ 1")
        print("  • Skewness and Kurtosis should be close to 0")
        print("  • Higher Logarithmic_Score indicates better fit")
        print("  • Lower Normality_Test_Statistic suggests better normality")
        print("\nML Metrics:")
        print("  • Lower MAE, MSE, RMSE indicate better predictions")
        print("  • Higher R² (closer to 1) indicates better fit")
        print("  • Lower MAPE indicates better percentage accuracy")
        print("  • Mean_Error near 0 indicates unbiased predictions")
        print("\nInformation Criteria:")
        print("  • Lower AIC/BIC indicate better model selection")
        print("  • Use for comparing different models on same data")

    return combined_results
