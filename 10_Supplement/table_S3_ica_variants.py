"""Supplementary Table S3: (1) non-ICA against ICA preprocessing, one row per calibration metric (121 models each);
(2) and (3) training variants against the main models: eyes-closed-only models on the held-out reference and controls-only models on the held-out controls,
each against the main models scored on the same held-out portion (as in Supplementary Fig. S5): summary per metric and values per model.
Inputs  6_ModelsValidation/ica_comparison/ica_comparison_tests.csv; evaluation tables of the main, eyes-closed-only and controls-only model sets (as supp_variants.py)
Outputs Table_S3_ica.csv, Table_S3_variants_summary.csv, Table_S3_variants_per_model.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
R = ROOTDIR; O = str(SUPP_DIR) + "/"
a = pd.read_csv(R + "6_ModelsValidation/ica_comparison/ica_comparison_tests.csv"); assert (a.n == 121).all() and len(a) == 12
a = a.rename(columns={"mwu_p": "p", "practical": "mean_diff_over_threshold", "mwu_p_fdr": "p_FDR"})
a = a[["metric", "priority", "n", "noica_mean", "ica_mean", "mean_diff", "median_diff", "noica_sd", "ica_sd", "p", "effect", "mean_diff_over_threshold", "threshold", "p_FDR", "similar"]]
a.to_csv(O + "Table_S3_ica.csv", index=False); print("ICA tests:", len(a), "metrics | metrics with p_FDR < 0.05:", int((a.p_FDR < 0.05).sum()), "| similar:", int(a.similar.sum()))
def load(path):
    p = Path(path)
    x = pd.concat([pd.read_csv(f).assign(source_file=f.name) for f in sorted(p.glob("*_evaluation.csv"))], ignore_index=True) if p.is_dir() else pd.read_csv(p)
    col = "Value" if "Value" in x.columns else [c for c in x.columns if c not in ("Metric", "Category", "source_file")][0]
    x["feature"] = x.source_file.str.replace("_SHASH_evaluation.csv", "", regex=False).str.replace("_evaluation.csv", "", regex=False)
    return x.pivot_table(index="feature", columns="Metric", values=col)
V = R + "4_Training/models/VARIANTS_df654/"
SETS = {"eyes-closed-only models, held-out reference": (load(V + "ec/all_evaluations_aggregated.csv"), load(V + "production_ec_heldout/evaluation_results")),
        "controls-only models, held-out controls": (load(V + "controls_ctrlheldout/evaluation_results"), load(V + "production_ctrlheldout/evaluation_results"))}
M = [("Z_Scores_Mean", "z_mean"), ("Z_Scores_SD", "z_sd"), ("Skewness", "z_skewness"), ("Kurtosis", "z_excess_kurtosis"), ("RMSE", "rmse"), ("R_Squared", "r_squared")]
per, summ = [], []
for name, (var, main) in SETS.items():
    models = sorted(set(var.index) & set(main.index)); assert len(models) == 121, (name, len(models))
    for m in models:
        row = {"variant": name, "model": m}
        for k, lab in M: row[lab + "_variant"] = var.loc[m, k]; row[lab + "_main"] = main.loc[m, k]
        per.append(row)
    for k, lab in M:
        x, y = main.loc[models, k], var.loc[models, k]; summ.append({"variant": name, "metric": lab, "n_models": len(models), "pearson_r": float(np.corrcoef(x, y)[0, 1]), "median_main": float(x.median()), "median_variant": float(y.median())})
pd.DataFrame(per).to_csv(O + "Table_S3_variants_per_model.csv", index=False); s = pd.DataFrame(summ); s.to_csv(O + "Table_S3_variants_summary.csv", index=False)
print(s.round(3).to_string(index=False)); print("per-model rows:", len(per))
