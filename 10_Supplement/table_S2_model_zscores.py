"""Supplementary Table S2, section "Per-model z-score distribution": one row per feature-region model with the number of
recordings, mean, SD, skewness and excess kurtosis of the z-scores in the training reference (by construction close to 0, 1, 0, 0)
and in the held-out reference.
Input   5_Z_scores_calculation/results/zscore_calibration_summary.csv (written by Zscores_and_forwardplots.py)
Output  Table_S2_model_zscores.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import os
import numpy as np
import pandas as pd
ROOT = ROOTDIR
d = pd.read_csv(ROOT + "5_Z_scores_calculation/results/zscore_calibration_summary.csv")
assert len(d) == 121 and d.feature.is_unique, (len(d), d.feature.is_unique)
for p in ("train", "test"):
    n = d[p + "_n"].astype(float)
    d[p + "_z_sd"] = d[p + "_z_sd"] * np.sqrt(n / (n - 1))
    d[p + "_z_skew"] = d[p + "_z_skew"] * np.sqrt(n * (n - 1)) / (n - 2)
    d[p + "_z_kurt"] = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * d[p + "_z_kurt"] + 6)
out = d[["feature", "train_n", "train_z_mean", "train_z_sd", "train_z_skew", "train_z_kurt", "test_n", "test_z_mean", "test_z_sd", "test_z_skew", "test_z_kurt"]].copy()
out.columns = ["model", "n_training", "training_z_mean", "training_z_sd", "training_z_skewness", "training_z_excess_kurtosis",
               "n_heldout", "heldout_z_mean", "heldout_z_sd", "heldout_z_skewness", "heldout_z_excess_kurtosis"]
SUPP_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(SUPP_DIR / "Table_S2_model_zscores.csv", index=False)
print("models", len(out), "| median held-out z mean %.3f, SD %.3f | median training z mean %.3f, SD %.3f" % (out.heldout_z_mean.median(), out.heldout_z_sd.median(), out.training_z_mean.median(), out.training_z_sd.median()))
