"""Supplementary Tables S1 (per-site calibration) and S2 (global calibration summary, TDBRAIN calibration per model, models with reduced degrees of freedom).
Inputs  5_Z_scores_calculation/results/site_bias_summary.csv, 6_ModelsValidation/evaluation/global_summary.csv,
        SiteTransfer/results/tdbrain/calibration_per_model.csv, 4_Training/models/PVC_formulaC/ladder_summary.csv
Outputs Table_S1_per_site_calibration.csv, Table_S2_global_calibration.csv, Table_S2_tdbrain_per_model.csv, Table_S2_reduced_df_models.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import os
import numpy as np, pandas as pd
R = ROOTDIR; O = str(SUPP_DIR) + "/"; os.makedirs(O, exist_ok=True)
s = pd.read_csv(R + "5_Z_scores_calculation/results/site_bias_summary.csv")
s["z_sd"] = s.z_sd * np.sqrt(s.n / (s.n - 1))   # site_bias_summary.csv stores the population SD (ddof 0); the table reports the sample SD (ddof 1), which matters for the sites with 5 to 14 held-out recordings
g = s.groupby("site")
t1 = pd.DataFrame({"n_models": g.feature.nunique(), "heldout_recordings_median": g.n.median(), "z_mean_median": g.z_mean.median(), "abs_z_mean_median": g.z_mean.apply(lambda x: x.abs().median()),
                   "z_sd_median": g.z_sd.median(), "z_sd_p5": g.z_sd.quantile(0.05), "z_sd_p95": g.z_sd.quantile(0.95)}).reset_index()
t1.to_csv(O + "Table_S1_per_site_calibration.csv", index=False)
print("per-site calibration: sites", len(t1), "| models per site", sorted(t1.n_models.unique()), "| median SD range %.2f to %.2f" % (t1.z_sd_median.min(), t1.z_sd_median.max()))
gs = pd.read_csv(R + "6_ModelsValidation/evaluation/global_summary.csv"); assert (gs.n_test == 121).all() and (gs.n_train == 121).all(); gs.to_csv(O + "Table_S2_global_calibration.csv", index=False); print("global summary rows", len(gs))
td = pd.read_csv(R + "SiteTransfer/results/tdbrain/calibration_per_model.csv"); assert len(td) == 121; td = td.rename(columns={"feature": "model", "z_mean": "z_mean", "z_sd": "z_sd"}); td.to_csv(O + "Table_S2_tdbrain_per_model.csv", index=False)
print("TDBRAIN per model rows", len(td), "| median z mean %.3f, SD %.3f" % (td.z_mean.median(), td.z_sd.median()))
l = pd.read_csv(R + "4_Training/models/PVC_formulaC/ladder_summary.csv"); r = l[l.df != "6,5,4"].copy(); assert len(l) == 121
r = pd.DataFrame({"model": r.feature, "smoothing_df_planned (location, scale, shape)": "6, 5, 4", "smoothing_df_used (location, scale, shape)": r.df.str.replace(",", ", "), "fit_attempts": r.attempts, "reason": "did not converge with the planned degrees of freedom"})
r.to_csv(O + "Table_S2_reduced_df_models.csv", index=False); print("reduced df models:", r.model.tolist())
