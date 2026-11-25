"""Supplementary Table S4: lateralization and sex.
 (1) lateralization of the deviation scores by life stage (level offsets, shape statistics, cluster-permutation p; 7_LifespanTrajectories_reference/trajectory_stats/lateralization/lateralization_table.csv)
 (2) r_c between the left and right median trajectories per lobe and for the whole brain (mean of the four lobes; mean of females and males; eyes closed)   out_S6_S7/rc_eyes0.csv (kind lat), model grid
 (3) r_c between the female and male median trajectories per region and feature (eyes closed)                    out_S6_S7/rc_eyes0.csv (kind sex)
 (4) r_c between the female and male whole-brain median trajectories (mean of the 11 regional median trajectories), computed here from the model grid
     (concordance correlation coefficient of Lin over the ages of each life stage, as in Fig. 2e and Supplementary Figs. S12 and S13)
Outputs Table_S4_lateralization.csv, Table_S4_lat_rc.csv, Table_S4_sex_rc_region.csv, Table_S4_sex_rc_wholebrain.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import numpy as np, pandas as pd
R = ROOTDIR; O = str(SUPP_DIR) + "/"; G = O
FD = {"delta_dB": "δ [dB]", "theta_dB": "θ [dB]", "alpha_dB": "α [dB]", "beta_dB": "β [dB]", "gamma_dB": "γ [dB]", "PAF": "PAF", "oneoverf": "1/f Slope", "oneoverfintercept": "1/f Intercept",
      "theta_beta_ratio_log": "θ/β", "theta_alpha_ratio_log": "θ/α", "fast_slow_ratio_log": "Fast/Slow"}
ST = [("All", 1, 78), ("Childhood", 1, 12), ("Adolescence", 12, 20), ("Early adulthood", 20, 40), ("Middle adulthood", 40, 65), ("Old age", 65, 78)]
def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean(); return 2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2)
l = pd.read_csv(R + "7_LifespanTrajectories_reference/trajectory_stats/lateralization/lateralization_table.csv").rename(columns={"q_level": "p_FDR_level", "q_shape": "p_FDR_shape"})
l = l[["region_A", "region_B", "lobe", "lobe_disp", "pair", "hemisphere", "feature", "feature_disp", "life_stage", "n_subjects", "mean_difference_raw", "w_mean_offset", "p_level", "shape_stat", "p_shape", "p_cluster", "n_clusters", "cluster_windows", "p_FDR_level", "p_FDR_shape"]]
l.to_csv(O + "Table_S4_lateralization.csv", index=False); print("lateralization rows", len(l), "| level p_FDR<0.05:", int((l.p_FDR_level < 0.05).sum()), "| shape p_FDR<0.05:", int((l.p_FDR_shape < 0.05).sum()))
r = pd.read_csv(G + "rc_eyes0.csv"); order = {s[0]: i for i, s in enumerate(ST)}
def tab(kind, regcol):
    d = r[r.kind == kind].copy(); d["feature_disp"] = d.feature.map(FD); d["r_c"] = d.rc; d["o"] = d.stage.map(order); d["fo"] = d.feature.map({k: i for i, k in enumerate(FD)})
    d = d.sort_values([regcol, "fo", "o"]); return d
a = tab("lat", "lobe")[["feature", "feature_disp", "lobe", "stage", "r_c"]]; a.to_csv(O + "Table_S4_lat_rc.csv", index=False); print("lateralization r_c rows", len(a))
b = tab("sex", "region")[["feature", "feature_disp", "region", "stage", "r_c"]]; b.to_csv(O + "Table_S4_sex_rc_region.csv", index=False); print("sex r_c rows per region", len(b))
F = pd.read_csv(G + "model_grid_female.csv"); M = pd.read_csv(G + "model_grid_male.csv"); F = F[F.eyes == 0]; M = M[M.eyes == 0]
wf = F.groupby(["feature", "age"]).centile_50.mean(); wm = M.groupby(["feature", "age"]).centile_50.mean(); rows = []
assert F.groupby("feature").region.nunique().eq(11).all() and M.groupby("feature").region.nunique().eq(11).all()
lr = []
for f in FD:
    P = [g[g.feature == f].pivot_table(index="age", columns="region", values="centile_50") for g in (F, M)]
    L = sum(p[["Left" + l + "Lobe" for l in ("Frontal", "Parietal", "Temporal", "Occipital")]].mean(axis=1) for p in P) / 2
    Rt = sum(p[["Right" + l + "Lobe" for l in ("Frontal", "Parietal", "Temporal", "Occipital")]].mean(axis=1) for p in P) / 2
    for n, lo, hi in ST:
        i = L.index[(L.index >= lo) & (L.index <= hi)]; lr.append({"feature": f, "feature_disp": FD[f], "lobe": "WholeBrain", "stage": n, "r_c": ccc(L[i].values, Rt[i].values)})
a = pd.concat([a, pd.DataFrame(lr)], ignore_index=True); a.to_csv(O + "Table_S4_lat_rc.csv", index=False); print("lateralization r_c rows incl. whole brain", len(a))
for f in FD:
    for n, lo, hi in ST:
        x, y = wf.loc[f], wm.loc[f]; i = x.index[(x.index >= lo) & (x.index <= hi)]; rows.append({"feature": f, "feature_disp": FD[f], "stage": n, "r_c": ccc(x[i].values, y[i].values)})
w = pd.DataFrame(rows); w.to_csv(O + "Table_S4_sex_rc_wholebrain.csv", index=False); print("sex whole-brain r_c rows", len(w))
print("whole-brain F-M r_c, all ages:", sorted(round(v, 2) for v in w[w.stage == "All"].r_c), "| median %.2f" % w[w.stage == "All"].r_c.median())
print("L-R r_c (lobe level), all ages, median %.2f" % a[(a.stage == "All") & (a.lobe != "WholeBrain")].r_c.median())
