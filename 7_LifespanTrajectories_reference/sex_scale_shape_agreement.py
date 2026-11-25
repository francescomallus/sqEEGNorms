
"""Agreement between the female and male trajectories of the SCALE and SHAPE of every feature-region model (companion of the location agreement of Fig. 2e).
For every model (feature x region, eyes closed) and every age 1 to 78 years (rounded to integer ages) three curves are derived from the fitted centiles of model_grid.csv:
  spread       = 95th - 5th centile
  asymmetry    = (95th - 50th) / (50th - 5th)       (1 = symmetric, > 1 right-skewed)
  tail weight  = (97.5th - 2.5th) / (75th - 25th)   (2.91 for a normal distribution)
and Lin's concordance correlation coefficient r_c between the female and the male curve is computed per model and for the whole brain (mean of the 11 regional curves).
Usage: SQEEGNORMS_ROOT=/path/to/project python sex_scale_shape_agreement.py   (reads model_grid/model_grid.csv, or model_grid/model_grid_female.csv and model_grid_male.csv as shared)   Output: trajectory_stats_scale_shape/sex_scale_shape_rc.csv"""
import os
import numpy as np, pandas as pd
HERE = os.path.join(os.environ["SQEEGNORMS_ROOT"], "7_LifespanTrajectories_reference"); OUT = os.path.join(HERE, "trajectory_stats_scale_shape"); os.makedirs(OUT, exist_ok=True)
_cols = ["region", "feature", "sex", "eyes", "age", "centile_2.5", "centile_5", "centile_25", "centile_50", "centile_75", "centile_95", "centile_97.5"]
_one = os.path.join(HERE, "model_grid", "model_grid.csv")
if os.path.exists(_one):
    d = pd.read_csv(_one, usecols=_cols)
else:
    d = pd.concat([pd.read_csv(os.path.join(HERE, "model_grid", f"model_grid_{s}.csv"), usecols=lambda c: c in _cols).assign(sex=i)
                   for i, s in enumerate(("female", "male"))], ignore_index=True)
d = d[(d.eyes == 0) & (d.age >= 1) & (d.age <= 78)].copy(); d["a"] = d.age.round().astype(int)
d["spread"] = d.centile_95 - d.centile_5
d["asymmetry"] = (d.centile_95 - d.centile_50) / (d.centile_50 - d.centile_5)
d["tail_weight"] = (d["centile_97.5"] - d["centile_2.5"]) / (d.centile_75 - d.centile_25)
C = ["spread", "asymmetry", "tail_weight"]
g = d.groupby(["feature", "region", "sex", "a"])[C].mean().reset_index()
def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 2 * np.cov(x, y, ddof=0)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)
def rc_rows(h, feature, region):
    f = h[h.sex == 0].set_index("a"); m = h[h.sex == 1].set_index("a"); i = f.index.intersection(m.index)
    return dict(feature=feature, region=region, **{"rc_" + c: float(ccc(f[c][i].values, m[c][i].values)) for c in C})
rows = [rc_rows(h, f, r) for (f, r), h in g.groupby(["feature", "region"])]
wb = g.groupby(["feature", "sex", "a"])[C].mean().reset_index()
rows += [rc_rows(h, f, "Whole brain") for f, h in wb.groupby("feature")]
o = pd.DataFrame(rows).round(3); o.to_csv(os.path.join(OUT, "sex_scale_shape_rc.csv"), index=False)
print(o[o.region == "Whole brain"].to_string(index=False)); print("median over models: " + ", ".join("%s %.2f" % (c, o[o.region != "Whole brain"]["rc_" + c].median()) for c in C)); print("saved", OUT)
