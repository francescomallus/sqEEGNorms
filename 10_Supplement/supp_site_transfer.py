"""
Supplementary figure -- site transfer: calibration on the external site and number of calibration individuals
==============================================================================================================
  A,B  Held-out controls of the external site (TDBRAIN, 262 calibration individuals): mean z and SD of z per model, main held-out reference and external held-out controls
       (dashed: ideal values 0 and 1).
  C    Average z-score per person over the 11 features: main held-out reference and external held-out controls (density; curves, normal fits).
  D-G  Mean z, SD, skewness and excess kurtosis of the held-out external controls against the number of calibration individuals: scores of the main model without site adjustment,
       with the shrinkage offset of the location (1 parameter), of the location and scale (2), of the location, scale and skewness (3) and of all four parameters (4, main).
Line: median over the models of each model's median over the repeated calibration draws. Calibration individuals are drawn age-stratified from the external reference individuals; the held-out
controls are the remaining ones (draws and predictions of the main models in SiteTransfer/shrinkage_compare).
Inputs (--tdb: tdbrain_full_panel_zscores_*.csv; --zs: all_diags_zscores_allrows.csv)   Outputs (--out)  Figure_S_site_transfer.png (300 dpi)
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.lines import Line2D
for _p in (Path(__file__).resolve().parent / "fonts" / "Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists(): _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
T = ROOTDIR
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--fixed", default=T + "SiteTransfer/results/methods_comparison_fixed")
ap.add_argument("--zs", default=T + "8_Transdiagnostic_PostHoc_analyses/Diagnoses_stats_results/tables/all_diags_zscores_allrows.csv")
ap.add_argument("--tdb", default=T + "SiteTransfer/results/tdbrain")
ap.add_argument("--out", default=str(SUPP_DIR))
A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = "#3a3a3a"; EXT = "#E8890C"; NOS, FLAT, SH = "#6E6E6E", "#7B6BB0", "#2A8BBF"; MAINC = "#9AA3B2"
PER = ["paf", "delta_db", "theta_db", "alpha_db", "beta_db", "gamma_db", "theta_beta_ratio_log", "theta_alpha_ratio_log", "fast_slow_ratio_log", "oneoverf", "oneoverfintercept"]
def external_tables():
    """Per model, held-out controls of the external site scored with the penalized offsets: mean z and SD of z."""
    e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(A.tdb + "/tdbrain_full_panel_zscores_*.csv"))]).dropna(subset=["z_score"])
    ho = e[(~e.is_calibration.astype(bool)) & e.is_reference.astype(bool)]
    g = ho.groupby("feature").z_score
    return pd.DataFrame({"z_mean": g.mean(), "z_sd": g.std(ddof=1)})
tb = external_tables()
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(A.fixed + "/*_fixed_s*_stats.csv"))], ignore_index=True)   # D-G: fixed held-out set (methods_numpy_fixed.py)
d = d[d.method.isin(["none", "np_k1_offset", "np_k2_offset", "np_k3_offset", "np_k4_offset"])]
def per_person():
    zs = pd.read_csv(A.zs, usecols=["subject", "diagnosis", "feature", "region", "z"]); zs["feature"] = zs.feature.str.lower()
    ref = zs[(zs.diagnosis == "reference") & zs.feature.isin(PER)].groupby(["subject", "feature"], as_index=False).z.mean()
    main = ref.pivot_table(index="subject", columns="feature", values="z")[PER].dropna().mean(axis=1).values
    e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(A.tdb + "/tdbrain_full_panel_zscores_*.csv"))]).dropna(subset=["z_score"])
    e["feat"] = e.feature_type.str.lower(); eh = e[(~e.is_calibration.astype(bool)) & e.is_reference.astype(bool)]
    ext = eh.groupby(["subject", "feat"], as_index=False)["z_score"].mean().pivot_table(index="subject", columns="feat", values="z_score")[PER].dropna().mean(axis=1).values
    return main, ext
def main_models():
    zs = pd.read_csv(A.zs, usecols=["diagnosis", "feature", "region", "z"]); zs["feature"] = zs.feature.str.lower()
    r = zs[(zs.diagnosis == "reference") & zs.feature.isin(PER)].dropna(subset=["z"]).copy(); r["model"] = (r.region + "_" + r.feature).str.lower()
    g = r.groupby("model").z
    return pd.DataFrame({"z_mean": g.mean(), "z_sd": g.std(ddof=1)})
PP_MAIN, PP_EXT = per_person()
MM = main_models()
FW, FH = 16.0, 13.6
fig = plt.figure(figsize=(FW, FH))
def rect(x, top, w, h): return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]
def despine(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=12.5, colors=S, length=3)
def header(x, top, letter, title):
    fig.text((x - 0.95) / FW, 1 - top / FH, letter, fontsize=18, color=S, va="top")
    fig.text(x / FW, 1 - (top + 0.02) / FH, title, fontsize=14, color=S, va="top")
IDEAL = Line2D([], [], color="#222", lw=1.1, ls=(0, (4, 3)))
XS = [1.2, 6.0, 10.8]; PW, PH = 4.1, 3.0
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=MAINC, alpha=0.8), plt.Rectangle((0, 0), 1, 1, fc=EXT, alpha=0.8), IDEAL], ["Main held-out", "External", "Ideal"], loc="upper center", bbox_to_anchor=(0.5, 1 - 0.1 / FH), ncol=3, frameon=False, fontsize=12.5, columnspacing=2.5, handlelength=1.5)
for k, (col, ideal, ttl, xl) in enumerate([("z_mean", 0, "Mean z, per model", "Mean z"), ("z_sd", 1, "SD of z, per model", "SD of z")]):
    ax = fig.add_axes(rect(XS[k], 1.35, PW, PH))
    lo, hi = min(tb[col].min(), MM[col].min()), max(tb[col].max(), MM[col].max()); b = np.linspace(lo, hi, 25)
    ax.hist(MM[col], bins=b, color=MAINC, alpha=0.8, lw=0); ax.hist(tb[col], bins=b, color=EXT, alpha=0.7, lw=0)
    ax.axvline(ideal, color="#222", lw=1.1, ls=(0, (4, 3))); despine(ax)
    ax.set_xlabel(xl, fontsize=11.5, color=S); ax.set_ylabel("Models", fontsize=12.5, color=S)
    header(XS[k], 0.85, "AB"[k], ttl)
ax = fig.add_axes(rect(XS[2], 1.35, PW, PH)); bins = np.linspace(-1.6, 1.6, 33); xs = np.linspace(-1.6, 1.6, 300)
for v, c_ in ((PP_MAIN, MAINC), (PP_EXT, EXT)):
    ax.hist(v, bins=bins, density=True, color=c_, alpha=0.55, lw=0); mu, sd = stats.norm.fit(v); ax.plot(xs, stats.norm.pdf(xs, mu, sd), color=c_, lw=2.2)
ax.axvline(0, color="#222", lw=1.1, ls=(0, (4, 3))); ax.set_xlim(-1.6, 1.6); despine(ax)
ax.set_xlabel("Average z", fontsize=12.5, color=S); ax.set_ylabel("Density", fontsize=12.5, color=S); header(XS[2], 0.85, "C", "Average z, per person")
print("main held-out models: n=%d, median mean z %.3f, median SD %.3f" % (len(MM), MM.z_mean.median(), MM.z_sd.median()))
print("external held-out models: n=%d, median mean z %.3f, median SD %.3f" % (len(tb), tb.z_mean.median(), tb.z_sd.median()))
print("per-person average z (mean, SD, n): main %.3f %.3f %d | external %.3f %.3f %d" % (PP_MAIN.mean(), PP_MAIN.std(ddof=1), len(PP_MAIN), PP_EXT.mean(), PP_EXT.std(ddof=1), len(PP_EXT)))
CURVES = [("none", NOS, "-", "Without site adjustment"), ("np_k1_offset", "#E8890C", "-", "1 parameter (location)"), ("np_k2_offset", "#4C9A9A", "-", "2 parameters (+ scale)"),
          ("np_k3_offset", "#9CC24A", "-", "3 parameters (+ skewness)"), ("np_k4_offset", SH, "-", "4 parameters (+ tails), main")]
fig.legend([Line2D([], [], color=c, ls=ls, marker="o", ms=5, lw=1.8) for _, c, ls, _ in CURVES] + [IDEAL], [l for *_, l in CURVES] + ["Ideal"], loc="upper center", bbox_to_anchor=(0.5, 1 - 5.35 / FH), ncol=6, frameon=False, fontsize=12.5, columnspacing=2.5, handlelength=2.2)
XS2 = [1.3, 9.2]; PW2, PH2 = 6.0, 2.7
panels = [("z_mean", "Mean z of the held-out reference", 0, "D", 0, "Mean z"), ("z_sd", "SD of z of the held-out reference", 1, "E", 0, "SD of z"),
          ("z_skew", "Skewness of the held-out reference", 0, "F", 1, "Skewness"), ("z_exkurt", "Excess kurtosis of the held-out reference", 0, "G", 1, "Excess kurtosis")]
TOPS = [5.95, 9.85]
for k, (col, title, ideal, letter, row, yl) in enumerate(panels):
    c = k % 2; ax = fig.add_axes(rect(XS2[c], TOPS[row] + 0.5, PW2, PH2))
    g = d.groupby(["method", "N", "split", "feature"])[col].median().reset_index()
    q = g.groupby(["method", "N", "split"])[col].median().groupby(["method", "N"]).mean()   # median over models in each fixed held-out split, then mean over the 10 splits
    for m, colr, ls, _ in CURVES:
        t = q.loc[m]; ax.plot(t.index.values, t.values, color=colr, ls=ls, marker="o", ms=5, lw=1.8, zorder=3)
    ax.axhline(ideal, color="#222", lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log"); ax.set_xticks([20, 50, 100, 262, 436]); ax.set_xticklabels(["20", "50", "100", "262", "436"]); ax.minorticks_off(); despine(ax)
    ax.set_xlabel("Calibration individuals", fontsize=12.5, color=S); ax.set_ylabel(yl, fontsize=12.5, color=S); header(XS2[c], TOPS[row], letter, title)
fig.savefig(OUT / "Figure_S_site_transfer.png", dpi=300, facecolor="white")
print("figure %.1f x %.1f in -> 180 x %.0f mm; models %d" % (FW, FH, 180 * FH / FW, d.feature.nunique()))
