"""
Supplementary figure -- developmental peak and adulthood inflection of the lifespan trajectories
===================================================================================================

Two events on the 50th centile of every feature-region model, one per age window; the windows do not overlap.

  Development, 3-35 y, first derivative:  DEVELOPMENTAL PEAK
      slope = Savitzky-Golay first derivative (6 y window, order 3) in % of the curve's range per year.
      Reference = the largest |slope| in the window (100%).  Onset = first age at which |slope| falls
      below 20% and then stays below 30% for 2 years (20/30% = hysteresis band, the epsilon tolerance).
      Curves whose reference slope is below 0.5 %/y have no developmental change and get no event.
  Adulthood, 45-70 y, second derivative:  ADULTHOOD INFLECTION
      curvature = Savitzky-Golay second derivative (same window) in % of range per year^2.
      Adulthood inflection = age of the strongest bend: the highest local maximum of |curvature| (prominence >= 5% of
      the window maximum) that lies at least 3 y inside the window edges (45+3 ... 70-3).

Reads   model_grid.csv from Export_ModelGrid.py (region, feature, sex [0 = female], eyes, age, centile_50), eyes closed.
        Local copies split by sex (model_grid_female.csv, model_grid_male.csv) are accepted too.
Writes  (--out)  events_per_model.csv, events_summary.csv, Figure_S_events.{pdf,png} (8 features, whole-brain median trajectories)

Requires numpy, pandas, scipy, matplotlib.
"""
from __future__ import annotations
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Rectangle
from scipy.signal import find_peaks, savgol_filter

for _p in (Path(__file__).resolve().parent / "fonts" / "Arial.ttf",       # shipped next to the script (compute nodes have no Arial)
           "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = Path(ROOTDIR)
EXCLUDED = set()
FEATURES = [("delta_dB", "δ (dB)", "#8CC9E8"), ("theta_dB", "θ (dB)", "#5AAED6"), ("alpha_dB", "α (dB)", "#2A8BBF"),
            ("beta_dB", "β (dB)", "#1558A0"), ("gamma_dB", "γ (dB)", "#0B2A66"), ("PAF", "PAF (Hz)", "#9A6AF5"),
            ("oneoverf", "1/f slope", "#9CC24A"), ("oneoverfintercept", "1/f intercept", "#4F8A2B"),
            ("theta_beta_ratio_log", "log θ/β", "#FDAE6B"), ("theta_alpha_ratio_log", "log θ/α", "#EC5C13"),
            ("fast_slow_ratio_log", "log fast/slow", "#B5470F")]


@dataclass
class Config:
    grid: tuple = (ROOT / "7_LifespanTrajectories_reference/model_grid/model_grid.csv",)
    out: Path = SUPP_DIR
    dev_win: tuple = (3.0, 35.0)
    adult_win: tuple = (45.0, 70.0)
    edge_tol: float = 3.0            # the inflection must lie this far inside the adult window
    lo: float = 0.20                 # hysteresis band (fractions of the window maximum)
    hi: float = 0.30
    hold: float = 2.0                # years the slope must stay below `hi`
    min_slope: float = 0.5           # %range/y; below this the curve has no developmental change
    sg_window: float = 6.0           # years
    width: float = 16.0
    ink: str = "#3a3a3a"
    final_mm: float = 180.0
    dpi: int = 300


# =============================================================================
# EVENTS
# =============================================================================
def derivs(age, y, cfg: Config):
    m = (age >= 3) & (age <= 78)
    a, v = age[m], y[m]
    rng = np.ptp(v)
    dx = np.median(np.diff(a))
    n = int(round(cfg.sg_window / dx)); n += 1 - n % 2
    s1 = savgol_filter(v, n, 3, deriv=1, delta=dx) / rng * 100
    s2 = savgol_filter(v, n, 3, deriv=2, delta=dx) / rng * 100
    return a, v, s1, s2


def plateau_onset(a, s1, cfg: Config):
    """First age in the development window with |slope| < lo*max that then stays < hi*max for `hold` years."""
    S = np.abs(s1)
    idx = np.where((a >= cfg.dev_win[0]) & (a <= cfg.dev_win[1]))[0]
    ref = S[idx].max()
    if ref < cfg.min_slope:
        return np.nan, ref
    n = int(round(cfg.hold / np.median(np.diff(a))))
    for i in idx:
        if i + n < len(a) and S[i] < cfg.lo * ref and np.all(S[i:i + n] < cfg.hi * ref):
            return a[i], ref
    return np.nan, ref


def flexion(a, s2, cfg: Config):
    """Age of the strongest bend (local maximum of |curvature|) inside the adult window, edge_tol from its edges."""
    C = np.abs(s2)
    idx = np.where((a >= cfg.adult_win[0] + cfg.edge_tol) & (a <= cfg.adult_win[1] - cfg.edge_tol))[0]
    p, _ = find_peaks(C[idx], prominence=0.05 * C[idx].max())
    return a[idx][p[np.argmax(C[idx][p])]] if len(p) else np.nan


def events(age, y, cfg: Config):
    a, v, s1, s2 = derivs(age, y, cfg)
    on, ref = plateau_onset(a, s1, cfg)
    return on, flexion(a, s2, cfg), (a, v, s1, s2, ref)


# =============================================================================
# DATA
# =============================================================================
def load_grid(paths) -> pd.DataFrame:
    parts = []
    for p in map(Path, paths):
        d = pd.read_csv(p, usecols=lambda c: c in ("region", "feature", "sex", "eyes", "age", "centile_50"))
        if "sex" not in d.columns:
            d["sex"] = 0 if "female" in p.name else 1
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d[d["eyes"] == 0]
    d["model"] = d["region"] + "_" + d["feature"]
    d = d[~d["model"].isin(EXCLUDED)]
    d["sex"] = d["sex"].map({0: "F", 1: "M"})
    return d


def per_model(d: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for (sx, region, feat), g in d.groupby(["sex", "region", "feature"]):
        g = g.sort_values("age")
        on, fx, _ = events(g["age"].values, g["centile_50"].values, cfg)
        rows.append((sx, region, feat, on, fx))
    return pd.DataFrame(rows, columns=["sex", "region", "feature", "developmental_peak", "adulthood_inflection"])


# =============================================================================
# FIGURE
# =============================================================================
def build(cfg: Config) -> None:
    cfg.out.mkdir(parents=True, exist_ok=True)
    d = load_grid(cfg.grid)
    R = per_model(d, cfg)
    R.to_csv(cfg.out / "events_per_model.csv", index=False)
    summ = (R.melt(id_vars=["sex", "region", "feature"], var_name="event", value_name="age")
              .groupby(["event", "feature", "sex"])["age"]
              .agg(n_found=lambda x: int(x.notna().sum()), n_models="size", mean="mean", sd="std",
                   median="median", min="min", max="max").round(2).reset_index())
    summ.to_csv(cfg.out / "events_summary.csv", index=False)
    pooled = R.melt(id_vars=["sex"], value_vars=["developmental_peak", "adulthood_inflection"], var_name="event", value_name="age")
    print(pooled.groupby(["event", "sex"])["age"].agg(["count", "mean", "std", "min", "max"]).round(1).to_string())

    ink = cfg.ink
    W = cfg.width
    TOP, GH, GY, GX = 0.6, 3.0, 0.8, 0.62
    FH = TOP + 2 * GH + GY + 1.45
    fig = plt.figure(figsize=(W, FH), facecolor="white")

    def rect(x, top, w, h):
        return [x / W, 1 - (top + h) / FH, w / W, h / FH]

    DEV_C, AD_C, PURPLE = "#fbe9d0", "#e3edf7", "#6A4A98"
    wb = d.groupby(["sex", "feature", "age"])["centile_50"].mean().reset_index()
    gw = (W - 0.95 - 0.15 - 3 * GX) / 4
    for k, (f, nm, col) in enumerate(FEATURES[:8]):
        r_, c_ = divmod(k, 4)
        ax = fig.add_axes(rect(0.95 + c_ * (gw + GX), TOP + r_ * (GH + GY), gw, GH))
        ax.axvspan(*cfg.dev_win, color=DEV_C, lw=0, zorder=0)
        ax.axvspan(*cfg.adult_win, color=AD_C, lw=0, zorder=0)
        for sx, ls, fc in (("F", ":", "white"), ("M", "-", "#555")):
            g = wb[(wb["feature"] == f) & (wb["sex"] == sx)].sort_values("age")
            o, x_, (a_, v_, *_r) = events(g["age"].values, g["centile_50"].values, cfg)
            ax.plot(a_, v_, color=col, lw=2.4, ls=ls)
            if not np.isnan(o):
                ax.plot(o, np.interp(o, a_, v_), "D", ms=9, mfc=fc, mec="#222", mew=1.5, zorder=5)
            if not np.isnan(x_):
                ax.plot(x_, np.interp(x_, a_, v_), "^", ms=11, mfc=fc, mec=PURPLE, mew=1.8, zorder=5)
        ax.set_title(nm, fontsize=14, color=ink)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=13, colors=ink, length=3)
        ax.set_xlim(0, 80)
        if r_ == 1:
            ax.set_xlabel("Age (years)", fontsize=14, color=ink)
    DK, TK = dict(marker="D", ms=8, mec="#222", mew=1.4), dict(marker="^", ms=9, mec=PURPLE, mew=1.6)
    peak = Line2D([], [], ls="", mfc="#999", **DK); infl = Line2D([], [], ls="", mfc="#999", **TK)
    fem = (Line2D([], [], color="#555", lw=2.2, ls=":"), Line2D([], [], ls="", mfc="white", **DK), Line2D([], [], ls="", mfc="white", **TK))
    mal = (Line2D([], [], color="#555", lw=2.2), Line2D([], [], ls="", mfc="#555", **DK), Line2D([], [], ls="", mfc="#555", **TK))
    keys = [Rectangle((0, 0), 1, 1, fc=DEV_C), Rectangle((0, 0), 1, 1, fc=AD_C), peak, infl, fem, mal]
    labels = [f"Development window ({cfg.dev_win[0]:.0f}-{cfg.dev_win[1]:.0f} y)",
              f"Adulthood window ({cfg.adult_win[0]:.0f}-{cfg.adult_win[1]:.0f} y)",
              "Developmental peak (diamond)", "Adulthood inflection (triangle)", "Female (dotted line, open symbols)", "Male (solid line, filled symbols)"]
    fig.legend(keys, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - (TOP + 2 * GH + GY + 0.62) / FH),
               ncol=3, frameon=False, fontsize=12.5, columnspacing=1.6, handletextpad=0.5, handlelength=3.4,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})

    fig.savefig(cfg.out / "Figure_S_events.pdf", facecolor="white")
    fig.savefig(cfg.out / "Figure_S_events.png", dpi=cfg.dpi, facecolor="white")
    # type-size check at the printed width (Nature: 5-7 pt; panel letters 8 pt)
    k = cfg.final_mm / 25.4 / W
    sizes = sorted({round(t.get_fontsize() * 72 / 72 * (cfg.final_mm / 25.4 / W), 1) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()})
    print(f"text sizes at {cfg.final_mm:.0f} mm width (pt): {sizes}; figure {W:.0f} x {FH:.1f} in -> {cfg.final_mm:.0f} x {FH * k * 25.4:.0f} mm")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    p.add_argument("--grid", nargs="+", default=[str(x) for x in d.grid])
    p.add_argument("--out", type=Path, default=d.out)
    a = p.parse_args()
    build(Config(grid=tuple(a.grid), out=a.out))


if __name__ == "__main__":
    main()
