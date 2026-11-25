"""Figure 2: lifespan trajectories of the spectral features and their robustness.

  a  Whole-brain centile trajectories of the 8 non-ratio features (female bands, male lines) with the two events of the
     Methods: developmental peak (diamond; first derivative, 3-35 y) and adulthood inflection (triangle; second
     derivative, 45-70 y).
  b  The 11 cortical regions (brain map and colour key).
  c  Robustness to the training split: whole-brain median trajectory of three features fitted in each of the random
     re-splits (coloured lines; re-split 2 is left out) and on all data (dashed).
  d  Agreement of the re-split fits for the location (mu), scale (sigma) and shape (nu) parameters, per feature
     (Lin's concordance correlation coefficient between re-split pairs, median over regions).
  e  Agreement of the fitted median trajectories between hemispheres (L-R, whole-hemisphere means over the lobes that have
     both sides) and between the sexes (F-M, whole brain), Lin's CCC over 1-78 y.

Layout is in inches from the top-left corner, in one block of settings.

Inputs
  --grid      model_grid.csv from 7_LifespanTrajectories_reference/export_model_grid.py (region, feature, sex [0 = female],
              eyes, age, centile_*)
  --folds     fold_curves.pkl from variants_and_tests/resplit_stability.py
  --foldccc   fold_concordance_summary_no_split2.csv from variants_and_tests/resplit_exclude.py
  --brain     BrainLobes_topography.png (the brain map of panel b, a drawing supplied with the figure)
Outputs (--out)  Figure_2.pdf, Figure_2.png (300 dpi), Figure_2_numbers.csv, trimmed with ../fig_trim.py
"""
from __future__ import annotations

import argparse
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.signal import find_peaks, savgol_filter

for _p in ("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

FEATURES = [("delta_dB", "δ (dB)", "δ", "#8CC9E8"), ("theta_dB", "θ (dB)", "θ", "#5AAED6"),
            ("alpha_dB", "α (dB)", "α", "#2A8BBF"), ("beta_dB", "β (dB)", "β", "#1558A0"),
            ("gamma_dB", "γ (dB)", "γ", "#0B2A66"), ("PAF", "PAF (Hz)", "PAF", "#9A6AF5"),
            ("oneoverf", "1/f slope", "1/fs", "#9CC24A"), ("oneoverfintercept", "1/f intercept", "1/fi", "#4F8A2B"),
            ("theta_beta_ratio_log", "log θ/β", "θ/β", "#FDAE6B"), ("theta_alpha_ratio_log", "log θ/α", "θ/α", "#EC5C13"),
            ("fast_slow_ratio_log", "log fast/slow", "f/s", "#B5470F")]
REGIONS = ["LeftFrontalLobe", "RightFrontalLobe", "MedianFrontalLobe", "LeftParietalLobe", "RightParietalLobe",
           "MedianParietalLobe", "LeftTemporalLobe", "RightTemporalLobe", "LeftOccipitalLobe",
           "RightOccipitalLobe", "MedianOccipitalLobe"]
REGION_KEY = ["L. F.", "R. F.", "M. F.", "L. P.", "R. P.", "M. P.", "L. T.", "R. T.", "L. O.", "R. O.", "M. O."]
CENT = ["centile_2.5", "centile_10", "centile_25", "centile_50", "centile_75", "centile_90", "centile_97.5"]
CMAP = LinearSegmentedColormap.from_list("fig2", ["#7A4FB5", "#3F7FBF", "#5AA9B8", "#A8D17A", "#EAF3C0"])
NORM = Normalize(0.5, 1.0)
PURPLE = "#6A4A98"


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class Config:
    grid: tuple
    folds: Path
    foldccc: Path
    brain: Path
    out: Path
    dpi: int = 300
    final_mm: float = 180.0

    # events (see Methods)
    dev_win: tuple = (3.0, 35.0)
    adult_win: tuple = (45.0, 70.0)
    edge_tol: float = 3.0
    lo: float = 0.20
    hi: float = 0.30
    hold: float = 2.0
    min_slope: float = 0.5
    sg_window: float = 6.0

    # page (inches)
    W: float = 19.0
    lm: float = 0.95                 # left edge of the plots
    rm: float = 0.10                 # right margin
    right_w: float = 4.05            # width of the right column (B, E, F)
    gap_cols: float = 0.30
    a_top: float = 1.45
    a_ph: float = 1.85
    a_gap_rows: float = 0.85
    a_gap_cols: float = 0.60
    band_top: float = 0.45
    band_h: float = 0.62
    row2_header: float = 6.80
    row2_top: float = 7.38
    c_h: float = 3.0
    page_h: float = 12.6
    cell: float = 0.38               # heatmap cell height
    # type (pt)
    fs_letter: float = 21.6
    fs_title: float = 18.8          # panel titles, 7.0 pt at 180 mm
    fs_axis: float = 17
    fs_title2: float = 17.5
    fs_tick: float = 15.6
    fs_legend: float = 15.4
    fs_cell: float = 15.4
    ink: str = "#3a3a3a"


# =============================================================================
# DATA
# =============================================================================
def load_grid(paths) -> pd.DataFrame:
    parts = []
    for p in map(Path, paths):
        d = pd.read_csv(p, usecols=lambda c: c in ("region", "feature", "sex", "eyes", "age") or c in CENT)
        if "sex" not in d.columns:
            d["sex"] = 0 if "female" in p.name else 1
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d[d["eyes"] == 0]
    d["model"] = d["region"] + "_" + d["feature"]
    d["sex"] = d["sex"].map({0: "F", 1: "M"})
    return d


def ccc(x, y):
    """Lin's concordance correlation coefficient, divisor n."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    return 2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2)


def deriv(age, y, cfg: Config):
    m = (age >= 3) & (age <= 78)
    a, v = age[m], y[m]
    rng, dx = np.ptp(v), np.median(np.diff(a))
    n = int(round(cfg.sg_window / dx)); n += 1 - n % 2
    return (a, v, savgol_filter(v, n, 3, deriv=1, delta=dx) / rng * 100,
            savgol_filter(v, n, 3, deriv=2, delta=dx) / rng * 100)


def events(age, y, cfg: Config):
    """Plateau onset (first derivative, development window) and flexion (second derivative, adulthood window)."""
    a, v, s1, s2 = deriv(age, y, cfg)
    S, C = np.abs(s1), np.abs(s2)
    idx = np.where((a >= cfg.dev_win[0]) & (a <= cfg.dev_win[1]))[0]
    ref, on = S[idx].max(), np.nan
    if ref >= cfg.min_slope:
        n = int(round(cfg.hold / np.median(np.diff(a))))
        for i in idx:
            if i + n < len(a) and S[i] < cfg.lo * ref and np.all(S[i:i + n] < cfg.hi * ref):
                on = a[i]
                break
    jdx = np.where((a >= cfg.adult_win[0] + cfg.edge_tol) & (a <= cfg.adult_win[1] - cfg.edge_tol))[0]
    p, _ = find_peaks(C[jdx], prominence=0.05 * C[jdx].max())
    fx = a[jdx][p[np.argmax(C[jdx][p])]] if len(p) else np.nan
    return on, fx, a, v


def region_colors():
    cm = plt.get_cmap("PuBu")
    return [to_hex(cm(v)) for v in np.linspace(0.35, 0.95, 11)]


# =============================================================================
# FIGURE
# =============================================================================
def build(cfg: Config) -> None:
    cfg.out.mkdir(parents=True, exist_ok=True)
    d = load_grid(cfg.grid)
    wb = d.groupby(["sex", "feature", "age"])[CENT].mean().reset_index()        # whole-brain mean of each centile
    age_all = np.sort(d["age"].unique())

    # ---------- numbers for the panels ----------
    fc = pickle.load(open(cfg.folds, "rb"))
    grid_a, curves = fc["age_grid"], fc["curves"]
    sc = pd.read_csv(cfg.foldccc)
    H = np.array([[sc[(sc["feature"].str.endswith("_" + f)) & (sc["item"] == it)]["median_ccc"].median()
                   for f, *_ in FEATURES] for it in ("mu", "sigma", "nu")])

    LR, FM = [], []
    for f, *_ in FEATURES:
        sub = d[(d["feature"] == f) & (d["age"] <= 78)]
        piv = {sx: sub[sub["sex"] == sx].pivot_table(index="age", columns="region", values="centile_50") for sx in "FM"}
        lobes = [l for l in ("Frontal", "Parietal", "Temporal", "Occipital")
                 if all(f"{s}{l}Lobe" in piv[sx].columns and piv[sx][f"{s}{l}Lobe"].notna().all() for sx in "FM" for s in ("Left", "Right"))]
        L = sum(piv[sx][[f"Left{l}Lobe" for l in lobes]].mean(axis=1) for sx in "FM") / 2
        R = sum(piv[sx][[f"Right{l}Lobe" for l in lobes]].mean(axis=1) for sx in "FM") / 2
        LR.append(ccc(L.values, R.values))
        FM.append(ccc(piv["F"].mean(axis=1).values, piv["M"].mean(axis=1).values))
    HF = np.array([LR, FM])
    nums = pd.DataFrame({"feature": [f for f, *_ in FEATURES], "fold_mu": H[0], "fold_sigma": H[1], "fold_nu": H[2],
                         "lr_ccc": LR, "fm_ccc": FM})
    nums.to_csv(cfg.out / "Figure_2_numbers.csv", index=False)
    print(nums.round(3).to_string(index=False))

    # ---------- layout (inches from the top-left corner; the grid settled with the figure's author) ----------
    W, FH = cfg.W, cfg.page_h
    ink = cfg.ink
    fig = plt.figure(figsize=(W, FH), facecolor="white")

    def rect(x, top, w, h):
        return [x / W, 1 - (top + h) / FH, w / W, h / FH]

    def header(x, top, letter, title):
        fig.text(x / W, 1 - top / FH, letter.lower(), fontsize=cfg.fs_letter, color=ink, va="top", ha="left", fontweight="bold")
        fig.text((x + 0.40) / W, 1 - (top + 0.015) / FH, title, fontsize=cfg.fs_title, color=ink, va="top", ha="left")

    def clean(ax):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=cfg.fs_tick, colors=ink, length=3)
        ax.tick_params(which="minor", length=2, colors=ink)

    X0, PW, PITCH = 0.95, 2.812, 3.4105                 # A columns
    XA1 = X0 + 3 * PITCH + PW                           # right edge of A and C
    RX = XA1 + 0.19
    RW = W * 0.99 - RX                                  # right column: B, D, E
    LZ = 0.58                                           # label zone left of the heatmaps
    LETX, LETX2 = 0.665, RX                             # letter columns
    BANDT, BANDH = 0.52, 0.62
    TA, PH, GAPR = 1.5, 2.2, 1.05
    xs = [X0 + i * PITCH for i in range(4)]

    # ---- row 1: A (legend + 2 x 4 panels) and B (regions) ----
    header(LETX, 0.12, "A", "Centiles shift with age in a feature-specific way")
    header(LETX2, 0.12, "B", "11 cortical regions")
    for k, (f, nm, short_, col) in enumerate(FEATURES[:8]):
        r_, c_ = divmod(k, 4)
        ax = fig.add_axes(rect(xs[c_], TA + r_ * (PH + GAPR), PW, PH))
        ax.axvspan(78, 90, color="#f0f0f0", lw=0, zorder=0)
        F = wb[(wb["feature"] == f) & (wb["sex"] == "F")].sort_values("age")
        M = wb[(wb["feature"] == f) & (wb["sex"] == "M")].sort_values("age")
        ax.fill_between(F["age"], F["centile_2.5"], F["centile_97.5"], color=col, alpha=.18, lw=0)
        ax.fill_between(F["age"], F["centile_10"], F["centile_90"], color=col, alpha=.28, lw=0)
        ax.fill_between(F["age"], F["centile_25"], F["centile_75"], color=col, alpha=.45, lw=0)
        ax.plot(F["age"], F["centile_50"], color="#222", lw=1.8)
        ax.plot(M["age"], M["centile_50"], color="#222", lw=1.6, ls="--")
        ax.plot(M["age"], M["centile_2.5"], color="#444", lw=1, ls=":")
        ax.plot(M["age"], M["centile_97.5"], color="#444", lw=1, ls=":")
        for sx, G, fill in (("F", F, "white"), ("M", M, "#555")):
            on, fx, a_, v_ = events(G["age"].values, G["centile_50"].values, cfg)
            if not np.isnan(on):
                ax.plot(on, np.interp(on, a_, v_), "D", ms=8, mfc=fill, mec="#222", mew=1.4, zorder=6)
            if not np.isnan(fx):
                ax.plot(fx, np.interp(fx, a_, v_), "^", ms=10, mfc=fill, mec=PURPLE, mew=1.7, zorder=6)
        ax.set_xlim(1, 90); ax.set_xticks(range(20, 81, 20)); ax.set_xticks(range(10, 91, 10), minor=True)
        ax.set_title(nm, fontsize=cfg.fs_title2, color=ink)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        clean(ax)
        if r_ == 1:
            ax.set_xlabel("Age (years)", fontsize=cfg.fs_axis, color=ink)

    # one legend band: A's three blocks centred over A, B's region key centred over the brain column
    axl = fig.add_axes(rect(0, BANDT, W, BANDH)); axl.set_xlim(0, W); axl.set_ylim(0, BANDH); axl.axis("off")
    fs = cfg.fs_legend; u = fs / 72; yc = BANDH / 2
    rend = fig.canvas.get_renderer()

    def tw(t):
        return t.get_window_extent(rend).width / fig.dpi

    def female(x):
        for col_, h_ in (("#d8e7f1", 2.3), ("#afcfe3", 1.5), ("#88b7d6", 0.7)):
            axl.add_patch(Rectangle((x, yc - h_ * u / 2), 2.8 * u, h_ * u, fc=col_, ec="none", zorder=1))
        axl.plot([x, x + 2.8 * u], [yc, yc], color="#222", lw=fs * .16, solid_capstyle="butt", zorder=3)
        t = axl.text(x + 3.3 * u, yc, "Female centiles: 50th, 25th to 75th,\n10th to 90th, 3rd to 97th", fontsize=fs, va="center", linespacing=1.15)
        return x + 3.3 * u + tw(t) - x

    def male(x):
        for dy, ls in ((0.8, ":"), (0, "--"), (-0.8, ":")):
            axl.plot([x, x + 2.8 * u], [yc + dy * u * .55] * 2, color="#333", lw=fs * .14, ls=ls, zorder=3)
        t = axl.text(x + 3.3 * u, yc, "Male centiles: 50th (dashed),\n3rd and 97th (dotted)", fontsize=fs, va="center", linespacing=1.15)
        return x + 3.3 * u + tw(t) - x

    def ev(x):
        for k_, (mk, ec, ms_) in enumerate((("D", "#222", fs * .55), ("^", PURPLE, fs * .66))):
            for j_, fc_ in enumerate(("white", "#555")):
                axl.plot([x + (0.5 + 1.25 * j_) * u], [yc + (0.62 - 1.24 * k_) * u], marker=mk, ms=ms_, mfc=fc_, mec=ec, mew=1.4, ls="", zorder=3)
        for j_, l_ in enumerate(("F", "M")):
            axl.text(x + (0.5 + 1.25 * j_) * u, yc + 1.85 * u, l_, fontsize=fs, ha="center", va="center", color="#555")
        t = axl.text(x + 3.2 * u, yc, "Developmental peak\nAdulthood inflection", fontsize=fs, va="center", linespacing=1.3)
        return x + 3.2 * u + tw(t) - x

    widths = [female(0), male(0), ev(0)]
    for art in list(axl.texts) + list(axl.lines) + list(axl.patches):
        art.remove()
    gap = 0.75                                          # blocks sit close together, the group is centred over A
    x = (X0 + XA1) / 2 - (sum(widths) + 2 * gap) / 2
    for fn, w_ in zip((female, male, ev), widths):
        fn(x); x += w_ + gap
    cols = region_colors()
    pitch_r, SW, SG = RW / 6, 0.2, 0.05
    for i, (c_, t_) in enumerate(zip(cols, REGION_KEY)):
        col_, row_ = i % 6, i // 6
        yy = BANDH * (0.74 - 0.48 * row_)
        tx = axl.text(0, yy, t_, fontsize=13.6, va="center", ha="left", color="black")
        x0g = RX + col_ * pitch_r + (pitch_r - (SW + SG + tw(tx))) / 2
        tx.set_x(x0g + SW + SG); axl.add_patch(Rectangle((x0g, yy - 0.085), SW, 0.17, fc=c_, ec="none"))
    br = mpimg.imread(cfg.brain)
    BHT = 4.29; BRW = BHT * br.shape[1] / br.shape[0]
    BTOP = (BANDT + BANDH + TA + 2 * PH + GAPR) / 2 - BHT / 2
    axb = fig.add_axes(rect(RX + (RW - BRW) / 2, BTOP, BRW, BHT)); axb.imshow(br); axb.axis("off")

    # ---- row 2: C, D, E share one top (D's heatmap) and one bottom (E's heatmap) ----
    H2, COLH, CELL = 7.75, 0.34, 0.41
    DT = H2 + 0.25 + 0.20 + COLH
    DB = DT + 3 * CELL; EHT = DB + 0.30; ET_ = EHT + 0.25 + 0.20; EB = ET_ + 2 * CELL
    header(LETX, H2, "C", "Location fits are stable across training folds")
    header(LETX2, H2, "D", "Fold agreement of every parameter")
    header(LETX2, EHT, "E", "Left–right and female–male agreement")
    wbm = {}
    for f in ("delta_dB", "PAF", "oneoverf"):
        names = [n for n in curves if n.endswith("_" + f)]
        wbm[f] = {k: np.mean([curves[n][k] for n in names], 0) for k in [f"fold{i}" for i in range(10) if i != 2] + ["full"]}
    EX = [("delta_dB", "δ (dB)", "#8CC9E8"), ("PAF", "PAF (Hz)", "#9A6AF5"), ("oneoverf", "1/f slope", "#9CC24A")]
    CG = 0.8; CW = (XA1 - X0 - 2 * CG) / 3
    for k, (f, nm, col) in enumerate(EX):
        ax = fig.add_axes(rect(X0 + k * (CW + CG), DT, CW, EB + 0.31 - DT))
        for i in [j for j in range(10) if j != 2]:
            ax.plot(grid_a, wbm[f][f"fold{i}"], color=col, lw=1.3, alpha=.55)
        ax.plot(grid_a, wbm[f]["full"], color="#1a1a1a", lw=2, ls="--")
        ax.axvspan(78, 90, color="#f0f0f0", lw=0, zorder=0); ax.set_xlim(1, 90)
        ax.set_title(nm, fontsize=cfg.fs_title2, color=ink)
        ax.yaxis.set_major_locator(MaxNLocator(3)); ax.set_xticks(range(20, 81, 20)); ax.set_xticks(range(10, 91, 10), minor=True); clean(ax)
        ax.set_xlabel("Age (years)", fontsize=cfg.fs_axis, color=ink)

    short = [f[2] for f in FEATURES]

    def cells(ax_, M, rows, top=False):
        ax_.imshow(M, cmap=CMAP, norm=NORM, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]; rgb = CMAP(NORM(v)); lum = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
                ax_.text(j, i, (f"{v:.2f}".lstrip("0") if v < .995 else "1"), ha="center", va="center", fontsize=13.8,
                         color="white" if lum < .55 else "#222")
        ax_.set_yticks(range(len(rows))); ax_.set_yticklabels(rows, fontsize=cfg.fs_tick, color=ink)
        ax_.set_xticks(range(M.shape[1]))
        ax_.set_xticklabels(short if top else [], fontsize=13.2, color=ink)
        if top:
            ax_.xaxis.tick_top()
        ax_.tick_params(length=0)
        for sp in ax_.spines.values():
            sp.set_visible(False)

    axd = fig.add_axes(rect(RX + LZ, DT, RW - LZ, 3 * CELL)); cells(axd, H, ["μ", "σ", "ν"], True)
    axe = fig.add_axes(rect(RX + LZ, ET_, RW - LZ, 2 * CELL)); cells(axe, HF, ["L–R", "F–M"], False)
    cb = fig.add_axes(rect(RX + LZ, EB + 0.20, RW - LZ - 0.12, 0.11))
    CB = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cb, orientation="horizontal")
    CB.outline.set_visible(False); cb.tick_params(labelsize=cfg.fs_tick, length=3)
    cb.set_xlabel("Lin's CCC", fontsize=cfg.fs_axis, color=ink, labelpad=3)

    pdf = cfg.out / "Figure_2.pdf"
    fig.savefig(pdf, facecolor="white")
    fig.savefig(cfg.out / "Figure_2.png", dpi=cfg.dpi, facecolor="white")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from fig_trim import trim_figure; trim_figure(cfg.out / "Figure_2")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", nargs="+", required=True)
    for k in ("folds", "foldccc", "brain"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "figures")
    a = p.parse_args()
    build(Config(grid=tuple(a.grid), folds=a.folds, foldccc=a.foldccc, brain=a.brain, out=a.out))


if __name__ == "__main__":
    main()
