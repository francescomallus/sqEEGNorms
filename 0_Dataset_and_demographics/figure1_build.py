"""Figure 1: study design and reference cohorts.

  a  Pipeline schematic with the site-transfer step      -> vector, from Figure1A.svg
  b  Training sample: age and sex by site (pyramid)      -> data
  c  Individuals by diagnosis: training, test, external  -> data

The schematic sets the width of the figure (full width, centred). Panels b and c are drawn by matplotlib inside that width;
the schematic is placed as vector (SVG -> PDF -> PyMuPDF `show_pdf_page`), so nothing is rasterised until the final PNG.

Inputs
  --train / --test   cleaned train and test tables (train_models.py)
  --ext              TDBRAIN panel z-score table (any one lobe file from SiteTransfer/tdbrain_panel.py: only subject, age,
                     sex, affected, is_reference, is_calibration are read)
  --svg              Figure1A.svg, the schematic of panel a (text in Arial); Figure1A.pdf next to it is (re)built from it
                     with headless Chrome when missing or older

Outputs (--out)  Figure_1.pdf, Figure_1.png (300 dpi), trimmed with ../fig_trim.py

Requires: numpy, pandas, scipy, matplotlib, pymupdf (import fitz); Chrome only to refresh the PDF.
"""
from __future__ import annotations

import argparse
import re
import shutil
import string
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d

from matplotlib import font_manager as _fm
for _p in ("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
    if Path(_p).exists():
        _fm.fontManager.addfont(str(_p))                                          # matplotlib does not scan these dirs by default
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})      # embedded TrueType (Nature: type 42, text not outlined)


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class Config:
    train_csv: Path
    test_csv: Path
    ext_csv: Path
    svg: Path
    out: Path
    dpi: int = 300
    final_mm: float = 180.0        # width at which Nature prints the figure (text must be 5-7 pt there)

    # ---- page layout (inches, measured from the top-left corner) ----
    width: float = 16.0
    margin_pt: float = 1.0         # white margin left and right of the figure (A and the headers sit inside it)
    a_top: float = 0.45            # top of the A strip (header sits above it)
    gap_a_bc: float = 1.03         # bottom of A -> top of the B/C cells (headers sit in this gap)
    bc_height: float = 4.85        # height of the B/C cells
    bottom_margin: float = 0.32
    bc_left: float = 0.06          # B/C cells span these fractions of the width
    bc_right: float = 0.978
    header_bc_above_cell: float = 0.60   # B/C header: distance between header bottom and cell top

    # ---- type (pt) ----
    fs_letter: int = 18            # 8 pt at 180 mm (Nature panel-label size)
    fs_title: float = 15.8           # 7.0 pt at 180 mm: the largest text Nature allows
    fs_section: float = 15.8
    fs_axis: int = 15
    fs_tick: int = 13
    fs_mf: int = 15
    fs_donut: int = 15
    fs_legend: int = 13
    ink: str = "#3a3a3a"

    # ---- pyramid ----
    age_min: int = 0
    age_max: int = 85
    age_bin: float = 1.0
    age_smooth: float = 1.0
    alpha: float = 0.92
    eo_hatch: str = "...."
    site_cmap: Tuple[str, float, float] = ("PuBu", 0.30, 0.95)
    min_site_n: int = 10

    # ---- colours ----
    ext_color: str = "#E8890C"                       # external site (outline in B, ring in C)
    ext_ring: Tuple[str, ...] = ("#6B3200", "#E8890C", "#BF4A26")   # calibration, held-out reference, ADHD
    diag_color: Dict[str, str] = field(default_factory=lambda: {
        "control": "#D5D8DE", "no_diagnosis": "#9AA3B2", "adhd": "#D9776A", "asd": "#EBB1A6",
        "alzheimer": "#4C9A9A", "frontotemporaldementia": "#9CCBC8",
        "anxiety": "#7B6BB0", "ptsd": "#B9AFD9"})
    diag_name: Dict[str, str] = field(default_factory=lambda: {
        "control": "Control", "no_diagnosis": "No Diagnosis", "adhd": "ADHD", "asd": "ASD",
        "alzheimer": "Alzheimer's", "frontotemporaldementia": "FTD",
        "anxiety": "Anxiety", "ptsd": "PTSD"})
    diag_order: Tuple[str, ...] = ("control", "no_diagnosis", "adhd", "asd", "alzheimer",
                                   "frontotemporaldementia", "anxiety", "ptsd")
    shared: Tuple[str, ...] = ("control", "no_diagnosis")   # legend shows "(train; test)"


# =============================================================================
# DATA
# =============================================================================
def load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "affected" in df.columns and "diagnosis" not in df.columns:
        df = df.rename(columns={"affected": "diagnosis"})
    df["sex"] = df["sex"].astype(str).str.lower().map(
        {"0": "f", "1": "m", "2": "f", "0.0": "f", "1.0": "m", "m": "m", "f": "f",
         "male": "m", "female": "f"})
    df = df[df["sex"].isin(["f", "m"])]
    df["eyes"] = df["eyes"].astype(str).str.lower().str.strip().replace({"0": "ec", "1": "eo"})
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["age"]).query("1 <= age <= 100")
    df["site"] = df["site"].astype(str).str.strip()
    df["diagnosis"] = df["diagnosis"].astype(str).str.strip().str.lower()
    return df


def individuals(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates("subject", keep="first")


def load_external(path: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """TDBRAIN individuals used in the paper: calibration controls, held-out reference
    (controls and undiagnosed, never used for calibration) and ADHD."""
    d = pd.read_csv(path, usecols=["subject", "age", "sex", "affected", "is_reference",
                                   "is_calibration"]).drop_duplicates("subject")
    d["sex"] = d["sex"].map({0: "f", 1: "m"})
    cal = d["is_calibration"].astype(bool)
    ref = d["is_reference"].astype(bool) & ~cal
    adhd = d["affected"].eq("adhd")
    d = d[cal | ref | adhd]
    counts = {"Calibration": int(cal.sum()), "Held-Out Reference": int(ref.sum()),
              "ADHD": int(adhd.sum())}
    return d, counts


def site_letters(pooled: pd.DataFrame, min_n: int) -> Tuple[Dict[str, str], pd.DataFrame]:
    """Site A, B, ... by descending number of individuals (train and test pooled)."""
    counts = individuals(pooled)["site"].value_counts()
    counts = counts[counts >= min_n]
    mapping = {s: f"Site {string.ascii_uppercase[i]}" for i, s in enumerate(counts.index)}
    table = pd.DataFrame({"Site Letter": list(mapping.values()), "Real Name": list(mapping.keys()),
                          "Individuals": counts.values})
    return mapping, table


# =============================================================================
# PANEL B -- population pyramid
# =============================================================================
def panel_b(train: pd.DataFrame, letters: Dict[str, str], ext: pd.DataFrame, n_ext: int,
            cfg: Config, ax: plt.Axes, ax_leg: plt.Axes) -> None:
    df = train[train["site"].isin(letters)].copy()
    df["letter"] = df["site"].map(letters)
    subj = individuals(df)
    n_f, n_m = int((subj["sex"] == "f").sum()), int((subj["sex"] == "m").sum())
    n_ec = df.loc[df["eyes"] == "ec", "subject"].nunique()
    n_eo = df.loc[df["eyes"] == "eo", "subject"].nunique()
    layer = df.drop_duplicates(["subject", "eyes"])

    names = sorted(set(letters.values()), key=lambda s: s.split()[-1])
    name, lo, hi = cfg.site_cmap
    cmap = LinearSegmentedColormap.from_list("sites", plt.colormaps[name](np.linspace(lo, hi, 256)))
    colors = {s: cmap(i / max(len(names) - 1, 1)) for i, s in enumerate(names)}

    bins = np.arange(cfg.age_min, cfg.age_max + cfg.age_bin, cfg.age_bin)
    ages = (bins[:-1] + bins[1:]) / 2

    def stack(eye: str, sex: str) -> np.ndarray:
        out = []
        sub = layer[(layer["eyes"] == eye) & (layer["sex"] == sex)]
        for s in names:
            c, _ = np.histogram(sub.loc[sub["letter"] == s, "age"], bins=bins)
            out.append(gaussian_filter1d(c.astype(float), cfg.age_smooth) if cfg.age_smooth > 0 else c)
        return np.array(out)

    ec = {"f": np.cumsum(stack("ec", "f"), 0), "m": np.cumsum(stack("ec", "m"), 0)}
    eo = {"f": stack("eo", "f"), "m": stack("eo", "m")}

    prev = {"f": np.zeros_like(ages), "m": np.zeros_like(ages)}
    for i, s in enumerate(names):                      # eyes closed: solid, females left, males right
        ax.fill_betweenx(ages, -prev["f"], -ec["f"][i], color=colors[s], alpha=cfg.alpha, lw=0, step="mid")
        ax.fill_betweenx(ages, prev["m"], ec["m"][i], color=colors[s], alpha=cfg.alpha, lw=0, step="mid")
        prev = {"f": ec["f"][i], "m": ec["m"][i]}
    run = {k: v.copy() for k, v in prev.items()}
    for i, s in enumerate(names):                      # eyes open: dotted, stacked on top
        nf, nm = run["f"] + eo["f"][i], run["m"] + eo["m"][i]
        for lo_, hi_, sg in ((run["f"], nf, -1), (run["m"], nm, 1)):
            ax.fill_betweenx(ages, sg * lo_, sg * hi_, facecolor=colors[s], alpha=cfg.alpha,
                             edgecolor="white", lw=0, hatch=cfg.eo_hatch, step="mid")
        run = {"f": nf, "m": nm}

    for sex, sg in (("f", -1), ("m", 1)):               # external site: outline only
        c, _ = np.histogram(ext.loc[ext["sex"] == sex, "age"], bins=bins)
        c = gaussian_filter1d(c.astype(float), cfg.age_smooth)
        ax.fill_betweenx(ages, 0, sg * c, facecolor=cfg.ext_color, alpha=0.15, lw=0, step="mid", zorder=6)
        ax.step(sg * c, ages, where="mid", color=cfg.ext_color, lw=1.0, zorder=7)

    ax.axvline(0, color=cfg.ink, lw=0.6, zorder=5)
    ax.set_ylim(cfg.age_min, cfg.age_max)
    ax.invert_yaxis()
    ax.set_xlim(-1.05 * max(run["f"].max(), 1), 1.05 * max(run["m"].max(), 1))
    for x, t in ((0.35, f"F ({n_f:,})"), (0.81, f"M ({n_m:,})")):
        ax.text(x, 1.02, t, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=cfg.fs_mf, color=cfg.ink)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_xticks([])
    ax.set_ylabel("Age (years)", fontsize=cfg.fs_axis, labelpad=10)
    for k, sp in ax.spines.items():
        sp.set_visible(k == "left")
        sp.set_color(cfg.ink)
        sp.set_linewidth(0.6)
    ax.tick_params(length=0, labelsize=cfg.fs_tick)
    ax.grid(True, axis="y", color="#e8e8e8", alpha=0.7, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    handles = [Patch(facecolor=colors[s], edgecolor="none", label=s) for s in names]
    handles += [Patch(facecolor="#bdbdbd", edgecolor="none", label=f"EC ({n_ec:,})"),
                Patch(facecolor="#bdbdbd", edgecolor="white", hatch=cfg.eo_hatch, label=f"EO ({n_eo:,})"),
                Line2D([0], [0], color=cfg.ext_color, lw=1.6, label=f"External Site ({n_ext:,})")]
    leg = ax_leg.legend(handles=handles, loc="center left", bbox_to_anchor=(0, 0.5), frameon=False,
                        fontsize=cfg.fs_legend, handlelength=1.4, handleheight=1.0,
                        labelspacing=0.55, borderpad=0)
    for t in leg.get_texts():
        t.set_color(cfg.ink)


# =============================================================================
# PANEL C -- diagnosis rings: training, test, external site
# =============================================================================
def panel_c(train: pd.DataFrame, test: pd.DataFrame, ext_counts: Dict[str, int],
            cfg: Config, axes, ax_leg) -> None:
    ax_tr, ax_te, ax_ex = axes
    tr, te = individuals(train), individuals(test)
    n = {d: (int((tr["diagnosis"] == d).sum()), int((te["diagnosis"] == d).sum()))
         for d in cfg.diag_order}
    order = [d for d in cfg.diag_order if sum(n[d]) > 0]
    label = {d: (f"{cfg.diag_name[d]} ({n[d][0]:,}; {n[d][1]:,})" if d in cfg.shared
                 else f"{cfg.diag_name[d]} ({sum(n[d]):,})") for d in order}

    def ring(ax, sizes, colors, title):
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + 0.015, pos.width, pos.height])
        ax.pie(sizes, colors=colors, startangle=90, radius=1.15, counterclock=False,
               wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.2))
        ax.text(0, 0, f"{sum(sizes):,}\nindividuals", ha="center", va="center",
                fontsize=cfg.fs_donut, color=cfg.ink, linespacing=1.15)
        ax.set_title(title, fontsize=cfg.fs_section, y=1.02, color=cfg.ink)
        ax.set_aspect("equal")

    for ax, i, title in ((ax_tr, 0, "Training"), (ax_te, 1, "Test")):
        ds = [d for d in order if n[d][i] > 0]
        ring(ax, [n[d][i] for d in ds], [cfg.diag_color[d] for d in ds], title)
    ring(ax_ex, list(ext_counts.values()), list(cfg.ext_ring), "External Site")

    def legend(handles, x, ncols):
        lg = ax_leg.legend(handles=handles, loc="upper center", bbox_to_anchor=(x, 1.0), frameon=False,
                           fontsize=cfg.fs_legend, handlelength=1.3, handleheight=1.0,
                           labelspacing=0.35, borderpad=0, ncols=ncols, columnspacing=0.4)
        for t in lg.get_texts():
            t.set_color(cfg.ink)
        ax_leg.add_artist(lg)

    legend([Patch(facecolor=cfg.diag_color[d], edgecolor="white", label=label[d]) for d in order], 0.34, 2)
    legend([Patch(facecolor=c, edgecolor="white", label=f"{k} ({v:,})")
            for (k, v), c in zip(ext_counts.items(), cfg.ext_ring)], 0.835, 1)


# =============================================================================
# PANEL A -- vector placement
# =============================================================================
CHROME = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
          "google-chrome", "chromium", "chromium-browser"]


def svg_to_pdf(svg: Path, pdf: Path) -> None:
    """Print the SVG to a one-page PDF (vector, fonts embedded) with headless Chrome."""
    w, h = re.search(r'<svg[^>]*\bwidth="(\d+)"[^>]*\bheight="(\d+)"', svg.read_text()[:2000]).groups()
    chrome = next((c for c in CHROME if shutil.which(c) or Path(c).exists()), None)
    if chrome is None:
        raise RuntimeError(f"{pdf.name} is missing or older than {svg.name} and Chrome is not available; "
                           f"render the SVG to PDF on a machine with Chrome and copy {pdf.name} next to it")
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "a.html"
        html.write_text(f'<html><head><style>@page{{size:{w}px {h}px;margin:0}}html,body{{margin:0}}'
                        f'img{{display:block;width:{w}px;height:{h}px}}</style></head>'
                        f'<body><img src="{svg.resolve().as_uri()}"></body></html>')
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)


def panel_a_source(svg: Path, pad_y: float = 30.0):
    """Return (fitz document, clip rectangle) of the schematic: the ink box, exact left and right,
    with a small vertical margin."""
    import fitz
    pdf = svg.with_suffix(".pdf")
    if not pdf.exists() or pdf.stat().st_mtime < svg.stat().st_mtime:
        svg_to_pdf(svg, pdf)
    doc = fitz.open(pdf)
    page = doc[0]
    pm = page.get_pixmap(dpi=100, alpha=False)
    ink = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, 3).sum(2) < 740
    ys, xs = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    k = page.rect.width / pm.w
    clip = fitz.Rect(max(xs.min() * k, 0), max(ys.min() * k - pad_y, 0),
                     min((xs.max() + 1) * k, page.rect.width),
                     min((ys.max() + 1) * k + pad_y, page.rect.height))
    return doc, clip


# =============================================================================
# FIGURE
# =============================================================================
def build(cfg: Config) -> None:
    import fitz
    cfg.out.mkdir(parents=True, exist_ok=True)
    train, test = load_clean(cfg.train_csv), load_clean(cfg.test_csv)
    ext, ext_counts = load_external(cfg.ext_csv)
    letters, table = site_letters(pd.concat([train, test], ignore_index=True), cfg.min_site_n)
    table.to_csv(cfg.out / "site_letter_mapping.csv", index=False)

    a_doc, a_clip = panel_a_source(cfg.svg)
    m = cfg.margin_pt / 72                                              # margin in inches
    a_h = (cfg.width - 2 * m) * a_clip.height / a_clip.width            # A across the full width less the margins, natural ratio
    a_bottom = cfg.a_top + a_h
    cell_top = a_bottom + cfg.gap_a_bc
    height = cell_top + cfg.bc_height + cfg.bottom_margin

    fig = plt.figure(figsize=(cfg.width, height), facecolor="white")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.1], wspace=0.05,
                  left=cfg.bc_left, right=cfg.bc_right,
                  top=1 - cell_top / height, bottom=cfg.bottom_margin / height)
    gs_b = gs[0].subgridspec(1, 2, width_ratios=[3.0, 1.15], wspace=0.005)
    ax_pyr, ax_key = fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1])
    ax_key.axis("off")
    gs_c = gs[1].subgridspec(2, 3, height_ratios=[1.0, 0.45], hspace=0.02, wspace=0)
    rings = [fig.add_subplot(gs_c[0, i]) for i in range(3)]
    ax_c_key = fig.add_subplot(gs_c[1, :])
    ax_c_key.axis("off")

    panel_b(train, letters, ext, len(ext), cfg, ax_pyr, ax_key)
    panel_c(train, test, ext_counts, cfg, rings, ax_c_key)

    def header(x: float, y_from_top: float, letter: str, title: str) -> None:
        y = 1 - y_from_top / height
        x += m / cfg.width
        fig.text(x, y, letter.lower(), fontsize=cfg.fs_letter, color=cfg.ink, va="bottom", fontweight="bold")
        fig.text(x + 0.026, y + 0.0015, title, fontsize=cfg.fs_title, color=cfg.ink, va="bottom")

    y_bc = cell_top - cfg.header_bc_above_cell
    header(0.0, cfg.a_top - 0.03, "A", "From EEG to site-adapted normative centile models")
    header(0.0, y_bc, "B", "Training sample: age and sex by site")
    header(ax_c_key.get_position().x0 - 0.045 + 0.0, y_bc, "C",
           "Individuals by diagnosis: training, test and external site")

    tmp_pdf = cfg.out / "_matplotlib.pdf"
    fig.savefig(tmp_pdf, facecolor="white")                          # exact page size: no bbox_inches
    plt.close(fig)

    doc = fitz.open(tmp_pdf)                                         # drop panel A in as vector
    page = doc[0]
    page.show_pdf_page(fitz.Rect(cfg.margin_pt, cfg.a_top * 72, (cfg.width - m) * 72 + 0 * m, a_bottom * 72),
                       a_doc, 0, clip=a_clip, keep_proportion=True)
    doc.save(cfg.out / "Figure_1.pdf", garbage=3, deflate=True)
    page.get_pixmap(dpi=cfg.dpi, alpha=False).save(cfg.out / "Figure_1.png")
    tmp_pdf.unlink()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from fig_trim import trim_figure; trim_figure(cfg.out / "Figure_1")
    print(f"A {cfg.width:.1f} x {a_h:.2f} in | figure {cfg.width:.1f} x {height:.2f} in | "
          f"external: {ext_counts} | {cfg.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("train", "test", "ext", "svg"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "figures")
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()
    cfg = Config(train_csv=a.train, test_csv=a.test, ext_csv=a.ext, svg=a.svg, out=a.out, dpi=a.dpi)
    build(cfg)


if __name__ == "__main__":
    main()
