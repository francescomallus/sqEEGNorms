"""Figure 5: lifespan trajectories of the 11 features and their deviations in the diagnostic groups, with the comparison to
the literature; and the manuscript tables behind it.

  a  Whole-brain median trajectory (q50, with sigma) of each feature, 1 to 90 years, normalized, with the direction of the
     lifespan change.
  b  Rank-biserial effect size (r) of each group against the reference, one cell per feature and group, filled when
     significant (stars: Benjamini-Hochberg q < 0.05, 0.01, 0.001; split squares: above or below the norm), with the
     literature label of the cell (confirmed, extended, disputed, no effect, underpowered).

Inputs
  --stats      statistical_results.csv (group_comparison.py), the vs_reference rows
  --ext_stats  external_vs_reference_stats_all11.csv (external_vs_reference_stats.py), the ext-ADHD rows
  --curves     folder with <feature>_<female|male>_grand_mean.csv (grand_mean_curves.py)
  --consensus  literature_consensus.csv: the curated label of each feature x group cell, following the rules of
               Supplementary Note 2. A significant cell is labelled confirmed (the same finding is already reported in the
               literature), extended (goes beyond what is reported) or disputed (reverses a multi-study consensus); a
               non-significant cell is labelled no effect (well-powered cohort) or underpowered (Alzheimer, FTD, PTSD).
Outputs (--out)  Figure_5.png/svg/pdf, table1_manuscript.csv, table1_wide.csv

Usage:
    python figure5_build.py --stats statistical_results.csv --ext_stats external_vs_reference_stats_all11.csv \\
        --curves grand_mean_curves --consensus literature_consensus.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
from matplotlib import font_manager as _fm
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--stats', required=True)
ap.add_argument('--ext_stats', required=True)
ap.add_argument('--curves', required=True)
ap.add_argument('--consensus', required=True)
ap.add_argument('--out', default=str(Path(__file__).resolve().parent.parent / "figures"), help='output folder (default: figures/ of the release)')
ap.add_argument('--font_dir', default=None, help='directory with Arial.ttf (optional; Arial is looked up on the system otherwise)')
args = ap.parse_args()

CURVES_DIR = Path(args.curves)
STATS_CSV = Path(args.stats)
EXT_STATS_CSV = Path(args.ext_stats)
OUT_DIR = Path(args.out)
OUT_DIR.mkdir(parents=True, exist_ok=True)

_fonts = ['/usr/share/fonts/truetype/msttcorefonts/Arial.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf']
if args.font_dir:
    _fonts = [str(Path(args.font_dir) / 'Arial.ttf')] + _fonts
for _p in _fonts:
    if Path(_p).exists():
        _fm.fontManager.addfont(_p)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 15,
    'axes.linewidth': 0,
    'xtick.major.size': 0,
    'ytick.major.size': 0,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

COLOR_POS     = '#2E7D32'
COLOR_NEG     = '#C62828'
COLOR_NEUTRAL = "#909090"
COLOR_TEXT    = '#000000'
COLOR_MUTED   = "#626262"

DIAGNOSIS_COLORS = {
    'Alzheimer': '#4C9A9A',
    'FTD':       '#9CCBC8',
    'ADHD':      '#D9776A',
    'ext. ADHD': '#BF4A26',
    'ASD':       '#EBB1A6',
    'Anxiety':   '#7B6BB0',
    'PTSD':      '#B9AFD9',
}

CONSENSUS_COLORS = {
    'confirmed': "#FFAE00",
    'extended':  "#007BFF",
    'disputed':  "#D92323",
    'underpow':  COLOR_NEUTRAL,
    'na':        COLOR_NEUTRAL,
}
CONSENSUS_SYMBOLS = {
    'confirmed': '✓', 'extended': '→', 'disputed': '✕',
    'na': '–',
    'underpow': '?',
}

ANNOT_SIZE = 16

FEATURES = [
    ('δ [dB]',    'delta_dB',          'delta_db',          'down',  'up_stable'),
    ('θ [dB]',    'theta_dB',          'theta_db',          'mixed', 'stable'),
    ('α [dB]',    'alpha_dB',          'alpha_db',          'mixed', 'up_down'),
    ('β [dB]',    'beta_dB',           'beta_db',           'up',    'up_stable'),
    ('γ [dB]',    'gamma_dB',          'gamma_db',          'up',    'up'),
    ('PAF',       'PAF',               'paf',               'mixed', 'stable'),
    ('1/f slope', 'oneoverf',          'oneoverf',          'down',  'follows'),
    ('1/f int.',  'oneoverfintercept',  'oneoverfintercept', 'down',  'follows'),
    ('θ/β',       'theta_beta_ratio_log',  'theta_beta_ratio_log',  'down',  'follows'),
    ('θ/α',       'theta_alpha_ratio_log', 'theta_alpha_ratio_log', 'mixed',  'follows'),
    ('Fast/Slow',       'fast_slow_ratio_log',   'fast_slow_ratio_log',   'up',    'follows'),
]

SIGMA_SYMBOL = {
    'up': '↑σ', 'up_stable': '↑σ→', 'up_down': '↑σ↓',
    'stable': '→σ', 'follows': '~σ', 'down': '↓σ',
}

DISORDERS = ['Alzheimer', 'FTD', 'ADHD', 'ext. ADHD', 'ASD', 'Anxiety', 'PTSD']

TREND_SYMBOL = {'up': '↑', 'down': '↓', 'mixed': '↕'}
TREND_COLOR  = {'up': COLOR_POS, 'down': COLOR_NEG, 'mixed': '#555555'}

_cons = pd.read_csv(args.consensus)
LITERATURE_CONSENSUS = {f: dict(zip(d['disorder'], d['label'])) for f, d in _cons.groupby('feature')}

SMALL_COHORTS = ('Alzheimer', 'FTD', 'PTSD')


def effective_consensus(feature_label, disorder, sig_level):
    disorder = 'ADHD' if disorder == 'ext. ADHD' else disorder      # the ext. column inherits the ADHD literature labels
    if sig_level == 0:
        return 'underpow' if disorder in SMALL_COHORTS else 'na'
    return LITERATURE_CONSENSUS.get(feature_label, {}).get(disorder, '')

def _fade_color(hex_color: str, factor: float = 0.30) -> str:
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex((r * factor + (1 - factor),
                           g * factor + (1 - factor),
                           b * factor + (1 - factor)))

def _interp_color(hex_color: str, intensity: float) -> str:
    r, g, b = mcolors.to_rgb(hex_color)
    t = np.clip(intensity, 0, 1)
    return mcolors.to_hex((1 - t + t * r, 1 - t + t * g, 1 - t + t * b))

def _stars(sig: int) -> str:
    return '*' * sig if sig > 0 else ''

def _stars_str(sig_level: int) -> str:
    if sig_level >= 3: return '***'
    elif sig_level == 2: return '**'
    elif sig_level == 1: return '*'
    return 'n.s.'

def load_zscore_statistics(csv_path: Path) -> Dict[str, Dict[str, Tuple[Optional[float], int]]]:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    ref = df[df['comparison_type'] == 'vs_reference'].copy()
    diag_col, feat_col = 'group1', 'feature'
    _e = pd.read_csv(EXT_STATS_CSV)
    _e = _e[_e['group'] == 'ext-ADHD']
    ref = pd.concat([ref, pd.DataFrame({'group1': 'ext-ADHD', 'feature': _e['feature'], 'rank_biserial': _e['rank_biserial'], 'q': _e['q']})], ignore_index=True)

    feat_map = {f[2]: f[0] for f in FEATURES}
    diag_map = {
        'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD',
        'adhd': 'ADHD', 'asd': 'ASD', 'anxiety': 'Anxiety', 'ptsd': 'PTSD', 'ext-ADHD': 'ext. ADHD',
        'Alzheimer': 'Alzheimer', 'FTD': 'FTD', 'ADHD': 'ADHD',
        'ASD': 'ASD', 'Anxiety': 'Anxiety', 'PTSD': 'PTSD',
    }

    result = {}
    for _, row in ref.iterrows():
        sfeat = row[feat_col]
        if sfeat not in feat_map:
            continue
        display = feat_map[sfeat]

        raw_diag = row[diag_col]
        display_diag = diag_map.get(raw_diag, diag_map.get(str(raw_diag).lower(), None))
        if display_diag is None or display_diag not in DISORDERS:
            continue

        r_value = row.get('rank_biserial', np.nan)
        if pd.isna(r_value):
            r_value = row.get('r', np.nan)
        q_value = row.get('q', row.get('q_value', np.nan))

        r_val = float(r_value) if pd.notna(r_value) else None
        q_val = float(q_value) if pd.notna(q_value) else np.nan

        if r_val is None or pd.isna(r_val):
            sig_level = -1
        elif pd.isna(q_val) or q_val >= 0.05:
            sig_level = 0
        elif q_val < 0.001:
            sig_level = 3
        elif q_val < 0.01:
            sig_level = 2
        else:
            sig_level = 1

        result.setdefault(display, {})[display_diag] = (r_val, sig_level)


    n_loaded = sum(1 for f in result for d in result[f] if result[f][d][0] is not None)
    print(f"  {n_loaded} cells loaded from CSV")
    return result


def generate_table_csvs(zscore_data: Dict, output_dir: Path):
    """Generate manuscript-ready CSV tables from the loaded z-score data."""

    trend_map = {f[0]: f[3] for f in FEATURES}
    trend_labels = {'up': 'increase', 'down': 'decrease', 'mixed': 'variable'}
    sigma_trend_labels = {'up': 'increasing', 'up_stable': 'increasing then stable', 'up_down': 'increasing then decreasing',
                          'stable': 'stable', 'follows': 'follows q50', 'down': 'decreasing'}
    rows = []
    for display_label, curve_key, stats_key, trend, sigma_trend in FEATURES:
        for disorder in DISORDERS:
            r_val, sig_level = zscore_data.get(display_label, {}).get(disorder, (None, -1))

            stars = _stars_str(sig_level)
            direction = ''
            if r_val is not None and sig_level > 0:
                direction = 'above norm' if r_val > 0 else 'below norm'

            cons = effective_consensus(display_label, disorder, sig_level)
            cons_sym = CONSENSUS_SYMBOLS.get(cons, '')

            rows.append({
                'feature': display_label,
                'feature_key': stats_key,
                'lifespan_trend': trend_labels.get(trend, trend),
                'sigma_trend': sigma_trend_labels.get(sigma_trend, sigma_trend),
                'disorder': disorder,
                'r': round(r_val, 4) if r_val is not None else None,
                'r_formatted': f'{r_val:+.3f}' if r_val is not None else '',
                'significance': stars,
                'direction': direction,
                'consensus': cons,
                'consensus_symbol': cons_sym,
            })

    df_long = pd.DataFrame(rows)
    long_path = output_dir / 'table1_manuscript.csv'
    df_long.to_csv(long_path, index=False)
    print(f"  Saved long-form:  {long_path}  ({len(df_long)} rows)")

    wide_rows = []
    for display_label, _, _, trend, sigma_trend in FEATURES:
        row = {
            'feature': display_label,
            'lifespan_trend': trend_labels.get(trend, trend),
            'sigma_trend': SIGMA_SYMBOL.get(sigma_trend, sigma_trend),
        }
        for disorder in DISORDERS:
            r_val, sig_level = zscore_data.get(display_label, {}).get(disorder, (None, -1))
            stars = _stars_str(sig_level)
            cons = effective_consensus(display_label, disorder, sig_level)
            cons_sym = CONSENSUS_SYMBOLS.get(cons, '')

            if r_val is not None:
                cell = f'{r_val:+.2f} {stars}'
                if cons_sym:
                    cell += f' {cons_sym}'
            else:
                cell = '—'

            row[f'{disorder}_r'] = round(r_val, 3) if r_val is not None else ''
            row[f'{disorder}_sig'] = stars
            row[f'{disorder}_consensus'] = cons
            row[f'{disorder}_cell'] = cell

        wide_rows.append(row)

    df_wide = pd.DataFrame(wide_rows)
    wide_path = output_dir / 'table1_wide.csv'
    df_wide.to_csv(wide_path, index=False)
    print(f"  Saved wide-form:  {wide_path}  ({len(df_wide)} rows)")

    return df_long, df_wide


def load_grand_mean_sparklines(base_dir, features, sexes=("female", "male")):
    """
    Returns:
        dict: {feature_key: (age, q50_avg, sigma_avg)}
    Expected file naming:
        {feat}_{sex}_grand_mean.csv
    Expected columns:
        age, q50_normalized, sigma_normalized
    """
    base_dir = Path(base_dir)
    curves = {}

    for (_, curve_key, _, _, _) in features:
        per_sex = {}
        for sex in sexes:
            fp = base_dir / f"{curve_key}_{sex}_grand_mean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"Missing curve file: {fp}")

            df = pd.read_csv(fp)
            required = {"age", "q50_normalized", "sigma_normalized"}
            if not required.issubset(df.columns):
                raise ValueError(
                    f"{fp} missing columns {required - set(df.columns)}"
                )

            age = df["age"].to_numpy(dtype=float)
            q50 = df["q50_normalized"].to_numpy(dtype=float)
            sigma = df["sigma_normalized"].to_numpy(dtype=float)
            per_sex[sex] = (age, q50, sigma)

        age_ref = per_sex[sexes[0]][0]
        for sex in sexes[1:]:
            if not np.allclose(age_ref, per_sex[sex][0], equal_nan=True):
                raise ValueError(f"Age grids do not match for feature '{curve_key}'")

        q50_avg = np.mean([per_sex[s][1] for s in sexes], axis=0)
        sigma_avg = np.mean([per_sex[s][2] for s in sexes], axis=0)

        curves[curve_key] = (age_ref, q50_avg, sigma_avg)

    return curves


def draw_sparkline(ax, age, q50, sigma):
    q50 = np.asarray(q50, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    y_lo = q50 - np.abs(sigma)
    y_hi = q50 + np.abs(sigma)

    ax.fill_between(age, y_lo, y_hi, color="#9D9D9D", alpha=0.2, linewidth=0)
    ax.plot(age, q50, color="#3A3A3A", linewidth=1.4, solid_capstyle='round')

    ax.set_xlim(np.nanmin(age), np.nanmax(age))

    lo = np.nanpercentile(y_lo, 1)
    hi = np.nanpercentile(y_hi, 99)
    pad = max((hi - lo) * 0.08, 1e-3)
    ax.set_ylim(lo - pad, hi + pad)

    ax.axis('off')


def _draw_triangle(ax, x0, y0, x1, y1, half, facecolor, alpha=1.0, edgecolor='none'):
    """
    Draw a triangle inside a diamond (square rotated 45°) inscribed in [x0,x1]x[y0,y1].
    half:
      - 'top'    => ▲  (top isosceles triangle)
      - 'bottom' => ▼  (bottom isosceles triangle)
    """
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    top    = (cx, y1)
    right  = (x1, cy)
    bottom = (cx, y0)
    left   = (x0, cy)

    if half == 'top':
        verts = [left, top, right, left]      # ▲
    elif half == 'bottom':
        verts = [left, bottom, right, left]   # ▼
    else:
        raise ValueError(f"half must be 'top' or 'bottom', got {half!r}")

    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    patch = mpatches.PathPatch(
        MplPath(verts, codes),
        facecolor=facecolor,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=0,
        transform=ax.transAxes,
        zorder=3
    )
    ax.add_patch(patch)

def draw_row_heatmap(ax, feature_data: dict, feature_label: str, n_disorders: int):
    pad = 0.012
    for j, disorder in enumerate(DISORDERS):
        r_value, sig_level = feature_data.get(disorder, (None, -1))
        color = DIAGNOSIS_COLORS[disorder]
        is_sig = sig_level > 0

        x0 = j / n_disorders + pad
        x1 = (j + 1) / n_disorders - pad
        y0, y1 = 0.05, 0.95
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

        if r_value is None:
            rect = mpatches.FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle='round,pad=0.004', facecolor='#A5A5A5',
                edgecolor='#E5E5E5', linewidth=0,
                transform=ax.transAxes, zorder=2)
            ax.add_patch(rect)
            ax.text(cx, cy, '—', ha='center', va='center',
                    fontsize=ANNOT_SIZE, color=COLOR_NEUTRAL, transform=ax.transAxes)
            continue

        abs_r = min(abs(r_value), 0.75)
        intensity = abs_r / 0.7

        if is_sig:
            fill = _interp_color(color, intensity)
            edge = _fade_color(color, 0)
        else:
            g = 0.93 - intensity * 0.07
            fill = mcolors.to_hex((g, g, g))
            edge = '#E5E5E5'

        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        diamond = mpatches.Polygon(
            [(cx, y1), (x1, cy), (cx, y0), (x0, cy)],
            closed=True,
            facecolor="White",
            edgecolor=edge,
            linewidth=0,
            transform=ax.transAxes,
            zorder=2
        )
        ax.add_patch(diamond)

        alpha = 1 if is_sig else 0.3
        half = 'top' if r_value >= 0 else 'bottom'
        _draw_triangle(ax, x0, y0, x1, y1, half=half,
                       facecolor=fill, alpha=alpha)

        ax.plot([x0, x1], [y0, y1], color=edge, linewidth=0,
                transform=ax.transAxes, zorder=4)

        text_col = "#000000"
        if is_sig and intensity > 0.55:
            text_col = "#000000"
        if not is_sig:
            text_col = "#A5A5A5"

        sign = '+' if r_value > 0 else ''
        ax.text(cx, cy, f'{sign}{r_value:.2f}',
                ha='center', va='center', fontsize=ANNOT_SIZE,
                fontweight='normal',
                color=text_col, transform=ax.transAxes, zorder=5)

        if is_sig:
            ax.text(cx, y1 - 0.25, _stars(sig_level),
                    ha='center', va='center', fontsize=ANNOT_SIZE+5, color=text_col,
                    transform=ax.transAxes, zorder=5)
            cons_key = LITERATURE_CONSENSUS.get(feature_label, {}).get(disorder, 'na')
            cons_sym = CONSENSUS_SYMBOLS.get(cons_key, '')
            cons_col = CONSENSUS_COLORS.get(cons_key, COLOR_NEUTRAL)
            if cons_sym:
                ax.text(cx, y0 + 0.2, cons_sym, fontfamily='DejaVu Sans',
                        ha='center', va='center', fontsize=(ANNOT_SIZE-3 if cons_sym == '?' else ANNOT_SIZE+5),
                        color=cons_col, fontweight='normal',
                        transform=ax.transAxes, zorder=5,
                        path_effects=[path_effects.withStroke(linewidth=0, foreground='black')])
            
        else:
            cons_key = effective_consensus(feature_label, disorder, 0)
            cons_sym = CONSENSUS_SYMBOLS.get(cons_key, '')
            if cons_sym:
                ax.text(cx, y0 + 0.2, cons_sym, fontfamily='DejaVu Sans',
                        ha='center', va='center', fontsize=(ANNOT_SIZE-3 if cons_sym == '?' else ANNOT_SIZE+5),
                        color='#C0C0C0', fontweight='normal',
                        transform=ax.transAxes, zorder=5)


def build_grouped_legend_handles() -> dict:
    """
    Grouped legend entries for panel (a) and panel (b).

    Returns:
    {
      "panel_a": {
        "lifespan": [(handle, label), ...],
        "trajectory": [(handle, label), ...],
      },
      "panel_b": {
        "effect_direction": [(handle, label), ...],
        "significance": [(handle, label), ...],
        "consensus": [(handle, label), ...],
        "diagnoses": [(handle, label), ...],  # optional
      }
    }
    """

    panel_a_lifespan = [
        (
            Line2D([0], [0], color='w', marker='$↑$', markerfacecolor=COLOR_POS,
                   markeredgecolor='none', markersize=14),
            'Lifespan increase'
        ),
        (
            Line2D([0], [0], color='w', marker='$↓$', markerfacecolor=COLOR_NEG,
                   markeredgecolor='none', markersize=14),
            'Lifespan decrease'
        ),
        (
            Line2D([0], [0], color='w', marker='$↕$', markerfacecolor='#555555',
                   markeredgecolor='none', markersize=14),
            'Lifespan variable'
        ),
    ]

    panel_a_trajectory = [
        (
            Line2D([0], [0], color='#444444', linewidth=1.4),
            r'q$_{50}$'
        ),
        (
            Line2D([0], [0], color='#9E9E9E', linewidth=6, alpha=0.25),
            'σ'
        ),
    ]

    panel_b_effect_direction = [
        (
            Line2D([0], [0], color='w', marker='$▲$', markerfacecolor='#888',
                   markeredgecolor='none', markersize=10),
            'Above Norm'
        ),
        (
            Line2D([0], [0], color='w', marker='$▼$', markerfacecolor='#888',
                   markeredgecolor='none', markersize=10),
            'Below Norm'
        ),
        (
            Line2D([0], [0], color='w', marker='s', markerfacecolor='#DDD',
                   markeredgecolor='#CCC', markersize=8),
            'Gray = n.s.'
        ),
    ]

    def _text_marker(s):
        tp = TextPath((0, 0), s, size=1)
        bb = tp.get_extents()
        return tp.transformed(
            Affine2D().translate(-bb.xmin - bb.width / 2, -bb.ymin - bb.height / 2)
        )

    panel_b_significance = [
        (
            Line2D([0], [0], color='w', marker=_text_marker('***'), markerfacecolor=COLOR_TEXT,
                   markeredgecolor='none', markersize=18),
            r'p$_{\mathrm{FDR}}$ < 0.001'
        ),
        (
            Line2D([0], [0], color='w', marker=_text_marker('**'), markerfacecolor=COLOR_TEXT,
                   markeredgecolor='none', markersize=18),
            r'p$_{\mathrm{FDR}}$ < 0.01'
        ),
        (
            Line2D([0], [0], color='w', marker=_text_marker('*'), markerfacecolor=COLOR_TEXT,
                   markeredgecolor='none', markersize=18),
            r'p$_{\mathrm{FDR}}$ < 0.05'
        ),
    ]

    panel_b_consensus = [
        (
            Line2D([0], [0], color='w', marker=f"${CONSENSUS_SYMBOLS['confirmed']}$",
                   markerfacecolor=CONSENSUS_COLORS['confirmed'],linestyle='none',
                   markeredgecolor='none', markersize=12),
            'Confirmed'
        ),
        (
            Line2D([0], [0], color='w', marker=f"${CONSENSUS_SYMBOLS['extended']}$",
                   markerfacecolor=CONSENSUS_COLORS['extended'],
                   markeredgecolor='none', markersize=12),
            'Extended'
        ),
        (
            Line2D([0], [0], color='w', marker=f"${CONSENSUS_SYMBOLS['na']}$",
                   markerfacecolor=COLOR_NEUTRAL,
                   markeredgecolor='none', markersize=12),
            'No effect'
        ),
        (
            Line2D([0], [0], color='w', marker=f"${CONSENSUS_SYMBOLS['underpow']}$",
                   markerfacecolor=COLOR_NEUTRAL,
                   markeredgecolor='none', markersize=9),
            'Underpowered'
        ),
    ]

    panel_b_diagnoses = []
    for d in DISORDERS:
        c = DIAGNOSIS_COLORS[d]
        h = mpatches.Patch(facecolor=c, edgecolor='none')
        panel_b_diagnoses.append((h, d))

    return {
        "panel_a": {
            "lifespan": panel_a_lifespan,
            "trajectory": panel_a_trajectory,
        },
        "panel_b": {
            "effect_direction": panel_b_effect_direction,
            "significance": panel_b_significance,
            "consensus": panel_b_consensus,
            "diagnoses": panel_b_diagnoses,
        },
    }

def add_grouped_legends(
    fig,
    ax_a,
    ax_b,
    y_anchor: float = -0.07,
    fontsize: int = ANNOT_SIZE + 1,
):
    """
    Draw grouped legends BELOW the figure (no overlap), aligned under panel (a) and panel (b).
    """
    groups = build_grouped_legend_handles()

    def _split(items):
        handles = [h for h, _ in items]
        labels = [l for _, l in items]
        return handles, labels

    bbox_a = ax_a.get_position()
    bbox_b = ax_b.get_position()
    x_a = (bbox_a.x0 + bbox_a.x1) / 2.0
    x_b = (bbox_b.x0 + bbox_b.x1) / 2.0

    hlen = 1.8            # shorter legend handle
    htxt = 0.30           # << reduce marker-to-text gap (default ~0.8)
    lblsp = 0.40
    brd = 0.08
    colsp = 0.8

    ha1, la1 = _split(groups["panel_a"]["lifespan"])
    ha2, la2 = _split(groups["panel_a"]["trajectory"])

    fig.legend(
        ha1, la1,
        loc='lower center',
        bbox_to_anchor=(x_a - 0.08, y_anchor),      # spread out more
        ncol=1, frameon=False, fontsize=fontsize,
        handlelength=hlen, handletextpad=htxt,      # tighter marker-label spacing
        labelspacing=lblsp, borderpad=brd, columnspacing=colsp
    )

    fig.legend(
        ha2, la2,
        loc='lower center',
        bbox_to_anchor=(x_a + 0.05, y_anchor + 0.027),  # spread out more
        ncol=1, frameon=False, fontsize=fontsize,
        handlelength=hlen, handletextpad=htxt,
        labelspacing=lblsp, borderpad=brd, columnspacing=colsp
    )

    consensus = groups["panel_b"]["consensus"]

    cols = [groups["panel_b"]["effect_direction"], groups["panel_b"]["significance"]]

    if len(cols) == 2:       # no diagnoses
        offsets = (-0.2, -0.06)
        consensus_offset = 0.12
    elif len(cols) == 3:     # with diagnoses
        offsets = (-0.30, -0.15, 0.00)
        consensus_offset = 0.225
    else:
        step = 0.14
        start = -step * len(cols) / 2.0
        offsets = tuple(start + i * step for i in range(len(cols)))
        consensus_offset = start + len(cols) * step + 0.06

    for off, col in zip(offsets, cols):
        h, l = _split(col)
        fig.legend(
            h, l,
            loc='lower center',
            bbox_to_anchor=(x_b + off, y_anchor),
            ncol=1, frameon=False, fontsize=fontsize,
            handlelength=hlen, handletextpad=htxt,   # tighter marker-label spacing
            labelspacing=lblsp, borderpad=brd, columnspacing=colsp
        )

    consensus_padded = list(consensus)
    while len(consensus_padded) < 6:
        consensus_padded.append((Line2D([0], [0], color='w', alpha=0), ''))

    _nrows = (len(consensus_padded) + 1) // 2
    col_major = [consensus_padded[_r * 2 + _c] for _c in range(2) for _r in range(_nrows)
                 if _r * 2 + _c < len(consensus_padded)]
    ch, cl = _split(col_major)
    fig.legend(
        ch, cl,
        loc='lower center',
        bbox_to_anchor=(x_b + consensus_offset + 0.018, y_anchor),
        ncol=2, frameon=False, fontsize=fontsize,
        handlelength=hlen, handletextpad=htxt,
        labelspacing=lblsp, borderpad=brd, columnspacing=colsp * 1.8
    )


def create_figure(sparkline_curves, zscore_data, output_dir):
    n_feat = len(FEATURES)
    n_dis = len(DISORDERS)

    row_h = 0.95
    hdr_h = 0.35
    fig_h = n_feat * row_h + hdr_h + 0.8
    fig_w = 16

    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = fig.add_gridspec(
        nrows=n_feat + 1, ncols=3,
        width_ratios=[0.06, 0.20, 0.74],
        height_ratios=[hdr_h] + [1] * n_feat,
        hspace=0.04, wspace=0.015,
        left=0.06, right=0.86,
        top=0.94, bottom=0.04,
    )

    ax_hdr = fig.add_subplot(gs[0, 2])
    ax_hdr.axis('off')
    for j, d in enumerate(DISORDERS):
        ax_hdr.text((j + 0.5) / n_dis, 0.45, d, ha='center', va='center',
                    fontsize=16, fontweight='normal', color=DIAGNOSIS_COLORS[d],
                    transform=ax_hdr.transAxes)

    fig.text(0.03, 0.96, 'a', fontsize=21.6, fontweight='bold', color=COLOR_TEXT)
    fig.text(0.275, 0.96, 'b', fontsize=21.6, fontweight='bold', color=COLOR_TEXT)
    fig.text(0.06, 0.96, 'Normative trajectories', fontsize=19, fontweight='normal', color=COLOR_TEXT)
    fig.text(0.305, 0.96, 'Diagnostic group deviations and literature comparison', fontsize=19, fontweight='normal', color=COLOR_TEXT)

    for i, (label, curve_key, _, trend, sigma_trend) in enumerate(FEATURES):
        ri = i + 1

        ax_arr = fig.add_subplot(gs[ri, 0])
        ax_arr.axis('off')
        ax_arr.text(0.95, 0.5, TREND_SYMBOL[trend], ha='center', va='center',
                    fontsize=24, color=TREND_COLOR[trend], transform=ax_arr.transAxes)
        ax_sp = fig.add_subplot(gs[ri, 1])
        if curve_key in sparkline_curves:
            draw_sparkline(ax_sp, *sparkline_curves[curve_key])
        else:
            ax_sp.axis('off')
        ax_sp.text(-0.09, 0.5, label, ha='right', va='center',
                   fontsize=16, color=COLOR_TEXT, transform=ax_sp.transAxes)
        if i == 0:
            ax_sp.text(0.0, 1.1, '1', ha='left', va='bottom', fontsize=16,
                       color=COLOR_MUTED, transform=ax_sp.transAxes)
            ax_sp.text(1.0, 1.1, '90 yr', ha='right', va='bottom', fontsize=16,
                       color=COLOR_MUTED, transform=ax_sp.transAxes)
            
        ax_sp.text(0.95, 0.8,CONSENSUS_SYMBOLS['confirmed'], fontfamily='DejaVu Sans', ha='center', va='center',
                    fontsize=ANNOT_SIZE, color=CONSENSUS_COLORS['confirmed'], transform=ax_arr.transAxes)

        ax_r = fig.add_subplot(gs[ri, 2])
        ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1); ax_r.axis('off')
        draw_row_heatmap(ax_r, zscore_data.get(label, {}), label, n_dis)
        
    ax_a_anchor = fig.add_subplot(gs[:, 1])  # panel (a) column
    ax_b_anchor = fig.add_subplot(gs[:, 2])  # panel (b) column
    ax_a_anchor.set_visible(False)
    ax_b_anchor.set_visible(False)
    add_grouped_legends(fig, ax_a=ax_a_anchor, ax_b=ax_b_anchor)

    for fmt in ['png', 'svg', 'pdf']:
        kw = {'dpi': 1000} if fmt == 'png' else {}
        stem = 'Figure_5'
        p = output_dir / f'{stem}.{fmt}'
        fig.savefig(p, bbox_inches='tight', facecolor='white', edgecolor='none', **kw)
        print(f"  Saved: {p}")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from fig_trim import trim_figure; trim_figure(output_dir / stem)
    plt.close(fig)


def main():
    zd = load_zscore_statistics(STATS_CSV)
    sparkline_curves = load_grand_mean_sparklines(CURVES_DIR, FEATURES)
    generate_table_csvs(zd, OUT_DIR)
    create_figure(sparkline_curves, zd, OUT_DIR)


if __name__ == '__main__':
    main()
