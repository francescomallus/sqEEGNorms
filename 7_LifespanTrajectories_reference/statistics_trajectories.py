"""Lateralization of the raw feature values: paired within-subject differences between homologous left and right regions.

Region is the response rather than a covariate, so there is no label to scramble; each subject contributes both
values and the design is paired. Eyes, site and the quality covariates are shared by both regions of one recording
and cancel in the difference. Differences are raw feature values (regional z-scores are centered on zero by
construction) and are standardized as dz = mean(D) / sd(D).

level       mean D per life stage; null by sign-flipping each subject's D.
shape       SD of the sub-bin means; null by shuffling the age to D pairing.
cluster     one-sample t over overlapping age windows; cluster mass compared with the null of the largest
            cluster mass over sign-flips.
Permutations are blocked within site; p = (number of permutations at least as extreme + 1) / (K + 1); Benjamini-Hochberg
across models, separately within each life stage. Subjects recorded twice contribute their eyes-closed row only.

Input   test_all_clean.csv (or COHORT_FILE) from 4_Training, restricted to control and no_diagnosis subjects
Output  OUT_BASE/lateralization/lateralization_table.csv

Usage:
    SQEEGNORMS_ROOT=/path/to/project python statistics_trajectories.py
    (optional environment: COHORT_FILE, OUT_NAME, N_PERM)
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SQEEGNORMS_ROOT = os.environ['SQEEGNORMS_ROOT']
CLEAN_DIR = Path(SQEEGNORMS_ROOT) / '4_Training' / 'train_test_files' / 'cleaned'
COHORT_CSV = CLEAN_DIR / os.environ.get('COHORT_FILE', 'test_all_clean.csv')
OUT_BASE = (Path(SQEEGNORMS_ROOT) / '7_LifespanTrajectories_reference' /
            os.environ.get('OUT_NAME', 'trajectory_stats'))

N_PERM = int(os.environ.get('N_PERM', 10000))
RANDOM_SEED = 42

HEALTHY_LABELS = ('control', 'no_diagnosis')

CLUSTER_T = 2.0
WIN_HALFWIDTH = 5.0
WIN_STEP = 2.0
WIN_MIN_N = 40
WIN_MIN_PER_GROUP = 15

SHAPE_BINS = 4
SHAPE_BIN_MIN_N = 20
SHAPE_BIN_MIN_PER_GROUP = 5

HOMOLOGUE_LOBES = ['FrontalLobe', 'ParietalLobe', 'TemporalLobe', 'OccipitalLobe']
HOMOLOGUES = [(f'Left{l}', f'Right{l}') for l in HOMOLOGUE_LOBES]

LIFE_STAGES = [
    ('All', 1, 90),
    ('Childhood', 0, 12),
    ('Adolescence', 12, 20),
    ('Early adulthood', 20, 40),
    ('Middle adulthood', 40, 65),
    ('Old age', 65, 90),
]


def stage_mask(age, lo, hi):
    return (age >= lo) & (age <= hi)


FEATURE_DISPLAY = {
    'delta_dB': 'δ [dB]', 'theta_dB': 'θ [dB]', 'alpha_dB': 'α [dB]',
    'beta_dB': 'β [dB]', 'gamma_dB': 'γ [dB]', 'PAF': 'PAF',
    'oneoverf': '1/f Slope', 'oneoverfintercept': '1/f Intercept',
}
LOBE_DISPLAY = {
    'FrontalLobe': 'Frontal', 'ParietalLobe': 'Parietal',
    'TemporalLobe': 'Temporal', 'OccipitalLobe': 'Occipital',
}
REGION_DISPLAY = {
    'LeftFrontalLobe': 'L. Frontal', 'RightFrontalLobe': 'R. Frontal',
    'MedianFrontalLobe': 'Med. Frontal',
    'LeftParietalLobe': 'L. Parietal', 'RightParietalLobe': 'R. Parietal',
    'MedianParietalLobe': 'Med. Parietal',
    'LeftTemporalLobe': 'L. Temporal', 'RightTemporalLobe': 'R. Temporal',
    'LeftOccipitalLobe': 'L. Occipital', 'RightOccipitalLobe': 'R. Occipital',
    'MedianOccipitalLobe': 'Med. Occipital',
}


def feat_disp(f): return FEATURE_DISPLAY.get(f, f)
def lobe_disp(l): return LOBE_DISPLAY.get(l, l.replace('Lobe', ''))
def region_disp(r): return REGION_DISPLAY.get(r, r.replace('Lobe', ''))


def hemisphere_of(region):
    for h in ('Left', 'Right', 'Median'):
        if region.startswith(h):
            return h
    return 'Unknown'


def lobe_of(region):
    return region.replace('Left', '').replace('Right', '').replace('Median', '')


def load_subjects(paths, healthy_only=False):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if healthy_only:
        df = df[df['affected'].isin(HEALTHY_LABELS)]
    df = df[np.isfinite(df['age'])].copy()
    df['sex'] = df['sex'].astype(int)
    return df.reset_index(drop=True)


def collapse_to_subjects(df, values):
    """One row per subject: the eyes-closed recording, eyes-open only for
    subjects who have no eyes-closed one."""
    tmp = df[['subject', 'age', 'sex', 'site', 'eyes']].copy()
    tmp['value'] = values
    tmp = tmp[np.isfinite(tmp['value'])]
    tmp = tmp.sort_values(['subject', 'eyes'], kind='mergesort')
    return tmp.drop_duplicates('subject', keep='first').drop(
        columns='eyes').reset_index(drop=True)


def sliding_windows(ages, groups=None):
    lo, hi = np.floor(ages.min()), np.ceil(ages.max())
    centres = np.arange(lo + WIN_HALFWIDTH, hi - WIN_HALFWIDTH + 1e-9, WIN_STEP)
    keep, rows = [], []
    for c in centres:
        m = (ages >= c - WIN_HALFWIDTH) & (ages <= c + WIN_HALFWIDTH)
        if m.sum() < WIN_MIN_N:
            continue
        if groups is not None and min((groups[m] == 0).sum(),
                                      (groups[m] == 1).sum()) < WIN_MIN_PER_GROUP:
            continue
        keep.append(c)
        rows.append(m)
    if not rows:
        return np.array([]), np.zeros((0, len(ages)))
    return np.array(keep), np.vstack(rows).astype(float)


def stage_matrix(ages):
    rows = [stage_mask(ages, lo, hi) for _, lo, hi in LIFE_STAGES]
    return np.vstack(rows).astype(float)


def shape_bin_matrix(ages, stage_row, groups=None):
    """Equal-count age sub-bins inside one life stage. With `groups`, a bin is
    kept only if both groups are represented well enough for a within-bin
    difference to be estimable."""
    idx = np.where(stage_row)[0]
    empty = np.zeros((0, len(ages)))
    if len(idx) < SHAPE_BINS * SHAPE_BIN_MIN_N:
        return empty
    order = idx[np.argsort(ages[idx])]
    rows = []
    for chunk in np.array_split(order, SHAPE_BINS):
        if len(chunk) < SHAPE_BIN_MIN_N:
            continue
        if groups is not None:
            g = groups[chunk]
            if min((g == 0).sum(), (g == 1).sum()) < SHAPE_BIN_MIN_PER_GROUP:
                continue
        m = np.zeros(len(ages))
        m[chunk] = 1.0
        rows.append(m)
    if len(rows) < 2:
        return empty
    return np.vstack(rows)


def onesample_t(Mf, D):
    n = Mf @ np.ones(len(D))
    s = Mf @ D
    q = Mf @ (D * D)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = s / n
        v = (q / n - m * m) * np.where(n > 1, n / (n - 1), np.nan)
        t = np.where(v > 0, m / np.sqrt(v / n), np.nan)
    return t


def bin_means(Mf, values):
    n = Mf @ np.ones(len(values))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Mf @ values) / n


def cluster_masses(t):
    out = []
    sig = np.isfinite(t) & (np.abs(t) > CLUSTER_T)
    i = 0
    while i < len(t):
        if not sig[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and sig[j + 1] and np.sign(t[j + 1]) == np.sign(t[i]):
            j += 1
        out.append((i, j, float(np.abs(t[i:j + 1]).sum())))
        i = j + 1
    return out


def max_mass(t):
    return max((c[2] for c in cluster_masses(t)), default=0.0)


def blocked_signflip(rng, n, site_index):
    flip = np.ones(n)
    for idx in site_index:
        flip[idx] = rng.choice((-1.0, 1.0), size=len(idx))
    return flip


def blocked_age_shuffle(rng, n, site_index):
    order = np.arange(n)
    for idx in site_index:
        order[idx] = rng.permutation(idx)
    return order


def site_blocks(sites):
    return [np.where(sites == s)[0] for s in np.unique(sites)]


def count_p(null, observed, tail):
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if len(null) == 0 or not np.isfinite(observed):
        return np.nan
    hits = np.sum(null >= observed) if tail == 'upper' else np.sum(null <= observed)
    return float((hits + 1) / (len(null) + 1))


def fdr_within_stage(df, p_col, q_col, sig_col):
    df[q_col] = np.nan
    for stage_name, _, _ in LIFE_STAGES:
        idx = (df['life_stage'] == stage_name) & df[p_col].notna()
        if not idx.any():
            continue
        _, q, _, _ = multipletests(df.loc[idx, p_col], method='fdr_bh')
        df.loc[idx, q_col] = q
    df[sig_col] = df[q_col] < 0.05
    return df


def paired_analysis(df, pairs, out_dir, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    master = np.random.default_rng(RANDOM_SEED)
    rows = []

    for feature in FEATURE_DISPLAY:
        for region_a, region_b in pairs:
            ca, cb = f'{region_a}_{feature}', f'{region_b}_{feature}'
            if ca not in df.columns or cb not in df.columns:
                continue
            sub = collapse_to_subjects(df, df[ca].values - df[cb].values)
            D = sub['value'].values.astype(float)
            ages, sites = sub['age'].values, sub['site'].values
            blocks = site_blocks(sites)
            scale = D.std(ddof=1)
            if not np.isfinite(scale) or scale == 0:
                continue

            centres, W = sliding_windows(ages)
            S = stage_matrix(ages)
            B = {i: shape_bin_matrix(ages, S[i]) for i in range(len(LIFE_STAGES))}

            t_obs = onesample_t(W, D) if W.shape[0] else np.array([])
            obs_clusters = cluster_masses(t_obs) if len(t_obs) else []
            level_obs = bin_means(S, D)
            shape_obs = np.full(len(LIFE_STAGES), np.nan)
            for i, Bi in B.items():
                if Bi.shape[0] >= 2:
                    shape_obs[i] = np.nanstd(bin_means(Bi, D), ddof=1)

            rng = np.random.default_rng(master.integers(2 ** 32))
            mass_null = np.empty(N_PERM)
            level_null = np.empty((N_PERM, len(LIFE_STAGES)))
            shape_null = np.full((N_PERM, len(LIFE_STAGES)), np.nan)
            for k in range(N_PERM):
                flip = blocked_signflip(rng, len(D), blocks)
                Df = D * flip
                mass_null[k] = max_mass(onesample_t(W, Df)) if W.shape[0] else 0.0
                level_null[k] = bin_means(S, Df)

                Ds = D[blocked_age_shuffle(rng, len(D), blocks)]
                for i, Bi in B.items():
                    if Bi.shape[0] >= 2:
                        shape_null[k, i] = np.nanstd(bin_means(Bi, Ds), ddof=1)

            sig_windows = [(centres[i], centres[j], mass,
                            count_p(mass_null, mass, tail='upper'))
                           for (i, j, mass) in obs_clusters]
            p_cluster = min((w[3] for w in sig_windows), default=1.0)

            for i, (stage_name, _, _) in enumerate(LIFE_STAGES):
                rows.append({
                    'region_A': region_a, 'region_B': region_b,
                    'lobe': lobe_of(region_a),
                    'lobe_disp': lobe_disp(lobe_of(region_a)),
                    'pair': f'{region_disp(region_a)} vs {region_disp(region_b)}',
                    'hemisphere': hemisphere_of(region_a),
                    'feature': feature, 'feature_disp': feat_disp(feature),
                    'life_stage': stage_name, 'n_subjects': len(sub),
                    'mean_difference_raw': float(level_obs[i]),
                    'w_mean_offset': float(level_obs[i] / scale),
                    'p_level': count_p(np.abs(level_null[:, i]),
                                       abs(level_obs[i]), 'upper'),
                    'shape_stat': float(shape_obs[i] / scale),
                    'p_shape': count_p(shape_null[:, i], shape_obs[i], 'upper'),
                    'p_cluster': p_cluster, 'n_clusters': len(sig_windows),
                    'cluster_windows': '; '.join(
                        f'{a:.0f}-{b:.0f}y (mass={m:.1f}, p={p:.4f})'
                        for a, b, m, p in sig_windows),
                })
            print(f'  {region_disp(region_a):13s} vs {region_disp(region_b):13s} '
                  f'{feat_disp(feature):13s} dz(All)={level_obs[0] / scale:+.3f} '
                  f'p_clust={p_cluster:.4f}')

    res = pd.DataFrame(rows)
    if res.empty:
        print('  nothing computed')
        return res

    res = fdr_within_stage(res, 'p_level', 'q_level', 'sig_level')
    res = fdr_within_stage(res, 'p_shape', 'q_shape', 'sig_shape')
    res.to_csv(out_dir / f'{label}_table.csv', index=False)
    for stage_name, _, _ in LIFE_STAGES:
        sub = res[res['life_stage'] == stage_name]
        print(f'  [{stage_name:16s}] level={int(sub["sig_level"].sum()):3d}/{len(sub)}  '
              f'shape={int(sub["sig_shape"].sum()):3d}/{len(sub)}')
    return res


if __name__ == '__main__':
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    cohort = load_subjects([COHORT_CSV], healthy_only=True)
    print(f'Analysed cohort: {COHORT_CSV.name}  rows {len(cohort)}  subjects {cohort["subject"].nunique()}  '
          f'sites {cohort["site"].nunique()}')
    paired_analysis(cohort, HOMOLOGUES, OUT_BASE / 'lateralization', 'lateralization')
