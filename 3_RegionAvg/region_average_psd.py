"""Assemble channel-wise PSD features into training and test sets and average them by cortical region.

Channel-wise features of every diagnostic group (from psd_features.py) are joined with the
epoch retention summaries (from epoching.py) and restricted to the subjects of the training and
test master files. Channels of each recording system (EGI HydroCel-128, BioSemi-64, standard 10-20)
are mapped to the nearest electrode of the Koessler atlas; features are
averaged over the channels mapped to each atlas electrode and then over the electrodes of each
anatomical structure (region).

Inputs:  <project_root>/<diagnosis>/<EC|EO>_epochs_<epoch_len>s[_ICA]/features/psd_2s_welch/PSD_avg_<ec|eo>.csv
         <project_root>/<diagnosis>/<EC|EO>_epochs_<epoch_len>s[_ICA]/epoch_lengths_summary.csv
         training and test master CSVs with the columns NEW_ID and diagnosis. The division of the recordings into
         a training and a test set is made by the user, who supplies the two master files (the subjects of the two
         files must not overlap). Channel names must be those of the MNE standard montages biosemi64,
         standard_1020 or GSN-HydroCel-128.
         the Koessler electrode table (--atlas): one row per 10-10 electrode with the columns Labels, MNI_x, MNI_y, MNI_z and
         Anatomical Structure, taken from the paper cited below; it is not distributed with this repository
Atlas: Koessler, L. et al. Automated cortical projection of EEG sensors: Anatomical correlation via the international 10-10 system. NeuroImage 46, 64-72 (2009). https://doi.org/10.1016/j.neuroimage.2010.04.026

Outputs: <out_dir>/{train,test}_channelwise_psd[_ICA].csv
         <out_dir>/koessler_avg_psd[_ICA]_{train,test}.csv

Usage:
    python region_average_psd.py --project_root /path/to/project --train_master training.csv \
        --test_master test.csv --atlas koessler_electrodes.csv --out_dir /path/to/features [--epoch_len 8] [--ica]
"""

import argparse
import os
from collections import defaultdict

import mne
import numpy as np
import pandas as pd

METHOD = 'welch'

META_COLS = ['subject', 'sex', 'age', 'site', 'montage', 'n_channels', 'rs_time',
             'n_epochs', 'eyes', 'pct_retained', 'total_epochs', 'og_epochs', 'diagnosis']


def dataset_split(master_mstr_df, base_dir, epoch_len, ica_tag):
    master = master_mstr_df.copy()
    master['NEW_ID'] = master['NEW_ID'].astype(str).str.strip().str.upper()
    valid_ids = set(master['NEW_ID'].unique())

    all_dfs = []
    for diag in master['diagnosis'].unique():
        parts = []

        ec_dir = os.path.join(base_dir, diag, f'EC_epochs_{epoch_len}s{ica_tag}')
        ec_path = os.path.join(ec_dir, 'features', f'psd_2s_{METHOD}', 'PSD_avg_ec.csv')
        ec_epoch_path = os.path.join(ec_dir, 'epoch_lengths_summary.csv')

        if os.path.isfile(ec_path):
            ec_df = pd.read_csv(ec_path)
            ec_df['subject'] = ec_df['subject'].astype(str).str.strip().str.upper()
            ec_df['eyes'] = 'ec'
            if os.path.isfile(ec_epoch_path):
                ec_epoch = pd.read_csv(ec_epoch_path)
                ec_epoch['subject'] = ec_epoch['subject'].astype(str).str.strip().str.upper()
                summary_ec = (
                    ec_epoch
                    .sort_values('pct_retained', ascending=False)
                    .drop_duplicates(subset='subject')
                    [['subject', 'pct_retained', 'total_epochs', 'og_epochs']]
                )
                ec_df = ec_df.merge(summary_ec, on='subject', how='left', validate='many_to_one')
            parts.append(ec_df)
        else:
            print(f"Warning: missing {ec_path}")

        eo_dir = os.path.join(base_dir, diag, f'EO_epochs_{epoch_len}s{ica_tag}')
        eo_path = os.path.join(eo_dir, 'features', f'psd_2s_{METHOD}', 'PSD_avg_eo.csv')
        eo_epoch_path = os.path.join(eo_dir, 'epoch_lengths_summary.csv')

        if os.path.isfile(eo_path):
            eo_df = pd.read_csv(eo_path)
            eo_df['subject'] = eo_df['subject'].astype(str).str.strip().str.upper()
            eo_df['eyes'] = 'eo'
            if os.path.isfile(eo_epoch_path):
                eo_epoch = pd.read_csv(eo_epoch_path)
                eo_epoch['subject'] = eo_epoch['subject'].astype(str).str.strip().str.upper()
                summary_eo = (
                    eo_epoch
                    .sort_values('pct_retained', ascending=False)
                    .drop_duplicates(subset='subject')
                    [['subject', 'pct_retained', 'total_epochs', 'og_epochs']]
                )
                eo_df = eo_df.merge(summary_eo, on='subject', how='left', validate='many_to_one')
            parts.append(eo_df)
        else:
            print(f"Warning: missing {eo_path}")

        if parts:
            combo = pd.concat(parts, ignore_index=True)
            combo = combo.assign(diagnosis=diag)
            all_dfs.append(combo)
        else:
            print(f"Warning: no EC/EO data found for diagnosis '{diag}'")

    if not all_dfs:
        return pd.DataFrame(), pd.DataFrame()

    pre_clean = pd.concat(all_dfs, ignore_index=True)

    # Keep only subjects of the master file, and recordings with a positive fraction of retained epochs
    filtered = pre_clean[pre_clean['subject'].isin(valid_ids)].copy()
    filtered = filtered[filtered['pct_retained'].fillna(0) > 0].reset_index(drop=True)

    retained_subjects = set(filtered['subject'].unique())
    missing = valid_ids - retained_subjects
    if missing:
        sample = sorted(list(missing))[:10]
        for s in sample:
            print(f"Warning: master subject {s} has no retained rows after cleaning.")
        if len(missing) > 10:
            print(f"...and {len(missing)-10} more missing master subjects.")

    return pre_clean, filtered


def montage_to_df(montage):
    """Extract channel positions from an MNE montage into a pandas DataFrame."""
    pos_dict = montage.get_positions()['ch_pos']
    pos_list = [(ch, pos[0], pos[1], pos[2]) for ch, pos in pos_dict.items()]
    return pd.DataFrame(pos_list, columns=['channel', 'x', 'y', 'z'])


def remap_to_standard(df_egi, df_standard):
    """Map each channel of a montage to the nearest channel of a reference montage (Euclidean distance)."""
    remapped_egi = {}
    distances = {}

    standard_coords = df_standard[['x', 'y', 'z']].to_numpy()
    standard_channels = df_standard['channel'].to_list()

    for idx, row in df_egi.iterrows():
        egi_channel = row['channel']
        egi_coord = np.array([row['x'], row['y'], row['z']])
        dists = np.linalg.norm(standard_coords - egi_coord, axis=1)
        min_idx = np.nanargmin(dists)
        remapped_channel = standard_channels[min_idx]
        remapped_egi[egi_channel] = remapped_channel
        distances[egi_channel] = dists[min_idx]

    return remapped_egi, distances


def aggregate_psd_two_stage(psd_df, mapping_df, atlas_df, meta_cols=None):
    """Average channel features per atlas electrode, then per anatomical structure."""
    if meta_cols is None:
        meta_cols = [c for c in psd_df.columns if not any('_' in c for c in [c])]

    feat_ch = [c for c in psd_df.columns if c not in meta_cols]
    features = sorted({c.rsplit('_', 1)[0] for c in feat_ch})

    # First stage: atlas electrode x feature
    std_feat = {}
    for _, row in mapping_df.iterrows():
        std = row['standard_channel']
        all_ch = set(row.get('koess', []) + row.get('1020', []) + row.get('biosemi', []))
        if not all_ch:
            continue
        for feat in features:
            cols = [f"{feat}_{ch}" for ch in all_ch if f"{feat}_{ch}" in psd_df.columns]
            cols = [c for c in cols if not psd_df[c].isna().all()]
            if not cols:
                continue
            std_feat[f"{std}_{feat}"] = psd_df[cols].mean(axis=1, skipna=True)
    std_feat_df = pd.DataFrame(std_feat, index=psd_df.index)

    region_map = atlas_df.groupby('Anatomical Structure')['channel'].unique().to_dict()

    # Second stage: region x feature
    region_feat = {}
    for region, std_list in region_map.items():
        for feat in features:
            cols = [f"{std}_{feat}" for std in std_list if f"{std}_{feat}" in std_feat_df.columns]
            if not cols:
                continue
            region_feat[f"{region}_{feat}"] = std_feat_df[cols].mean(axis=1, skipna=True)

    meta = psd_df[meta_cols].copy()
    avg_psd_df = pd.concat([meta, pd.DataFrame(region_feat, index=psd_df.index)], axis=1)

    r2_cols = [c for c in region_feat if 'fooof_r2' in c]
    if r2_cols:
        avg_psd_df['fooof_r2_mean'] = avg_psd_df[r2_cols].mean(axis=1)

    # Subject-level mean of the per-channel FOOOF fit quality (not a spatial feature)
    quality_prefixes = ['fooof_r2']
    for prefix in quality_prefixes:
        q_cols = [c for c in psd_df.columns if c.startswith(prefix) and c not in meta_cols]
        if q_cols:
            avg_psd_df[f'{prefix}_mean'] = psd_df[q_cols].mean(axis=1)

    return avg_psd_df


def sorted_by_subject(df):
    new_order = [c for c in META_COLS if c in df.columns] + [c for c in df.columns if c not in META_COLS]
    return df[new_order].sort_values(by='subject', ascending=True).reset_index(drop=True).copy()


def main():
    parser = argparse.ArgumentParser(description="Region-averaged PSD features for the training and test sets")
    parser.add_argument('--project_root', required=True, help="Directory containing one folder per diagnosis")
    parser.add_argument('--train_master', required=True, help="Training master CSV (NEW_ID, diagnosis)")
    parser.add_argument('--test_master', required=True, help="Test master CSV (NEW_ID, diagnosis)")
    parser.add_argument('--atlas', required=True, help="Koessler electrode table (Labels, MNI_x, MNI_y, MNI_z, Anatomical Structure)")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    parser.add_argument('--epoch_len', type=int, default=8, help="Epoch length in seconds")
    parser.add_argument('--ica', action='store_true', help="Use the features of the ICA-preprocessed epochs")
    args = parser.parse_args()

    ica_tag = '_ICA' if args.ica else ''

    train_mstr_df = pd.read_csv(args.train_master, low_memory=False)
    test_mstr_df = pd.read_csv(args.test_master, low_memory=False)
    print(f"Training rows: {len(train_mstr_df)}, Test rows: {len(test_mstr_df)}")
    print(f"Training subjects: {len(train_mstr_df['NEW_ID'].unique())}, Test subjects: {len(test_mstr_df['NEW_ID'].unique())}")

    _, filtered_train_df = dataset_split(train_mstr_df, args.project_root, args.epoch_len, ica_tag)
    print(f"[TRAIN POST-CLEAN] rows={len(filtered_train_df)}, unique_subjects={len(filtered_train_df['subject'].unique())}")
    _, filtered_test_df = dataset_split(test_mstr_df, args.project_root, args.epoch_len, ica_tag)
    print(f"[TEST POST-CLEAN] rows={len(filtered_test_df)}, unique_subjects={len(filtered_test_df['subject'].unique())}")

    all_sets = {'train': sorted_by_subject(filtered_train_df), 'test': sorted_by_subject(filtered_test_df)}

    os.makedirs(args.out_dir, exist_ok=True)
    for split, psd_df in all_sets.items():
        psd_df.to_csv(os.path.join(args.out_dir, f"{split}_channelwise_psd{ica_tag}.csv"), index=False)

    df_biosemi = montage_to_df(mne.channels.make_standard_montage('biosemi64'))
    df_1020 = montage_to_df(mne.channels.make_standard_montage('standard_1020'))
    df_egi = montage_to_df(mne.channels.make_standard_montage('GSN-HydroCel-128'))

    # Atlas electrode coordinates: mean of the MNI, SPINV and Talairach coordinates, in metres
    atlas_df = pd.read_csv(args.atlas)
    atlas_df['x'] = atlas_df[['MNI_x', 'SPINV_x', 'Talairach x']].mean(axis=1)/1000
    atlas_df['y'] = atlas_df[['MNI_y', 'SPINV_y', 'Talairach y']].mean(axis=1)/1000
    atlas_df['z'] = atlas_df[['MNI_z', 'SPINV_z', 'Talairach z']].mean(axis=1)/1000
    atlas_df['channel'] = atlas_df['Labels']

    remapped_koess, _ = remap_to_standard(df_egi, atlas_df)
    remapped_koess2, _ = remap_to_standard(df_biosemi, atlas_df)
    remapped_koess3, _ = remap_to_standard(df_1020, atlas_df)

    group_koess = defaultdict(list)
    group_biosemi = defaultdict(list)
    group_1020 = defaultdict(list)

    for egi, std in remapped_koess.items():
        group_koess[std].append(egi)
    for egi, std in remapped_koess2.items():
        group_biosemi[std].append(egi)
    for egi, std in remapped_koess3.items():
        group_1020[std].append(egi)

    # For each atlas electrode, the channels of each montage that map to it
    mapping_df = pd.DataFrame({'standard_channel': atlas_df['channel']})
    mapping_df['koess'] = mapping_df['standard_channel'].map(lambda s: group_koess.get(s, []))
    mapping_df['biosemi'] = mapping_df['standard_channel'].map(lambda s: group_biosemi.get(s, []))
    mapping_df['1020'] = mapping_df['standard_channel'].map(lambda s: group_1020.get(s, []))

    for split, psd_df in all_sets.items():
        print(f"\nProcessing {split} set with {len(psd_df)} rows")

        avg_psd = aggregate_psd_two_stage(psd_df, mapping_df, atlas_df, meta_cols=META_COLS)
        avg_psd['age'] = avg_psd['age'].round()

        output_path = os.path.join(args.out_dir, f"koessler_avg_psd{ica_tag}_{split}.csv")

        if split == 'test':
            print(avg_psd.drop_duplicates(subset='subject').diagnosis.value_counts())
        avg_psd = avg_psd.sort_values(by='subject', ascending=True).reset_index(drop=True).copy()
        avg_psd.to_csv(output_path, index=False)
        print(f"Saved {split} dataset to {output_path}")


if __name__ == "__main__":
    main()
