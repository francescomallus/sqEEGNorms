"""Prepare the training and test files for the normative models.

Takes the region-averaged feature files, drops duplicated feature rows and recordings with a
poor FOOOF fit, adds the total resting-state time, checks the files against the master files
(subject overlap, diagnosis coverage, retained epochs) and writes the training variants (all
recordings, one per subject, eyes closed only, eyes open only). The master files are updated
with the quality measures fooof_r2_mean and rs_time_total.

Inputs:  koessler_avg_psd[_ICA]_{train,test}.csv (from region_average_psd.py)
         master files in --master_dir named training_with_duplicates.csv and test_with_duplicates.csv (used for the checks), and
         optionally training_without_duplicates.csv, test_without_duplicates.csv, training_ec.csv, training_eo.csv, test_ec.csv,
         test_eo.csv (a file that is absent is skipped). The user prepares them: the training and test sets are divided by
         the user, with no subject in both, and the files have the columns NEW_ID and diagnosis; an optional column
         Preprocessed_file_dir (path of the _prep.fif) lets the script check that the files exist
Outputs: <out_training>/{train,test}_{all,unique,ec,eo}[_ICA].csv and koessler_avg_psd[_ICA]_{train,test}.csv
         <out_master>/ the master files with the added quality columns

Usage:
    python prepare_training_files.py --region_avg_dir features --master_dir master_files \
        --out_master masterfiles --out_training train_test_files [--epoch_len 8] [--ica]
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Prepare the training and test files for the normative models")
parser.add_argument('--region_avg_dir', required=True, help="Directory with the region-averaged CSVs")
parser.add_argument('--master_dir', required=True, help="Directory with the original master files")
parser.add_argument('--out_master', required=True, help="Output directory for the updated master files")
parser.add_argument('--out_training', required=True, help="Output directory for the training files")
parser.add_argument('--epoch_len', type=int, default=8, help="Epoch length in seconds")
parser.add_argument('--ica', action='store_true', help="Use the ICA-preprocessed features")
args = parser.parse_args()

RUN_ICA = args.ica
ICA_TAG = '_ICA' if RUN_ICA else ''

MASTER_DIR = args.master_dir
REGION_AVG_DIR = args.region_avg_dir
OUT_MASTER = args.out_master
OUT_TRAINING = args.out_training

EPOCH_LEN = args.epoch_len
DUPLICATES = 'with'
FOOOF_R2_WARN = 0.80
FOOOF_R2_DROP = 0.60

for d in [OUT_MASTER, OUT_TRAINING]:
    os.makedirs(d, exist_ok=True)

print(f"{'=' * 80}")
print(f"DATASET PREPARATION — ICA={RUN_ICA}")
print(f"{'=' * 80}")


def normalize_site(site_name):
    """Remove whitespace and normalize site names."""
    if pd.isna(site_name):
        return site_name
    s = str(site_name)
    s = re.sub(r'\s+', '', s)
    return s.strip()


def dedupe_by_features(df, meta_n=13):
    """Drop rows with identical feature vectors, keeping first occurrence."""
    feat_cols = df.columns[meta_n:].tolist()
    n_before = len(df)
    df = df.drop_duplicates(subset=feat_cols, keep='first').reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"    [DEDUPE] Dropped {n_dropped} duplicate feature rows")
    return df


def check_no_subject_leakage(train_df, test_df, id_col='subject'):
    """Verify no subject appears in both train and test."""
    train_ids = set(train_df[id_col].unique())
    test_ids = set(test_df[id_col].unique())
    overlap = train_ids & test_ids
    if overlap:
        print(f"    [ERROR] {len(overlap)} subjects in BOTH train and test: "
              f"{sorted(list(overlap))[:10]}...")
        return False
    print(f"    [OK] No train/test subject leakage")
    return True


def check_nan_critical(df, cols, label=''):
    """Check critical columns for NaN values."""
    issues = []
    for col in cols:
        if col not in df.columns:
            issues.append(f"{col} MISSING from dataframe")
            continue
        n_nan = df[col].isna().sum()
        if n_nan > 0:
            issues.append(f"{col}: {n_nan} NaN ({100*n_nan/len(df):.1f}%)")
    if issues:
        for iss in issues:
            print(f"    [WARN] {label} {iss}")
        return False
    return True


def check_retention(df, label=''):
    """Check pct_retained > 0 for all rows."""
    bad = (df['pct_retained'].fillna(0) <= 0).sum()
    if bad > 0:
        print(f"    [WARN] {label} {bad} rows with pct_retained <= 0")
        return False
    print(f"    [OK] {label} All rows have pct_retained > 0")
    return True


def check_fooof_quality(df, warn_thresh=0.80, drop_thresh=None, label=''):
    """Flag or drop subjects with poor FOOOF fits."""
    if 'fooof_r2_mean' not in df.columns:
        print(f"    [WARN] {label} fooof_r2_mean column missing")
        return df

    r2 = df['fooof_r2_mean']
    n_below_warn = (r2 < warn_thresh).sum()
    if n_below_warn > 0:
        print(f"    [WARN] {label} {n_below_warn} rows with fooof_r2_mean < {warn_thresh}")

    if drop_thresh is not None:
        n_drop = (r2 < drop_thresh).sum()
        if n_drop > 0:
            print(f"    [DROP] {label} Removing {n_drop} rows with fooof_r2_mean < {drop_thresh}")
            df = df[r2 >= drop_thresh].reset_index(drop=True)
        else:
            print(f"    [OK] {label} No rows below drop threshold ({drop_thresh})")

    return df


def check_diagnosis_coverage(df, master_df, label=''):
    """Verify all master diagnoses are represented."""
    if 'diagnosis' not in master_df.columns:
        return True
    master_diags = set(master_df['diagnosis'].dropna().unique())
    data_diags = set(df['diagnosis'].dropna().unique())
    missing = master_diags - data_diags
    if missing:
        print(f"    [WARN] {label} {len(missing)} diagnoses missing from data: "
              f"{sorted(missing)}")
        return False
    print(f"    [OK] {label} All {len(master_diags)} diagnoses represented")
    return True


def apply_site_fixes(df):
    """Normalize site names and apply known fixes."""
    if 'site' not in df.columns:
        return df

    df = df.copy()
    df['site'] = df['site'].apply(normalize_site)


    fixes = {
        "ds004577_unknown":
            "NeurodevelopmentResearchUnit,UniversidadNacionalAutonomadeMexico_unknown",
        "UniversityofPittsburghSchoolofMedicine_ElektaNeuromagVectorview":
            "UniversityofPittsburghSchoolofMedicine_ElektaNeuromagVectorviewwithEasycapcap",
    }
    for old, new in fixes.items():
        df.loc[df['site'] == old, 'site'] = new

    return df


def validate_preprocessed_files(master_df, file_col='Preprocessed_file_dir', id_col='NEW_ID'):
    """Check that preprocessed files referenced in master exist on disk."""
    if file_col not in master_df.columns:
        print(f"    [SKIP] Column '{file_col}' not in master — skipping file validation")
        return []

    missing = []
    for _, row in master_df.iterrows():
        path = row.get(file_col)
        subj = row.get(id_col)
        if not path or not isinstance(path, str) or not os.path.exists(path):
            missing.append((subj, path))
        elif os.path.getsize(path) == 0:
            missing.append((subj, f"{path} (0 bytes)"))

    if missing:
        print(f"    [WARN] {len(missing)} subjects have missing/empty preprocessed files")
        for subj, path in missing[:5]:
            print(f"           {subj}: {path}")
        if len(missing) > 5:
            print(f"           ... and {len(missing)-5} more")
    else:
        print(f"    [OK] All preprocessed files exist and are non-empty")

    return missing


print("\n" + "=" * 80)
print(f"STEP 1: Loading region-averaged data (ICA={RUN_ICA})")
print("=" * 80)

region_avg = {}
for split in ['train', 'test']:

    if RUN_ICA:
        csv_name = f'koessler_avg_psd_ICA_{split}.csv'
    else:
        csv_name = f'koessler_avg_psd_{split}.csv'

    csv_path = os.path.join(REGION_AVG_DIR, csv_name)
    if not os.path.isfile(csv_path):
        print(f"  [ERROR] File not found: {csv_path}")
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, low_memory=False)


    df['subject'] = df['subject'].astype(str).str.strip().str.upper()
    df['eyes'] = df['eyes'].astype(str).str.strip().str.lower()
    df['age'] = df['age'].round()


    df['rs_time_total'] = df['og_epochs'] * EPOCH_LEN


    df = apply_site_fixes(df)


    df = dedupe_by_features(df)


    check_retention(df, label=split.upper())


    df = check_fooof_quality(df, warn_thresh=FOOOF_R2_WARN,
                             drop_thresh=FOOOF_R2_DROP, label=split.upper())


    check_nan_critical(df, ['fooof_r2_mean', 'pct_retained', 'diagnosis', 'age', 'sex', 'site'],
                       label=split.upper())

    df = df.sort_values('subject').reset_index(drop=True)
    region_avg[split] = df


    r2 = df['fooof_r2_mean'].dropna()
    print(f"\n  [{split.upper()}] Summary:")
    print(f"    Rows: {len(df)}, Subjects: {df['subject'].nunique()}, "
          f"Diagnoses: {df['diagnosis'].nunique()}")
    print(f"    Eyes: {df['eyes'].value_counts().to_dict()}")
    print(f"    fooof_r2_mean:  mean={r2.mean():.3f}, std={r2.std():.3f}, "
          f"min={r2.min():.3f}, max={r2.max():.3f}")
    print(f"    rs_time_total:  {df['rs_time_total'].min():.0f}–{df['rs_time_total'].max():.0f}s")
    print(f"    pct_retained:   {df['pct_retained'].min():.2f}–{df['pct_retained'].max():.2f}")


print(f"\n  --- Cross-set checks ---")
check_no_subject_leakage(region_avg['train'], region_avg['test'])


print("\n" + "=" * 80)
print("STEP 2: Validating against original master files")
print("=" * 80)

masters = {}
for split, mfile in [('train', f'training_{DUPLICATES}_duplicates.csv'),
                      ('test', f'test_{DUPLICATES}_duplicates.csv')]:
    mpath = os.path.join(MASTER_DIR, mfile)
    if os.path.isfile(mpath):
        mdf = pd.read_csv(mpath, low_memory=False)
        mdf['NEW_ID'] = mdf['NEW_ID'].astype(str).str.strip().str.upper()
        masters[split] = mdf

        print(f"\n  [{split.upper()}] Master: {len(mdf)} rows, "
              f"{mdf['NEW_ID'].nunique()} subjects")


        check_diagnosis_coverage(region_avg[split], mdf, label=split.upper())


        master_ids = set(mdf['NEW_ID'].unique())
        data_ids = set(region_avg[split]['subject'].unique())
        missing_from_data = master_ids - data_ids
        extra_in_data = data_ids - master_ids
        if missing_from_data:
            print(f"    [INFO] {len(missing_from_data)} master subjects not in region-averaged data")
        if extra_in_data:
            print(f"    [WARN] {len(extra_in_data)} subjects in data but not in master")


        validate_preprocessed_files(mdf)
    else:
        print(f"  [SKIP] Master file not found: {mpath}")


if 'train' in masters and 'test' in masters:
    train_ids = set(masters['train']['NEW_ID'].unique())
    test_ids = set(masters['test']['NEW_ID'].unique())
    overlap = train_ids & test_ids
    if overlap:
        print(f"\n    [ERROR] {len(overlap)} subjects overlap between master train/test!")
    else:
        print(f"\n    [OK] No overlap between master train/test")


print("\n" + "=" * 80)
print(f"STEP 3: Creating training file variants (ICA={RUN_ICA})")
print("=" * 80)

def save_variant(df, name, out_dir):
    """Save a dataframe variant and print summary."""
    path = os.path.join(out_dir, f'{name}.csv')
    df.to_csv(path, index=False)
    n_diag = df['diagnosis'].nunique() if 'diagnosis' in df.columns else '?'
    print(f"    {name}: {len(df)} rows, {df['subject'].nunique()} subjects, "
          f"{n_diag} diagnoses → {os.path.basename(path)}")
    return path

for split in ['train', 'test']:
    df = region_avg[split]
    print(f"\n  --- {split.upper()} ---")


    save_variant(df, f'{split}_all{ICA_TAG}', OUT_TRAINING)


    eyes_rank = df['eyes'].map({'eo': 0, 'ec': 1}).fillna(2).astype(int)
    df_unique = (df.assign(_rank=eyes_rank)
                   .sort_values(['subject', '_rank'])
                   .drop_duplicates(subset='subject', keep='first')
                   .drop(columns='_rank')
                   .reset_index(drop=True))
    save_variant(df_unique, f'{split}_unique{ICA_TAG}', OUT_TRAINING)


    df_ec = df[df['eyes'] == 'ec'].reset_index(drop=True)
    save_variant(df_ec, f'{split}_ec{ICA_TAG}', OUT_TRAINING)


    df_eo = df[df['eyes'] == 'eo'].reset_index(drop=True)
    save_variant(df_eo, f'{split}_eo{ICA_TAG}', OUT_TRAINING)


    save_variant(df, f'koessler_avg_psd{ICA_TAG}_{split}', OUT_TRAINING)


    if len(df_ec) + len(df_eo) != len(df):
        print(f"    [WARN] EC({len(df_ec)}) + EO({len(df_eo)}) != ALL({len(df)})")
    else:
        print(f"    [OK] EC + EO = ALL ({len(df)})")


print("\n" + "=" * 80)
print("STEP 4: Updating master files with quality metrics")
print("=" * 80)


avg_all = pd.concat([region_avg['train'], region_avg['test']], ignore_index=True)

quality_cols = ['subject', 'eyes', 'fooof_r2_mean', 'rs_time_total',
                'pct_retained', 'og_epochs', 'total_epochs', 'n_epochs']
lookup = (avg_all[[c for c in quality_cols if c in avg_all.columns]]
          .drop_duplicates(subset=['subject', 'eyes'], keep='first'))

master_files = [
    'training_with_duplicates.csv',
    'training_without_duplicates.csv',
    'test_with_duplicates.csv',
    'test_without_duplicates.csv',
    'training_ec.csv',
    'training_eo.csv',
    'test_ec.csv',
    'test_eo.csv',
]

eyes_map = {'open': 'eo', 'closed': 'ec', 'eo': 'eo', 'ec': 'ec'}

for fname in master_files:
    src_path = os.path.join(MASTER_DIR, fname)
    if not os.path.isfile(src_path):
        print(f"  [SKIP] {fname}")
        continue

    mdf = pd.read_csv(src_path, low_memory=False)
    mdf['NEW_ID'] = mdf['NEW_ID'].astype(str).str.strip().str.upper()
    n_before = len(mdf)


    if 'eyes' in mdf.columns:
        mdf['_eyes_merge'] = (mdf['eyes'].astype(str).str.strip().str.lower()
                              .map(eyes_map)
                              .fillna(mdf['eyes'].astype(str).str.strip().str.lower()))
    elif 'ec' in fname:
        mdf['_eyes_merge'] = 'ec'
    elif 'eo' in fname:
        mdf['_eyes_merge'] = 'eo'
    else:
        mdf['_eyes_merge'] = 'unknown'


    for col in ['fooof_r2_mean', 'rs_time_total']:
        if col in mdf.columns:
            mdf.drop(columns=[col], inplace=True)


    mdf = mdf.merge(
        lookup.rename(columns={'subject': 'NEW_ID', 'eyes': '_eyes_merge'}),
        on=['NEW_ID', '_eyes_merge'],
        how='left',
        suffixes=('', '_new')
    )


    for col in ['pct_retained', 'og_epochs', 'total_epochs', 'n_epochs']:
        new_col = f'{col}_new'
        if new_col in mdf.columns:
            mdf[col] = mdf[col].fillna(mdf[new_col])
            mdf.drop(columns=[new_col], inplace=True)

    mdf.drop(columns=['_eyes_merge'], inplace=True)


    mdf = apply_site_fixes(mdf)


    out_path = os.path.join(OUT_MASTER, fname)
    mdf.to_csv(out_path, index=False)
    matched = mdf['fooof_r2_mean'].notna().sum()
    print(f"  [SAVED] {fname}: {n_before} rows, {matched}/{n_before} matched → "
          f"{os.path.basename(out_path)}")


print("\n" + "=" * 80)
print(f"STEP 5: Final validation (ICA={RUN_ICA})")
print("=" * 80)

for split in ['train', 'test']:
    df_all = pd.read_csv(os.path.join(OUT_TRAINING, f'{split}_all{ICA_TAG}.csv'))
    df_ec = pd.read_csv(os.path.join(OUT_TRAINING, f'{split}_ec{ICA_TAG}.csv'))
    df_eo = pd.read_csv(os.path.join(OUT_TRAINING, f'{split}_eo{ICA_TAG}.csv'))
    df_uniq = pd.read_csv(os.path.join(OUT_TRAINING, f'{split}_unique{ICA_TAG}.csv'))

    print(f"\n  [{split.upper()}]")
    print(f"    ALL:    {len(df_all):>6} rows, {df_all['subject'].nunique():>5} subjects")
    print(f"    EC:     {len(df_ec):>6} rows, {df_ec['subject'].nunique():>5} subjects")
    print(f"    EO:     {len(df_eo):>6} rows, {df_eo['subject'].nunique():>5} subjects")
    print(f"    UNIQUE: {len(df_uniq):>6} rows, {df_uniq['subject'].nunique():>5} subjects")


    ec_eo_sum = len(df_ec) + len(df_eo)
    status = 'OK' if ec_eo_sum == len(df_all) else 'MISMATCH'
    print(f"    EC + EO = {ec_eo_sum} vs ALL = {len(df_all)}: {status}")


    n_subj_all = df_all['subject'].nunique()
    status = 'OK' if len(df_uniq) == n_subj_all else 'MISMATCH'
    print(f"    UNIQUE rows ({len(df_uniq)}) == unique subjects in ALL ({n_subj_all}): {status}")


    for col in ['fooof_r2_mean', 'rs_time_total', 'pct_retained', 'age', 'sex', 'site']:
        n_nan = df_all[col].isna().sum() if col in df_all.columns else -1
        if n_nan > 0:
            print(f"    [WARN] {col}: {n_nan} NaN in {split}_all{ICA_TAG}")
        elif n_nan == -1:
            print(f"    [WARN] {col}: column missing in {split}_all{ICA_TAG}")


    for name, sub_df in [('EC', df_ec), ('EO', df_eo)]:
        dupes = sub_df['subject'].duplicated().sum()
        if dupes > 0:
            print(f"    [WARN] {name} has {dupes} duplicate subject rows")


df_train_final = pd.read_csv(os.path.join(OUT_TRAINING, f'train_all{ICA_TAG}.csv'))
df_test_final = pd.read_csv(os.path.join(OUT_TRAINING, f'test_all{ICA_TAG}.csv'))
check_no_subject_leakage(df_train_final, df_test_final)


print("\n" + "=" * 80)
print("PIPELINE COMPLETE")
print("=" * 80)
print(f"""
  ICA: {RUN_ICA}

  Training files:          {OUT_TRAINING}/
    ├── {{split}}_all{ICA_TAG}.csv            (EO + EC combined)
    ├── {{split}}_ec{ICA_TAG}.csv             (eyes closed only)
    ├── {{split}}_eo{ICA_TAG}.csv             (eyes open only)
    ├── {{split}}_unique{ICA_TAG}.csv         (one per subject, EO preferred)
    └── koessler_avg_psd{ICA_TAG}_{{split}}.csv  (backward-compatible)

  Updated master files:    {OUT_MASTER}/
    ├── training_with_duplicates.csv
    ├── training_without_duplicates.csv
    ├── test_with_duplicates.csv
    ├── test_without_duplicates.csv
    ├── training_ec.csv / training_eo.csv
    └── test_ec.csv / test_eo.csv

  Quality columns for GAMLSS:
    - fooof_r2_mean    (mean FOOOF R² across regions)
    - rs_time_total    (og_epochs × {EPOCH_LEN}s)
    - pct_retained     (fraction of epochs retained)

""")
