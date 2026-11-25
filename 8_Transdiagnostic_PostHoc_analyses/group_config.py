"""Shared configuration and data loading for the group comparisons and classifiers."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


@dataclass
class Config:
    """Settings of the group comparisons."""

    ZSCORES_DIR: str = ""
    META_CSV: str = ""
    OUTPUT_DIR: Path = Path(".")
    COMBINED_CSV_PATH: Path = Path('.')
    FILE_SUFFIX: str = "_SHASH_zscores.csv"
    MIN_N_PER_GROUP: int = 10
    POOLING_STAT: str = 'mean'

    REFERENCE_LABELS: List[str] = field(default_factory=lambda: ['control', 'no_diagnosis', 'reference'])
    REFERENCE_DISPLAY: str = 'Reference'
    REFERENCE_COLOR: str = '#888888'

    DIAGNOSTIC_ORDER: List[str] = field(default_factory=lambda: [
        'Reference', 'ADHD', 'ASD', 'Alzheimer', 'FTD', 'Anxiety', 'PTSD'
    ])

    DIAGNOSIS_MAP: Dict[str, str] = field(default_factory=lambda: {
        'reference': 'Reference',
        'adhd': 'ADHD', 'asd': 'ASD',
        'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD',
        'anxiety': 'Anxiety', 'ptsd': 'PTSD'
    })

    WITHIN_CATEGORY_PAIRS: Dict[str, Tuple[str, str]] = field(default_factory=lambda: {
        'Neurodevelopmental': ('ADHD', 'ASD'),
        'Neurocognitive': ('Alzheimer', 'FTD'),
        'Psychiatric': ('Anxiety', 'PTSD')
    })

    FEATURE_ORDER: List[str] = field(default_factory=lambda: [
        'paf',
        'oneoverf',
        'oneoverfintercept',
        'delta_db', 'theta_db', 'alpha_db', 'beta_db', 'gamma_db',
        'theta_beta_ratio_log',
        'theta_alpha_ratio_log',
        'fast_slow_ratio_log',
    ])

    FEATURE_DISPLAY: Dict[str, str] = field(default_factory=lambda: {
        'delta_db': 'δ',
        'theta_db': 'θ',
        'alpha_db': '⍺',
        'beta_db': 'β',
        'gamma_db': 'γ',
        'paf': 'PAF',
        'oneoverf': '1/fs',
        'oneoverfintercept': '1/fi',
        'theta_beta_ratio_log': 'θ/β',
        'theta_alpha_ratio_log': 'θ/⍺',
        'fast_slow_ratio_log': 'f/s',
    })

    DPI_PNG: int = 600
    DPI_DISPLAY: int = 300
    FIGURE_FACECOLOR: str = 'white'


def load_real_data(config: Config):
    if os.path.exists(config.COMBINED_CSV_PATH):
        print(f"📂 Loading pre-computed data from: {config.COMBINED_CSV_PATH}")


        needed_cols = ['subject', 'diagnosis', 'feature', 'z', 'age', 'sex', 'eyes', 'site', 'region']

        header = pd.read_csv(config.COMBINED_CSV_PATH, nrows=0)
        header.columns = [c.strip().lower() for c in header.columns]
        usecols = [c for c in needed_cols if c in header.columns]
        dtype_map = {
            'subject': 'str', 'diagnosis': 'str', 'feature': 'str',
            'sex': 'str', 'eyes': 'str', 'site': 'str', 'region': 'str',
            'z': 'float32', 'age': 'float32',
        }
        dtypes = {c: dtype_map.get(c, 'str') for c in usecols}
        df = pd.read_csv(config.COMBINED_CSV_PATH, usecols=usecols,
                         dtype=dtypes, low_memory=True)
        df.columns = [c.strip().lower() for c in df.columns]
        df['diagnosis'] = df['diagnosis'].astype(str).str.strip().str.lower()
        df['feature'] = df['feature'].astype(str).str.strip().str.lower()
        df['z'] = pd.to_numeric(df['z'], errors='coerce')
        print(f"✔️ Loaded {len(df):,} rows  ({df.memory_usage(deep=True).sum()/1e6:.0f} MB)")
        return df
    raise FileNotFoundError(f"{config.COMBINED_CSV_PATH} not found; run diagnoses_zscore_table.py first")


def compute_subject_averaged_zscores(df: pd.DataFrame, stat: str = 'mean',
                                      config: Config = None) -> pd.DataFrame:
    print(f"📊 Computing subject-averaged z-scores (stat={stat})...")
    agg_func = 'mean' if stat == 'mean' else 'median'
    avg_df = (
        df.groupby(['subject', 'diagnosis', 'feature'], as_index=False, observed=True)
        .agg({
            'z': agg_func,
            'age': 'first',
            'sex': 'first',
            'eyes': 'first',
            'site': 'first'
        })
    )
    avg_df.rename(columns={'z': 'z_avg'}, inplace=True)
    avg_df['diagnosis_display'] = avg_df['diagnosis'].map(config.DIAGNOSIS_MAP)
    print(f"✔️ Created {len(avg_df):,} averaged observations")
    avg_df['region'] = 'all_avg'
    return avg_df


def make_config(zscore_table, out_dir):
    return Config(COMBINED_CSV_PATH=Path(zscore_table), OUTPUT_DIR=Path(out_dir))


def load_data(config):
    """Subject-level z-scores and the long table of all recordings."""
    df = load_real_data(config)
    if df.empty:
        raise RuntimeError("Could not load data.")
    needed_cols = ['diagnosis', 'feature', 'subject', 'sex', 'eyes', 'site', 'region']
    df['region'] = 'all'

    for col in needed_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')

    raw_df = df
    raw_df['diagnosis_display'] = (
        raw_df['diagnosis'].map(config.DIAGNOSIS_MAP).astype('category')
    )

    avg_df = compute_subject_averaged_zscores(
        df, stat=config.POOLING_STAT, config=config
    )

    features = [f for f in config.FEATURE_ORDER if f in avg_df['feature'].unique()]
    print(f"📊 Available features ({len(features)}): {features}")

    return raw_df, avg_df, features
