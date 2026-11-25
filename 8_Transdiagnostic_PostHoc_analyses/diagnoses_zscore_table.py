"""Assemble the z-scores of all diagnostic groups into one long table.

Reads the z-score files written by zscores.py for each diagnostic group (and for the reference
group, control and no_diagnosis pooled), attaches age, sex, eyes and site from the held-out metadata and writes
one row per subject, recording, region and feature.

Inputs:  <zscores_dir>/<diagnosis>/<diagnosis>_<region>_<feature>_SHASH_zscores.csv (BY_DIAG folder of stage 5)
         the held-out metadata CSV (test_all_clean.csv)
Outputs: <out_dir>/tables/all_diags_zscores_allrows.csv and all_diags_zscores_unique.csv (one recording per subject,
         eyes closed preferred)

Usage:
    python diagnoses_zscore_table.py --zscores_dir 5_Z_scores_calculation/zscores/BY_DIAG \
        --meta_csv train_test_files/cleaned/test_all_clean.csv --out_dir diagnoses_stats_results
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Long table of z-scores by diagnostic group")
parser.add_argument('--zscores_dir', required=True, help="BY_DIAG folder written by zscores.py")
parser.add_argument('--meta_csv', required=True, help="Held-out metadata CSV (test_all_clean.csv)")
parser.add_argument('--out_dir', required=True, help="Output directory")
args = parser.parse_args()

zscores_dir = args.zscores_dir
meta_csv = args.meta_csv
out_dir = args.out_dir
file_suffix = "_SHASH_zscores.csv"

diagnoses = sorted([
    item for item in os.listdir(zscores_dir)
    if os.path.isdir(os.path.join(zscores_dir, item))
])
print("Diagnoses:", diagnoses)

folders_to_run = diagnoses
include_control = True


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def normalize_diag_name(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def normalize_sex(v) -> str:
    if pd.isna(v): return ""
    s = str(v).strip().lower()
    s = re.sub(r"\.0$", "", s)
    if "female" in s or s == "f": return "female"
    if "male" in s or s == "m": return "male"
    if s == "0": return "female"
    if s == "1": return "male"
    if s == "2": return "female"
    return ""


def normalize_eyes(v) -> str:
    if pd.isna(v): return ""
    s = str(v).strip().lower()
    s = re.sub(r"\.0$", "", s)
    if s == "0": return "ec"
    if s == "1": return "eo"
    if "closed" in s or s == "ec": return "ec"
    if "open" in s or s == "eo": return "eo"
    return ""


def parse_feature_from_filename(raw_diag: str, path: str) -> str:
    base = os.path.basename(path)
    prefix = raw_diag + "_"
    suffix = file_suffix
    if not (base.startswith(prefix) and base.endswith(suffix)):
        return ""
    return base[len(prefix):-len(suffix)]


def parse_region_token(feature: str):
    s = str(feature)
    i = s.find("_")
    if i == -1:
        return s, s.lower()
    return s[:i], s[i + 1:].lower()


def token_base_from_token(token: str) -> str:
    t = str(token).lower().strip()
    t = re.sub(r"_z$", "", t)
    t = re.sub(r"\.0$", "", t)
    t = re.sub(r"_+", "_", t).strip("_")
    return t


def coerce_numeric_single_col(dfz: pd.DataFrame, feature: str) -> np.ndarray:
    cand = f"{feature}_z"
    col = cand if cand in dfz.columns else dfz.columns[0]
    return pd.to_numeric(dfz[col], errors="coerce").to_numpy()


meta = pd.read_csv(meta_csv)

meta_diag_col = "affected"
meta_age_col = "age"
meta_sex_col = "sex"
meta_eyes_col = "eyes"
meta_subj_col = "subject"

meta["affected_norm"] = meta[meta_diag_col].astype(str).str.lower().str.strip()
meta["age"] = pd.to_numeric(meta[meta_age_col], errors="coerce")
meta["subject"] = meta[meta_subj_col].astype(str)
meta["sex_norm"] = meta[meta_sex_col].map(normalize_sex).fillna("")
meta["eyes_norm"] = meta[meta_eyes_col].map(normalize_eyes).fillna("")
meta["group"] = (meta["sex_norm"] + "_" + meta["eyes_norm"]).str.strip("_")

existing = {os.path.basename(d) for d in glob.glob(os.path.join(zscores_dir, "*"))
            if os.path.isdir(d)}
raw_keep = [d for d in folders_to_run if d in existing]
missing = [d for d in folders_to_run if d not in existing]
if missing:
    print("WARNING: requested folders not found:", missing)

raw_keep = sorted(raw_keep, key=lambda x: (0 if x.lower() == "reference" else 1, x.lower()))

print("Folders to run:", raw_keep)

diag_map = {d.lower(): [d.lower()] for d in raw_keep}
if include_control and "reference" in [d.lower() for d in raw_keep]:
    diag_map["reference"] = ["control", "no_diagnosis"]


def meta_slice_for_diag(raw_diag: str) -> pd.DataFrame:
    labels = diag_map.get(raw_diag.lower().strip(), [raw_diag.lower().strip()])
    labels = [normalize_diag_name(x) for x in labels]
    ms = meta[meta["affected_norm"].isin(labels)].reset_index(drop=True)
    if ms.empty:
        raise RuntimeError(f"Meta slice empty for raw_diag='{raw_diag}' labels={labels}.")
    return ms


def build_diag_long(raw_diag: str) -> pd.DataFrame:
    ddir = os.path.join(zscores_dir, raw_diag)
    paths = sorted(glob.glob(os.path.join(ddir, "**", f"*{file_suffix}"), recursive=True))
    if not paths:
        return pd.DataFrame()

    ms = meta_slice_for_diag(raw_diag)
    print(raw_diag, "meta rows:", len(ms),
          "labels:", diag_map.get(raw_diag.lower(), [raw_diag.lower()]))

    recs = []
    for p in paths:
        feat = parse_feature_from_filename(raw_diag, p)
        if not feat:
            continue

        region, token = parse_region_token(feat)
        tb = token_base_from_token(token)

        dfz = pd.read_csv(p, low_memory=False)
        z = coerce_numeric_single_col(dfz, feat)

        ms2 = dfz[['subject', 'eyes']].assign(subject=dfz['subject'].astype(str), eyes_norm=dfz['eyes'].map(normalize_eyes).fillna('')).drop(columns='eyes').merge(ms.drop_duplicates(['subject', 'eyes_norm']), on=['subject', 'eyes_norm'], how='left', indicator=True)
        n_unmatched = int((np.isfinite(z) & (ms2['_merge'] != 'both').to_numpy()).sum())
        if n_unmatched:
            raise ValueError(f"{p}: {n_unmatched} z-scores have no subject_id/eyes match in the metadata")
        mask = np.isfinite(z)
        z = z[mask]
        ms2 = ms2.loc[mask].reset_index(drop=True)

        recs.append(pd.DataFrame({
            "raw_diag": raw_diag, "region": region, "token_base": tb,
            "z": z.astype(float),
            "subject": ms2["subject"].astype(str).to_numpy(),
            "age": ms2["age"].to_numpy(),
            "sex": ms2["sex_norm"].astype(str).to_numpy(),
            "eyes": ms2["eyes_norm"].astype(str).to_numpy(),
            "group": ms2["group"].astype(str).to_numpy(),
        }))

    if not recs:
        return pd.DataFrame()
    return pd.concat(recs, ignore_index=True)


ensure_dir(os.path.join(out_dir, "tables"))

dfs = []
for d_name in raw_keep:
    print("Loading:", d_name)
    df = build_diag_long(d_name)
    if df.empty:
        print("  no data for", d_name)
        continue
    if d_name.lower() == 'reference':
        print(f"  reference group: {df['subject'].nunique()} unique subjects")
    dfs.append(df)

if not dfs:
    print("No data loaded; nothing to save.")
else:
    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.dropna(subset=["z"])

    site_col = None
    for cand in ["site", "Site", "scanner", "center", "collection_site"]:
        if cand in meta.columns:
            site_col = cand
            break
    if site_col is not None:
        site_map = meta.set_index(meta_subj_col)[site_col].to_dict()
        all_df["site"] = all_df["subject"].map(site_map)
    else:
        all_df["site"] = ""

    all_df = all_df.rename(columns={"raw_diag": "diagnosis", "token_base": "feature"})

    cols_needed = ["subject", "sex", "age", "site", "eyes", "diagnosis", "feature", "region", "z"]
    for c in cols_needed:
        if c not in all_df.columns:
            all_df[c] = ""
    all_df = all_df[cols_needed]

    out_all = os.path.join(out_dir, "tables", "all_diags_zscores_allrows.csv")
    all_df.to_csv(out_all, index=False)
    print("Wrote:", out_all, "rows:", len(all_df))

    uniq = all_df.sort_values("eyes", kind="mergesort").drop_duplicates(
        subset=["subject", "feature", "region"], keep="first")
    out_uniq = os.path.join(out_dir, "tables", "all_diags_zscores_unique.csv")
    uniq.to_csv(out_uniq, index=False)
    print("Wrote:", out_uniq, "rows:", len(uniq))
