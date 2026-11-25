"""Assemble Supplementary_Tables.xlsx from the per-section CSVs in the supplementary folder (one routine per section writes them).
A section whose CSV does not exist yet is skipped with a message, so the workbook can be staged while sections are still being built.
usage: build_supp_tables.py [--out Supplementary_Tables_stage.xlsx]
"""
import os, argparse
from pathlib import Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = Path(__file__).resolve().parent.parent / "supplementary"
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(SUPP_DIR / "Supplementary_Tables.xlsx")); A = ap.parse_args()
T = str(SUPP_DIR) + "/"
def fold_stability():
    d = pd.read_csv(T + "no_split2/fold_stability_summary.csv").rename(columns={"feature": "model"}); return d
def tidy_site(d):
    d = d.copy(); d["site"] = d["site"].str.replace("_unknown", "", regex=False); return d   # site keys carry the system label; a missing label is dropped from the display
SHEETS = {
 "Table S1": [("Datasets and sites", lambda: tidy_site(pd.read_csv(T + "Table_S1_datasets.csv"))),
              ("Per-site held-out calibration", lambda: tidy_site(pd.read_csv(T + "Table_S1_per_site_calibration.csv")))],
 "Table S2": [("Held-out calibration, train vs test (summary)", lambda: pd.read_csv(T + "Table_S2_global_calibration.csv")),
              ("Per-model z-score distribution in the training and the held-out reference", lambda: pd.read_csv(T + "Table_S2_model_zscores.csv")),
              ("Fold stability per model (nine random re-splits)", fold_stability),
              ("TDBRAIN calibration per model", lambda: pd.read_csv(T + "Table_S2_tdbrain_per_model.csv")),
              ("Models fitted with reduced degrees of freedom", lambda: pd.read_csv(T + "Table_S2_reduced_df_models.csv"))],
 "Table S3": [("Standard vs ICA preprocessing", lambda: pd.read_csv(T + "Table_S3_ica.csv")),
              ("Training variants against the main models: summary", lambda: pd.read_csv(T + "Table_S3_variants_summary.csv")),
              ("Training variants against the main models: values per model", lambda: pd.read_csv(T + "Table_S3_variants_per_model.csv"))],
 "Table S4": [("Lateralization by life stage", lambda: pd.read_csv(T + "Table_S4_lateralization.csv")),
              ("Lateralization, r_c between left and right median trajectories per lobe and for the whole brain (mean of the four lobes; mean of females and males; eyes closed)", lambda: pd.read_csv(T + "Table_S4_lat_rc.csv")),
              ("Sex, r_c between female and male median trajectories per region and feature (eyes closed)", lambda: pd.read_csv(T + "Table_S4_sex_rc_region.csv")),
              ("Sex, whole brain (mean of the regional median trajectories), r_c", lambda: pd.read_csv(T + "Table_S4_sex_rc_wholebrain.csv")),
              ("Sex, spread and shape: r_c between the female and male curves of the spread (95th minus 5th centile), asymmetry and tail weight per region and feature, and for the whole brain (mean of the regional curves; eyes closed, 1 to 78 years)",
               lambda: pd.read_csv(ROOTDIR + "7_LifespanTrajectories_reference/trajectory_stats_scale_shape/sex_scale_shape_rc.csv"))],
 "Table S5": [("Group comparisons against the reference", lambda: pd.read_csv(T + "Table_S5_groups.csv")),
              ("Ext. site groups against the main held-out reference, all 11 features (p_FDR: BH over the 22 tests)", lambda: pd.read_csv(T + "Table_S5_ext_all11.csv")),
              ("Ext. site groups against the main held-out reference, band powers of Supplementary Fig. S14 (p_FDR: BH over the 10 tests)", lambda: pd.read_csv(T + "Table_S5_ext_bands.csv")),
              ("Region-by-region comparisons against the reference, Supplementary Fig. S15 (p_FDR: BH over the 704 tests)", lambda: pd.read_csv(T + "Table_S5_regional.csv"))],
 "Table S6": [("Mahalanobis distance per group", lambda: pd.read_csv(T + "Table_S6_mahalanobis.csv")),
              ("Within-category Mahalanobis distance", lambda: pd.read_csv(T + "Table_S6_mahalanobis_within.csv")),
              ("Mahalanobis comparisons (sex, eyes, age)", lambda: pd.read_csv(T + "Table_S6_comparisons.csv")),
              ("Regional classification AUC", lambda: pd.read_csv(T + "Table_S6_regional_auc.csv"))],
 "Table S7": [("Multiclass and binary AUC (p_FDR: BH within type)", lambda: pd.read_csv(T + "Table_S7_classifiers.csv")),
              ("Permutation tests (10,000 permutations; p_FDR: BH within type)", lambda: pd.read_csv(T + "Table_S7_permutation.csv")),
              ("Leave-one-feature-out change in AUC with permutation test (10,000 permutations; p_FDR: BH over 66 cells)", lambda: pd.read_csv(T + "Table_S7_lofo.csv"))],
 "Table S8": [("Agreement with the literature", lambda: pd.read_csv(T + "Table_S8_literature.csv"))],
 "Table S9": [("Site transfer by calibration sample size", lambda: pd.read_csv(T + "Table_S9_site_transfer.csv"))],
}
def clean(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (float, np.floating)): return None if np.isnan(x) else float(f"{float(x):.6g}")
    return x
wb = Workbook(); wb.remove(wb.active)
for name, secs in SHEETS.items():
    ws = wb.create_sheet(name); first = True
    for title, fn in secs:
        try: df = fn()
        except FileNotFoundError as e: print("SKIPPED (not built yet):", title, "->", e.filename); continue
        if not first: ws.append([])
        first = False; ws.append([title]); ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
        ws.append(list(df.columns)); hr = ws.max_row
        for c in ws[hr]: c.font = Font(italic=True, bold=True)
        for row in df.itertuples(index=False): ws.append([clean(x) for x in row])
        pc = [i for i, c in enumerate(df.columns, 1) if str(c).startswith("p_FDR")]
        for r in range(hr + 1, ws.max_row + 1):
            for ci in pc:
                v = ws.cell(r, ci).value
                if isinstance(v, (int, float)) and v < 0.05: ws.cell(r, ci).font = Font(bold=True)
        print(f"{name}: {title} | {len(df)} rows x {df.shape[1]} cols")
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = 16
BAD = ("unknown", "to confirm", "todo", "tbd", "probably", "?", "to be ")
for ws in wb.worksheets:
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and any(b in c.value.lower() for b in BAD): print("UNCERTAIN WORDING:", ws.title, c.coordinate, c.value[:100])
wb.save(A.out); print("saved", A.out)
