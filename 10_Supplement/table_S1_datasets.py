"""Supplementary Table S1, section "Datasets and sites": the dataset table of the earlier workbook (Table_S1_datasets_base.csv; counts verified against the final
run: 1,600 training and 405 held-out reference individuals) with the acquisition fields completed from the dataset documentation and the TDBRAIN input files.
  ds004577  Neuronic Medicid 3-E (19 to 24 channels)                 dataset note, ds004577
  ds004148  Brain Products actiCHamp                                  dataset note, ds004148
  ds003838  64 channels                                               dataset note, ds003838
  TDBRAIN   ANT Neuro Waveguard; Compumedics Quickcap; eyes closed only; 971 individuals = 262 calibration + 611 held-out reference + 98 ADHD (SiteTransfer input site_transfer_ready.csv, test_set_ready.csv)
Output Table_S1_datasets.csv
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import pandas as pd
T = str(SUPP_DIR) + "/"
d = pd.read_csv(T + "Table_S1_datasets_base.csv", dtype=str, keep_default_na=False)
def put(dataset, **kw):
    m = d.dataset == dataset; assert m.sum() == 1, dataset
    for k, v in kw.items(): d.loc[m, k] = v
put("ds004577", system="Neuronic Medicid 3-E")
put("ds004148", system="Brain Products actiCHamp")
put("ds003838", channels="64")
put("TDBRAIN", system="ANT Neuro Waveguard; Compumedics Quickcap", eyes_conditions="EC")
put("ds005385", role="training and held-out reference")
put("ds004577", role="training and held-out reference", site="NeurodevelopmentResearchUnit,UniversidadNacionalAutónomadeMéxico")
put("ds004148", role="training and held-out reference", site="SouthwestUniversity")
put("ds003478", role="training and held-out reference", individuals_total="23", recordings_total="25", percent_female="87", diagnostic_individuals="0", diagnostic_groups="")
put("ds004186", individuals_total="2308", recordings_total="4524", percent_female="34.7", diagnostic_individuals="1365", diagnostic_groups="adhd 939, anxiety 273, asd 122, ptsd 31")
put("ds004504", recordings_total="81")
put("ds003775", role="training and held-out reference")
put("ds003944; ds003947", role="training and held-out reference", individuals_total="62", recordings_total="62", percent_female="41.9", diagnostic_individuals="0", diagnostic_groups="")
put("ds003838", role="training and held-out reference")
put("ds003602", role="training and held-out reference")
put("TDBRAIN", role="external calibration and held-out reference; ADHD cohort (never used for training)", individuals_total="971", recordings_total="971", percent_female="46.9", diagnostic_individuals="98", diagnostic_groups="adhd 98")
assert not d.apply(lambda c: c.str.contains("unknown|confirm|TODO", case=False)).drop(columns="site").any().any(), "uncertain wording left"
tot = {c: "" for c in d.columns}; tot["role"] = "TOTAL"
for c in ("individuals_total", "recordings_total", "training_ref_individuals", "training_ref_recordings", "heldout_ref_individuals", "heldout_ref_recordings", "diagnostic_individuals"):
    tot[c] = str(int(d[c].astype(int).sum() - (d.loc[d.dataset == "TDBRAIN", c].astype(int).sum() if c in ("individuals_total", "recordings_total", "diagnostic_individuals") else 0)))
d = pd.concat([d, pd.DataFrame([tot])], ignore_index=True).rename(columns={"external_calibration_controls": "external_calibration_reference", "external_scored_controls": "external_scored_reference"})
d.to_csv(T + "Table_S1_datasets.csv", index=False); print(len(d), "datasets written")
