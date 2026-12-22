# sqEEGNorms

Normative models of the resting EEG spectrum across the lifespan, with the code of the whole pipeline: preprocessing, spectral features,
GAMLSS normative models (one model per feature and cortical region, 121 models), z-scores of diagnostic cohorts, site transfer to a new
site, and the analyses behind the figures and the supplementary information.

Code and derived data accompanying:

**Mallus, Sharma, Kand, Yang, Kia, Grootswagers, Nunes, Dinga, Ros, Wolfers (2026).**
*Resting EEG spectra deviate from transferable lifespan norms in dementia but not mental disorders.*
Under review.

The repository covers, from the recordings to the results of the paper:

- **Preprocessing and spectral features** of resting-state EEG: PREP, fixed-length epochs, band powers in dB, peak alpha frequency and the
  aperiodic 1/f parameters per channel, averaged over 11 cortical regions
- **Normative models**: 121 GAMLSS models (sinh-arcsinh family), one per feature and region, with covariate-dependent location, scale and shape
  and a random site intercept, fitted with [NormGAMLSS](https://github.com/NormGAMLSS/NormGAMLSS) (Sharma et al.)
- **Z-scores and validation** of a held-out reference and of the diagnostic cohorts, calibration summaries and the comparison of the
  standard and the ICA preprocessing
- **Transfer of the trained models to an unseen site** without refitting, including sweeps by calibration sample size
- **Lifespan trajectories, group comparisons, classifiers** and the builders of the figures and tables of the paper and its supplement
- **Shared models and files**: slim, data-free copies of the 121 models and the tables that accompany the paper (see Shared files)

## Citation


If you use this code, the models or the shared files, please cite:

1. Mallus, F. A. et al. Resting EEG spectra deviate from transferable lifespan norms in dementia but not mental disorders.
   Under review (2026).
2. Mallus, F. A. et al. From early to contemporary normative modeling: Mapping individual differences in neurophysiological
   signals. Imaging Neuroscience 4, IMAG.a.1269 (2026). https://doi.org/10.1162/IMAG.a.1269
3. Sharma, N. et al. Transferable conditional brain charts link cortico-subcortical structure to Alzheimer's disease progression.
   Preprint at https://doi.org/10.48550/ARXIV.2610.21660 (2026). Describes NormGAMLSS (release v0.2.0, code at
   https://github.com/NormGAMLSS/NormGAMLSS, documentation at https://normgamlss.github.io/NormGAMLSS/).

For the history of M/EEG normative modeling, from the early approaches to contemporary distributional models, see the review
Mallus et al. (2026) [2].

`CITATION.cff` holds the same information in machine-readable form.

## Installation

### Recommended: conda environment

This method ensures that R, Python and `rpy2` all come from the same environment, which prevents compatibility problems.

**Important:** Python, R, `rpy2` and the R packages `gamlss`, `gamlss.dist` and `nlme` **must all come from the same environment**. Mixing a
system R with a conda Python will cause crashes.

#### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate sqeegnorms
```

The environment holds Python 3.10, R 4.3, `rpy2`, the R packages `gamlss`, `gamlss.dist` and `nlme`, the Python packages used by the scripts
and NormGAMLSS. The versions are those of the analyses of the paper (Python 3.10.13, R 4.3.2, gamlss 5.4.22, gamlss.dist 6.1.1, MNE-Python
1.10.0, specparam/FOOOF 1.1.1, SciPy 1.14.1, scikit-learn 1.7.1, statsmodels 0.14.5, PyPREP 0.5.0, openpyxl 3.1.5). Fig. 1 needs Chrome
(headless) once to render `Figure1A.svg` to PDF.

#### 2. Verify the installation

```bash
python -c "import normgamlss; print(normgamlss.__file__)"
python -c "import rpy2.robjects as ro; print(ro.r('R.version.string'))"
python -c "from normgamlss import Gamlss; print('Gamlss import OK')"
```

## Datasets

All EEG datasets of the reference cohort are publicly available via OpenNeuro under the following accession identifiers:

ds004577, ds004186, ds003944, ds003947, ds003775, ds003478, ds004148, ds003838, ds005385, ds003602, ds004504.

See Supplementary Table S1 of the manuscript for dataset details.

## Data


The pipeline starts from resting-state EEG recordings in one folder per run (for example one for the training recordings and one
for the test recordings), each subject in its own folder with the BIDS sidecar JSON next to the recording, and from master CSV
files with one row per recording. The required columns are listed in the `Inputs` section of the docstring of the scripts that read
them (`00_Preprocessing/prep_eeg.py`, `1_Epoching/epoching.py`, `2_FeatureExtraction_PSD/psd_features.py`,
`3_RegionAvg/region_average_psd.py`, `3_RegionAvg/prepare_training_files.py`). The division into training and test sets is made by
the user. The variants (`variants_and_tests/`) need three more files in the same format as the cleaned training and test tables:
`train_all_clean_CONTROLONLY.csv`, `train_all_clean_TDB.csv` and `test_all_clean_TDB.csv`.

## Pipeline


| Stage | Folder | Purpose |
|---|---|---|
| 00 | `00_Preprocessing` | PREP preprocessing of the recordings |
| 1 | `1_Epoching` | filtering, re-referencing, fixed-length epochs |
| 2 | `2_FeatureExtraction_PSD` | band powers, peak alpha frequency, 1/f parameters per channel |
| 3 | `3_RegionAvg` | channels to atlas regions, training and test tables |
| 4 | `4_Training` | the 121 GAMLSS models, evaluation |
| 5 | `5_Z_scores_calculation` | z-scores of the held-out reference and of every diagnostic group |
| 6 | `6_ModelsValidation` | calibration summary, standard versus ICA preprocessing |
| 7 | `7_LifespanTrajectories_reference` | model grid, lateralization and sex agreement, Fig. 2 |
| 8 | `8_Transdiagnostic_PostHoc_analyses` | group comparisons, classifiers, covariate effects, Figs. 3 and 4 |
| 9 | `9_BigTable_results` | Fig. 5 and the literature-agreement table |
| 10 | `10_Supplement` | supplementary figures and tables |
| | `SiteTransfer` | site transfer of the models to a new site, sweeps by calibration sample size |
| | `variants_and_tests` | training variants (controls only, eyes closed, eyes open, external site) and random re-splits |
| | `0_Dataset_and_demographics` | Fig. 1 |

`figures/` and `supplementary/` receive the main figures and the supplementary figures and files (default output folders of the
builders). `models/` is where the trained models (`.rds`) are written and `models_csv/` where the model tables are written
when the pipeline is run.

## Usage


Every script has a docstring with its inputs, outputs and a usage line; run `python <script> --help`. Stages 7 and 10 and the
figure builders that read several stages take the project root from the environment variable `SQEEGNORMS_ROOT`, a folder that holds
the stage outputs in the layout `4_Training/`, `5_Z_scores_calculation/`, `7_LifespanTrajectories_reference/` and so on.
Models are trained with one job per model (`4_Training/train_models.py --only_features`) and merged with
`4_Training/merge_training_outputs.py`.

### Scoring new individuals with the shared slim models

A slim model needs no training data. Load it with `Gamlss.load_model` and score a table with the columns `age`, `sex`, `eyes`, `site`,
`pct_retained`, `fooof_r2_mean`, `rs_time_total` and the feature column of the model:

```python
import pandas as pd
from normgamlss import Gamlss

model = Gamlss.load_model("slim_models/model_LeftFrontalLobe_alpha_dB_formula1_slim.rds")   # loads as <model_name>_slim
new_data = pd.read_csv("new_individuals.csv")
z_scores = model.z_score(new_data, train_data=None)
```

For the commands that run every step of the pipeline with the settings of the paper, see the end of this file.

## External-site preparation


The external test site (TDBRAIN) is prepared with the same stages as the main data: preprocessing (`00_Preprocessing`), epoching,
feature extraction and region averaging (`1_Epoching` to `3_RegionAvg`), run on the recordings of that site. The two resulting
cleaned feature tables (the training-format table and the test-format table of that run, with `site` set to the site name and
`affected` giving the diagnosis) are the inputs `site_transfer_ready.csv` and `test_set_ready.csv` of
`SiteTransfer/tdbrain_panel.py`. The schematic `Figure1A.svg` (Fig. 1) and the brain map `BrainLobes_topography.png` (Fig. 2) are
supplied by the user.

## Shared files


Besides the code, the following files accompany the paper (Supplementary Data):

| File | Content | Read by |
|---|---|---|
| `model_grid_female.csv`, `model_grid_male.csv` | evaluated grids of the 121 models for females and males: location, scale, shape (`mu`, `sigma`, `nu`, `tau`) and the 2.5th, 5th, 10th, 25th, 50th, 75th, 90th, 95th and 97.5th centiles, ages 1 to 90 years, eyes closed and open, at the reference covariates | `7_LifespanTrajectories_reference/figure2_build.py`, `grand_mean_curves.py`, `sex_scale_shape_agreement.py`; `10_Supplement/supp_events.py`, `build_matrix2.py` |
| `events_per_model.csv`, `events_summary.csv` | developmental peak and adulthood inflection of every model and their summary | written by `10_Supplement/supp_events.py` |
| `site_random_effects.csv` | site offset (random intercept of the location submodel) and calibration of every model at every training site | reference table |
| `fold_agreement_by_age_window.csv` | agreement of the re-split fits in age windows, behind Supplementary Fig. S8 | reference table (the curves and pairwise tables that `10_Supplement/supp_resplit_S7_S8.py` reads are written by `variants_and_tests/resplit_stability.py` and `resplit_concordance.py`) |
| `model_specification.csv` | formula and link of each submodel | reference table |
| `slim_models/model_<region>_<feature>_formula1_slim.rds` | the 121 trained models as slim, data-free copies written with the official NormGAMLSS function `Gamlss.export_slim` (coefficients, site effects and each smooth curve on a grid of age; no row of the data) | NormGAMLSS (`Gamlss.load_model`, then `z_score(test_data, train_data=None)`), see below |

The slim models are written from the trained models with `4_Training/export_slim_models.py`. Only the slim models are shared, not the
full fitted models. A slim model is loaded with `Gamlss.load_model` (it loads as `<model_name>_slim`) and scores new individuals
without the training data through the NormGAMLSS functions (`z_score`, `centiles`, `predict_all` with `train_data=None`); the scripts
of this repository that read full models (`5_Z_scores_calculation/zscores.py`, `SiteTransfer/site_transfer.py`,
`7_LifespanTrajectories_reference/export_model_grid.py`) are run on models trained with `4_Training/train_models.py`.

## Features

- Preprocessing of resting-state EEG with PREP, fixed-length epochs and amplitude rejection
- Spectral features per channel and per region: five band powers (dB), peak alpha frequency, 1/f intercept and exponent, three band ratios
- 121 normative models with age, sex, eyes condition, data-quality covariates and a random site effect
- Z-scores of held-out reference individuals and of diagnostic cohorts, calibration and validation summaries
- Site transfer to unseen sites with offsets of one to four distribution parameters and shrinkage of the location offset
- Lifespan trajectories, lateralization and sex agreement, robustness to the training split and to the training set
- Group comparisons, Mahalanobis distances, classifiers with permutation tests, leave-one-feature-out analyses
- Figure and table builders of the paper and the supplement
- Slim, data-free copies of the models that score new individuals with NormGAMLSS

## References of the methods and data used


- Stasinopoulos, D. M. & Rigby, R. A. Generalized Additive Models for Location Scale and Shape (GAMLSS) in R. Journal of Statistical
  Software 23, 1-46 (2008); Stasinopoulos, M. D., Rigby, R. A. & Bastiani, F. D. GAMLSS: A distributional regression approach.
  Statistical Modelling 18, 248-273 (2018).
- Jones, M. C. & Pewsey, A. Sinh-arcsinh distributions. Biometrika 96, 761-780 (2009).
- Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K.-M. & Robbins, K. A. The PREP pipeline: standardized preprocessing for large-scale
  EEG analysis. Front. Neuroinform. 9 (2015); Appelhoff, S. et al. PyPREP: A Python implementation of the preprocessing pipeline
  (PREP) for EEG data (2025).
- Gramfort, A. et al. MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7, 267 (2013).
- Donoghue, T. et al. Parameterizing neural power spectra into periodic and aperiodic components. Nat. Neurosci. 23, 1655-1665 (2020).
- Koessler, L. et al. Automated cortical projection of EEG sensors: Anatomical correlation via the international 10-10 system.
  NeuroImage 46, 64-72 (2009), https://doi.org/10.1016/j.neuroimage.2009.02.006 (the electrode table used by
  `3_RegionAvg/region_average_psd.py`; not distributed here).
- Van Dijk, H. et al. The two decades brainclinics research archive for insights in neurophysiology (TDBRAIN) database. Sci. Data 9,
  333 (2022).
- Shirazi, S. Y. et al. HBN-EEG: The FAIR implementation of the Healthy Brain Network (HBN) electroencephalography dataset.
  Preprint at https://doi.org/10.1101/2024.10.03.615261 (2024).
- The OpenNeuro datasets used for the reference cohort, with accession numbers and DOIs, are listed in Supplementary Table S1.

## License


MIT License, see the `LICENSE` file of the repository. Please cite the work listed under Citation when you use the code, the models or the
shared files.

## Contact

Francesco Mallus: francesco.mallus@outlook.com  
Thomas Wolfers: dr.thomas.wolfers@gmail.com

## Reproducing the paper: commands in order


The commands below run every step with the settings of the paper (200 Hz, 0.5 to 50 Hz, 8 s epochs, 500 µV rejection, 11 features
in 11 regions, df ladder 6,5,4 → 5,4,3 → 4,3,2, 10,000 permutations, 10-fold cross-validation, 262 calibration individuals for site
transfer). These are also the defaults of the scripts; they are written out where a script has an option for them. Run them from the
project root, a folder that holds the stages with their outputs; the stages 7 and 10 read it from `SQEEGNORMS_ROOT`.
Inputs you supply: the divided EEG folders, the two master files (`training.csv`, `test.csv`), `diagnosis_counts.csv`,
`koessler_electrodes.csv` (not distributed), `Figure1A.svg` and `BrainLobes_topography.png`.

```bash
export ROOT=/path/to/project            # the project root
export SQEEGNORMS_ROOT=$ROOT
cd $ROOT
```

**0. Environment**

```bash
conda env create -f environment.yml     # creates the environment "sqeegnorms"
conda activate sqeegnorms
```

**1. Preprocessing** (once per dataset folder, training and test)

```bash
python 00_Preprocessing/prep_eeg.py --data_dir /path/to/dataset --save_dir PREP_v2
```

**2. Epoching** (eyes closed and eyes open of every diagnostic group; 8 s epochs, 200 Hz, 0.5 to 50 Hz, 500 µV)

```bash
python 1_Epoching/epoching_all.py --counts diagnosis_counts.csv --project_root $ROOT --epoch_duration 8 --runica 0
```

**3. Spectral features** (Welch PSD, band powers in dB, PAF, 1/f with FOOOF)

```bash
python 2_FeatureExtraction_PSD/psd_features.py --counts diagnosis_counts.csv --project_root $ROOT --epoch_len 8
```

**4. Regions and training files**

```bash
python 3_RegionAvg/region_average_psd.py --project_root $ROOT --train_master training.csv --test_master test.csv \
    --atlas koessler_electrodes.csv --out_dir features --epoch_len 8
python 3_RegionAvg/prepare_training_files.py --region_avg_dir features --master_dir master_files \
    --out_master masterfiles --out_training 4_Training/train_test_files --epoch_len 8
```

**5. Training of the 121 models** (one job per model; the df ladder is built in)

```bash
python 4_Training/train_models.py --training_dir 4_Training/train_test_files --models_dir 4_Training/models --clean_only   # cleaned tables, once
sbatch --array=0-120 4_Training/slurm_train_array.sh 4_Training/train_test_files 4_Training/models     # on SLURM
# or, one after the other and merged:  bash 4_Training/run_training.sh 4_Training/train_test_files 4_Training/models
python 4_Training/merge_training_outputs.py 4_Training/models/PVC_formulaC
python 4_Training/export_slim_models.py --training_dir 4_Training/train_test_files --models_dir 4_Training/models \
    --out_dir 4_Training/models/slim
```

**6. Z-scores and validation**

```bash
python 5_Z_scores_calculation/zscores.py --training_dir 4_Training/train_test_files --models_dir 4_Training/models \
    --out_dir 5_Z_scores_calculation
python 6_ModelsValidation/model_validation.py \
    --metrics_csv 5_Z_scores_calculation/valmetrics/ALL_features_SHASH_evaluation_aggregated.csv \
    --out_dir 6_ModelsValidation/evaluation
```

ICA branch (Supplementary Table S3): repeat steps 2 to 6 with `--runica 1` (step 2) and `--ica` (steps 3 to 6; `train_models.py` through
`slurm_train_array.sh ... --ica`), then

```bash
python 6_ModelsValidation/ica_models_comparisons.py --valmetrics_dir 5_Z_scores_calculation/valmetrics \
    --out_dir 6_ModelsValidation/ica_comparison
```

**7. Lifespan trajectories** (Fig. 2)

```bash
python 7_LifespanTrajectories_reference/export_model_grid.py
python 7_LifespanTrajectories_reference/statistics_trajectories.py                 # N_PERM=10000 by default
python 7_LifespanTrajectories_reference/sex_scale_shape_agreement.py
python 7_LifespanTrajectories_reference/grand_mean_curves.py \
    --model_grid 7_LifespanTrajectories_reference/model_grid/model_grid.csv --out_dir grand_mean_curves
```

**8. Random re-splits and training variants** (Fig. 2c to e; Supplementary Figs. S5, S7, S8)

The variants read three tables you prepare in `4_Training/train_test_files/cleaned/`, in the format of `train_all_clean.csv`:
`train_all_clean_CONTROLONLY.csv` (the rows of `train_all_clean.csv` of the participants without a diagnosis) and, for the external-site
variant of step 10, `train_all_clean_TDB.csv` and `test_all_clean_TDB.csv` (training and test table with the external site added).

```bash
for k in 0 1 2 3 4 5 6 7 8 9; do                                    # one job per split and model, as in step 5
    python variants_and_tests/variants_training.py --variant resplit --split $k \
        --training_dir 4_Training/train_test_files --models_dir 4_Training/models
done
python variants_and_tests/resplit_stability.py   --training_dir 4_Training/train_test_files --models_dir 4_Training/models --out_dir resplit_analysis
python variants_and_tests/resplit_concordance.py --training_dir 4_Training/train_test_files --models_dir 4_Training/models --out_dir resplit_concordance
python variants_and_tests/resplit_exclude.py --concordance_dir resplit_concordance --exclude 2

for v in controls ec eo; do
    python variants_and_tests/variants_training.py --variant $v --training_dir 4_Training/train_test_files --models_dir 4_Training/models
    python variants_and_tests/variants_zscores.py  --variant $v --training_dir 4_Training/train_test_files --models_dir 4_Training/models
    python variants_and_tests/variants_reference_stats.py --variant $v --models_dir 4_Training/models --out_dir variant_stats
done
for s in controls production production_ec production_eo; do
    python variants_and_tests/variants_evaluate.py --set $s --training_dir 4_Training/train_test_files --models_dir 4_Training/models
done
```

**9. Diagnostic groups** (Fig. 3, Supplementary Tables S5 to S8)

```bash
cd 8_Transdiagnostic_PostHoc_analyses
python diagnoses_zscore_table.py --zscores_dir ../5_Z_scores_calculation/zscores/BY_DIAG \
    --meta_csv ../4_Training/train_test_files/cleaned/test_all_clean.csv --out_dir diagnoses_stats_results
T=diagnoses_stats_results/tables
python group_comparison.py --zscore_table $T/all_diags_zscores_allrows.csv --out_dir group_comparison
python group_comparisons_table.py --zscore_table $T/all_diags_zscores_allrows.csv --out statistical_comparisons.csv
python regional_deviation_tables.py --zscore_table $T/all_diags_zscores_unique.csv --out regional_deviation_summary.csv
python covariate_effects.py --zscore_table $T/all_diags_zscores_allrows.csv --atlas ../koessler_electrodes.csv --out_dir covariate_effects
python supplementary_classifiers.py --zscore_table $T/all_diags_zscores_allrows.csv --out_dir supplementary_classifiers \
    --n_permutations 10000 --n_cv_folds 10
python export_roc.py --zscore_table $T/all_diags_zscores_allrows.csv --out_dir supplementary_classifiers
for i in 0 1 2 3 4 5; do
    python lofo_permutation.py --zscore_table $T/all_diags_zscores_allrows.csv --out_dir lofo --diag_index $i --n_perm 10000
    python raw_agematched_classifiers.py run --idx $i --test_csv ../4_Training/train_test_files/cleaned/test_all_clean.csv \
        --train_csv ../4_Training/train_test_files/cleaned/train_all_clean.csv --out_dir raw_agematched --n_perm 10000
done
python raw_agematched_classifiers.py assemble --out_dir raw_agematched
cd ..
```

**10. External site: site transfer** (Fig. 4; run steps 1 to 4 on the recordings of the external site first and put the two cleaned
tables `site_transfer_ready.csv` and `test_set_ready.csv` into `external/`)

```bash
M=4_Training/models/PVC_formulaC/model_cache/saved_models
python SiteTransfer/tdbrain_panel.py --model_dir $M --tdbrain_dir external --out_dir results
python SiteTransfer/tdbrain_stats.py --panel_dir results --ref_table 8_Transdiagnostic_PostHoc_analyses/$T/all_diags_zscores_unique.csv
python 8_Transdiagnostic_PostHoc_analyses/external_vs_reference_stats.py \
    --zscore_table 8_Transdiagnostic_PostHoc_analyses/$T/all_diags_zscores_allrows.csv --panel_dir results \
    --out external_vs_reference_stats_all11.csv
# models trained with the external site, scored on its held-out reference
python variants_and_tests/variants_training.py --variant tdbrain --training_dir 4_Training/train_test_files --models_dir 4_Training/models
python variants_and_tests/variants_zscores.py   --variant tdbrain --training_dir 4_Training/train_test_files --models_dir 4_Training/models
python variants_and_tests/variants_evaluate.py  --set tdbrain    --training_dir 4_Training/train_test_files --models_dir 4_Training/models
# site transfer by calibration sample size (Supplementary Fig. S9 and Table S9)
python SiteTransfer/site_transfer_cache.py --model_dir $M --tdbrain_dir external --cache_dir cache \
    LeftFrontalLobe RightFrontalLobe MedianFrontalLobe LeftParietalLobe RightParietalLobe MedianParietalLobe \
    LeftTemporalLobe RightTemporalLobe LeftOccipitalLobe RightOccipitalLobe MedianOccipitalLobe
python SiteTransfer/site_transfer_fixed_sets.py --cache_dir cache --out_dir methods_comparison_fixed --max_n 436 --split 1
for R in LeftFrontalLobe RightFrontalLobe MedianFrontalLobe LeftParietalLobe RightParietalLobe MedianParietalLobe \
         LeftTemporalLobe RightTemporalLobe LeftOccipitalLobe RightOccipitalLobe MedianOccipitalLobe; do
    python SiteTransfer/site_transfer_sweep.py --cache_dir cache --held_dir methods_comparison_fixed --out_dir methods_comparison_fixed \
        --train_csv 4_Training/train_test_files/cleaned/train_all_clean.csv --region $R --ns 20,50,100,262,436 --reps 10 --split 1
done
```

**11. Figures 1 to 5** (written to `figures/`)

```bash
C=4_Training/train_test_files/cleaned
python 0_Dataset_and_demographics/figure1_build.py --train $C/train_all_clean.csv --test $C/test_all_clean.csv \
    --ext results/tdbrain_full_panel_zscores_LeftFrontalLobe.csv --svg Figure1A.svg
python 7_LifespanTrajectories_reference/figure2_build.py --grid 7_LifespanTrajectories_reference/model_grid/model_grid.csv \
    --folds resplit_analysis/fold_curves.pkl --foldccc resplit_concordance/fold_concordance_summary_no_split2.csv \
    --brain BrainLobes_topography.png
D=8_Transdiagnostic_PostHoc_analyses
python $D/figure3_build.py --zs $D/$T/all_diags_zscores_allrows.csv --stats $D/group_comparison/statistical_results.csv \
    --acls $D/supplementary_classifiers/Supplementary_Table_AllClassifiers.csv --roc $D/supplementary_classifiers/roc_binary_cv.json \
    --raw $D/raw_agematched
python $D/figure4_build.py --zs $D/$T/all_diags_zscores_allrows.csv --tdb results --vz 4_Training/models/VARIANTS/tdbrain/zscores
python 9_BigTable_results/figure5_build.py --stats $D/group_comparison/statistical_results.csv \
    --ext_stats external_vs_reference_stats_all11.csv --curves grand_mean_curves \
    --consensus 9_BigTable_results/literature_consensus.csv
```

**12. Supplementary figures and tables** (written to `supplementary/`): each builder in `10_Supplement/` documents its inputs and
outputs in its docstring (`python 10_Supplement/<script>.py --help`); `build_supp_tables.py` assembles the tables.

## Acknowledgments

- The GAMLSS package in R: [https://www.gamlss.com/](https://www.gamlss.com/)
- NormGAMLSS (Sharma et al.): [https://github.com/NormGAMLSS/NormGAMLSS](https://github.com/NormGAMLSS/NormGAMLSS)
- The `rpy2` library: [https://rpy2.github.io/](https://rpy2.github.io/)
- [MNE-Python](https://mne.tools/), [PyPREP](https://github.com/sappelhoff/pyprep) and [FOOOF / specparam](https://fooof-tools.github.io/fooof/)
