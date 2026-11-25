"""Supplementary Tables S5 to S8 from the final stage-8 and stage-9 outputs (one CSV per section in ).
 S5  group comparisons against the reference (Supplementary_GroupCompare/tables/statistical_comparisons.csv); ext. site groups against the main held-out reference
     (external_vs_reference_stats_all11.csv: 11 features, BH over 22 tests; external_vs_reference_stats.csv: band powers of Supplementary Fig. S14, BH over 10 tests);
     region-by-region comparisons of Supplementary Fig. S15 (Diagnoses_stats_results/tables/regional_deviation_summary.csv: BH over 704 tests)
 S6  Mahalanobis distance per group, within category, comparisons by sex / eyes / age (Fig4_CovariatesEffects/Figure4_statistics.csv), regional AUC
 S7  multiclass and binary AUC, permutation tests (BH within type), leave-one-feature-out with 10,000 permutations (LOFO_Perm/lofo_permutation.csv)
 S8  agreement with the literature, including the ext. ADHD column (9_BigTable_results/Figure_5/table1_manuscript.csv)
"""
import os
from pathlib import Path as _Path
ROOTDIR = os.environ.get("SQEEGNORMS_ROOT", ".").rstrip("/") + "/"
SUPP_DIR = _Path(__file__).resolve().parent.parent / "supplementary"
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
R = ROOTDIR; P = R + "8_Transdiagnostic_PostHoc_analyses/"; O = str(SUPP_DIR) + "/"
def fdr_within(d, pcol, by):
    d = d.copy(); d["p_FDR"] = np.nan
    for _, idx in d.groupby(by).groups.items(): d.loc[idx, "p_FDR"] = multipletests(d.loc[idx, pcol], method="fdr_bh")[1]
    return d
def out(d, name, extra=""):
    d = d.drop(columns=[c for c in d.columns if c == "cohens_d"]).rename(columns=lambda c: c.replace("group", "cohort"))
    d.to_csv(O + name, index=False); pf = d["p_FDR"] if "p_FDR" in d else None
    print(f"{name}: {len(d)} rows" + (f" | p_FDR < 0.05: {int((pf < 0.05).sum())}" if pf is not None else "") + extra)
a = pd.read_csv(P + "Supplementary_GroupCompare/tables/statistical_comparisons.csv").rename(columns={"q": "p_FDR"}).drop(columns=["stars"]); a["category"] = a.category.replace({"Neurocognitive": "Dementia"}); out(a, "Table_S5_groups.csv")
for src, name in (("external_vs_reference_stats_all11.csv", "Table_S5_ext_all11.csv"), ("external_vs_reference_stats.csv", "Table_S5_ext_bands.csv")):
    e = pd.read_csv(P + "Supplementary_GroupCompare/tables/" + src).rename(columns={"q": "p_FDR"}).drop(columns=["stars"]); out(e, name)
rg = pd.read_csv(P + "Diagnoses_stats_results/tables/regional_deviation_summary.csv"); assert len(rg) == 704
CAT = {"ADHD": "Neurodevelopmental", "ASD": "Neurodevelopmental", "Alzheimer": "Dementia", "FTD": "Dementia", "Anxiety": "Psychiatric", "PTSD": "Psychiatric"}
REGD = {"LeftFrontalLobe": "L. Frontal", "RightFrontalLobe": "R. Frontal", "MedianFrontalLobe": "Med. Frontal", "LeftParietalLobe": "L. Parietal", "RightParietalLobe": "R. Parietal", "MedianParietalLobe": "Med. Parietal",
        "LeftTemporalLobe": "L. Temporal", "RightTemporalLobe": "R. Temporal", "LeftOccipitalLobe": "L. Occipital", "RightOccipitalLobe": "R. Occipital", "MedianOccipitalLobe": "Med. Occipital"}
FO = ["δ [dB]", "θ [dB]", "α [dB]", "β [dB]", "γ [dB]", "PAF", "1/f slope", "1/f int.", "θ/β", "θ/α", "F/S"]
rg["category"] = rg.diagnosis.map(CAT); rg["group"] = rg.diagnosis.replace({"Alzheimer": "AD"}); rg["o_g"] = rg.diagnosis.map({k: i for i, k in enumerate(CAT)}); rg["o_f"] = rg.feature.map({k: i for i, k in enumerate(FO)}); rg["o_r"] = rg.region.map({k: i for i, k in enumerate(REGD)})
rg = rg.sort_values(["o_g", "o_f", "o_r"]); rg["feature"] = rg.feature.replace({"F/S": "Fast/Slow"}); rg["region"] = rg.region.map(REGD)
rg = rg.rename(columns={"n_diag": "n_group", "n_ref": "n_reference", "mean_z_diag": "mean_group", "mean_z_ref": "mean_reference", "std_z_diag": "sd_group", "std_z_ref": "sd_reference", "median_z_diag": "median_group", "median_z_ref": "median_reference", "rank_biserial": "rank_biserial_r", "q": "p_FDR"})
out(rg[["group", "category", "region", "feature", "n_group", "n_reference", "mean_group", "mean_reference", "sd_group", "sd_reference", "median_group", "median_reference", "rank_biserial_r", "p", "p_FDR"]], "Table_S5_regional.csv")
m = pd.read_csv(P + "Fig3_GroupComparePLOTS/mahalanobis_vs_reference.csv"); out(m, "Table_S6_mahalanobis.csv")
w = pd.read_csv(P + "Fig3_GroupComparePLOTS/mahalanobis_within_category.csv"); w["category"] = w.category.replace({"Neurocognitive": "Dementia"}); out(w, "Table_S6_mahalanobis_within.csv")
c = pd.read_csv(P + "Fig4_CovariatesEffects/Figure4_statistics.csv").rename(columns={"p_raw": "p", "q_bh": "p_FDR"})[["diagnosis", "comparison", "p", "p_FDR", "rank_biserial_r"]]; out(c, "Table_S6_comparisons.csv")
r = pd.read_csv(P + "Fig4_CovariatesEffects/regionwise_binary_auc.csv").rename(columns={"n_diag": "n_recordings_group", "n_ref": "n_recordings_reference"}); out(r, "Table_S6_regional_auc.csv")
k = pd.read_csv(P + "Supplementary_Classifiers/Supplementary_Table_AllClassifiers.csv").rename(columns={"perm_pvalue": "p"}).drop(columns=["significance"]); k = fdr_within(k, "p", "type")
out(k[["comparison", "AUC", "n_classes", "type", "p", "n_splits_used", "p_FDR"]], "Table_S7_classifiers.csv")
t = pd.read_csv(P + "Supplementary_Classifiers/Supplementary_Table_PermutationTests.csv").rename(columns={"p_value": "p"}).drop(columns=["significance"])
cols = ["comparison", "observed_auc", "mean_null_auc", "std_null_auc", "p", "n_permutations", "type"]; t["o"] = (t["class"] == "Reference").astype(int); t = t.sort_values("o", kind="stable"); dup = t.drop_duplicates(["comparison", "type"])
g = t.groupby(["comparison", "type"])[cols[1:5]]; assert float((g.max() - g.min()).max().max()) < 1e-3, "class rows of one comparison differ"; t = fdr_within(dup[cols], "p", "type"); out(t[cols + ["p_FDR"]], "Table_S7_permutation.csv")
l = pd.read_csv(P + "LOFO_Perm/lofo_permutation.csv"); assert (l.n_permutations == 10000).all() and len(l) == 66; out(l[["diagnosis", "feature", "base_auc", "delta_auc", "null_mean", "null_sd", "n_permutations", "p", "p_FDR"]], "Table_S7_lofo.csv", f" | min p_FDR {l.p_FDR.min():.3f}")
s = pd.read_csv(R + "9_BigTable_results/Figure_5/table1_manuscript.csv"); assert len(s) == 77 and s.disorder.nunique() == 7; s["consensus"] = s.consensus.replace({"na": "non-significant, well-powered cohort", "underpow": "non-significant, small cohort"}); s = s.drop(columns=["consensus_symbol"]); out(s, "Table_S8_literature.csv", " | significant: " + str(int((s.significance != "n.s.").sum())))
