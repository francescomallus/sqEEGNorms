"""Classifiers for the diagnostic groups: multiclass and pairwise linear discriminant or logistic classifiers on the
subject-level z-scores, evaluated with cross-validated ROC curves, and label-permutation tests of the AUC."""

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_curve, auc, roc_auc_score,
    confusion_matrix,
    accuracy_score, balanced_accuracy_score,
    precision_recall_curve, average_precision_score,
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize

warnings.filterwarnings('ignore')

DIAGNOSTIC_ORDER: List[str] = [
    'Reference', 'ADHD', 'ASD', 'Alzheimer', 'FTD', 'Anxiety', 'PTSD'
]
DIAGNOSIS_MAP: Dict[str, str] = {
    'reference': 'Reference',
    'adhd': 'ADHD', 'asd': 'ASD',
    'alzheimer': 'Alzheimer', 'frontotemporaldementia': 'FTD',
    'anxiety': 'Anxiety', 'ptsd': 'PTSD'
}
WITHIN_CATEGORY_PAIRS: Dict[str, Tuple[str, str]] = {
    'Neurodevelopmental': ('ADHD', 'ASD'),
    'Neurocognitive': ('Alzheimer', 'FTD'),
    'Psychiatric': ('Anxiety', 'PTSD')
}
DIAGNOSTIC_CLASSES = {
    'Neurodevelopmental': ['ADHD', 'ASD'],
    'Neurocognitive': ['Alzheimer', 'FTD'],
    'Psychiatric': ['Anxiety', 'PTSD'],
}
DIAGNOSIS_TO_CLASS = {}
for cls, diags in DIAGNOSTIC_CLASSES.items():
    for d in diags:
        DIAGNOSIS_TO_CLASS[d] = cls


def get_diagnosis_sort_key(diagnosis: str) -> int:
    try:
        return DIAGNOSTIC_ORDER.index(diagnosis)
    except ValueError:
        return len(DIAGNOSTIC_ORDER)


def sort_diagnoses(diagnoses: List[str]) -> List[str]:
    """Sort diagnoses according to DIAGNOSTIC_ORDER."""
    return sorted(diagnoses, key=get_diagnosis_sort_key)


def prepare_multivariate_data_pairwise(df, diag1, diag2, features, config=None, use_all_rows=True):
    """Pivot data for PAIRWISE comparison using only shared features."""
    if config is None:
        raise ValueError("Config must be provided")

    diag1_internals = _get_internal_diagnoses(diag1, config)
    diag2_internals = _get_internal_diagnoses(diag2, config)

    feats1 = set()
    feats2 = set()
    for d in diag1_internals:
        feats1.update(df[df['diagnosis'] == d]['feature'].unique())
    for d in diag2_internals:
        feats2.update(df[df['diagnosis'] == d]['feature'].unique())

    shared_features = [f for f in features if f in feats1 and f in feats2]

    if not shared_features:
        return pd.DataFrame(), []

    all_internals = diag1_internals + diag2_internals
    df_filtered = df[
        (df['diagnosis'].isin(all_internals)) &
        (df['feature'].isin(shared_features))
    ].copy()

    if 'diagnosis_display' not in df_filtered.columns:
        df_filtered['diagnosis_display'] = df_filtered['diagnosis'].map(config.DIAGNOSIS_MAP)

    df_filtered['class_label'] = df_filtered['diagnosis_display'].apply(
        lambda x: diag1 if x in _get_display_diagnoses(diag1, config) else diag2
    )

    if use_all_rows and 'z' in df_filtered.columns:
        value_col = 'z'
        df_filtered['obs_id'] = df_filtered.groupby(['subject', 'diagnosis', 'feature']).cumcount()
        wide_df = df_filtered.pivot_table(
            index=['subject', 'class_label', 'obs_id'],
            columns='feature', values=value_col, aggfunc='first'
        ).reset_index()
        wide_df.rename(columns={'class_label': 'diagnosis_display'}, inplace=True)
    else:
        value_col = 'z_avg' if 'z_avg' in df_filtered.columns else 'z'
        wide_df = df_filtered.pivot_table(
            index=['subject', 'class_label'],
            columns='feature', values=value_col, aggfunc='first'
        ).reset_index()
        wide_df.rename(columns={'class_label': 'diagnosis_display'}, inplace=True)

    wide_df = wide_df.dropna(subset=shared_features)
    return wide_df, shared_features


def _get_internal_diagnoses(diag_name, config):
    """Get internal diagnosis names for a display name or merged class."""
    if diag_name in DIAGNOSTIC_CLASSES:
        display_diags = DIAGNOSTIC_CLASSES[diag_name]
        internals = []
        for k, v in config.DIAGNOSIS_MAP.items():
            if v in display_diags:
                internals.append(k)
        return internals
    else:
        internals = [k for k, v in config.DIAGNOSIS_MAP.items() if v == diag_name]
        return internals


def _get_display_diagnoses(diag_name, config):
    """Get display diagnosis names for a merged class or single diagnosis."""
    if diag_name in DIAGNOSTIC_CLASSES:
        return DIAGNOSTIC_CLASSES[diag_name]
    else:
        return [diag_name]


def train_logistregr_pairwise(df, diag1, diag2, features, config=None, use_all_rows=True,
                               n_splits=10, penalty='l2', C=1.0):
    """Train classifier using pairwise features only with GROUP-AWARE k-fold CV. Returns dict."""
    if config is None:
        raise ValueError("Config must be provided")

    wide_df, shared_feats = prepare_multivariate_data_pairwise(
        df, diag1, diag2, features, config, use_all_rows
    )
    if wide_df.empty or len(shared_feats) == 0:
        return {}

    X = wide_df[shared_feats].values
    y = (wide_df['diagnosis_display'] == diag1).astype(int).values
    groups = wide_df['subject'].values

    n_class0, n_class1 = np.sum(y == 0), np.sum(y == 1)
    if n_class0 < config.MIN_N_PER_GROUP or n_class1 < config.MIN_N_PER_GROUP:
        return {}


    n_unique_groups = len(np.unique(groups))
    actual_splits = min(n_splits, n_unique_groups)
    if actual_splits < 2:
        return {}

    cv = GroupKFold(n_splits=actual_splits)

    if penalty in ['l1', 'elasticnet']:
        solver = 'saga'
    else:
        solver = 'lbfgs'

    tprs, aucs = [], []
    mean_fpr = np.linspace(0, 1, 100)

    for train_idx, test_idx in cv.split(X, y, groups=groups):

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]


        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        clf = LogisticRegression(
            solver=solver,
            penalty=penalty if penalty != 'none' else None,
            C=C,
            max_iter=2000,
            random_state=42,
            l1_ratio=0.5 if penalty == 'elasticnet' else None
        )
        clf.fit(X_train, y_train)

        y_prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(auc(fpr, tpr))

    if len(aucs) == 0:
        return {}

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)

    features_display = [config.FEATURE_DISPLAY.get(f, f) for f in shared_feats]

    return {
        'mean_fpr': mean_fpr,
        'mean_tpr': mean_tpr,
        'std_tpr': std_tpr,
        'mean_auc': np.mean(aucs),
        'std_auc': np.std(aucs),
        'n_splits': len(aucs),
        'n_features': len(shared_feats),
        'n_class0': n_class0,
        'n_class1': n_class1,
        'diag1': diag1,
        'diag2': diag2,
        'features_used': ', '.join(features_display),
        'feature_names': shared_feats,
        'penalty': penalty,
        'C': C
    }


def train_lda_pairwise(df, diag1, diag2, features, config=None, use_all_rows=True,
                       n_splits=10, solver='svd', shrinkage=None):
    """Train LDA classifier using pairwise features with GROUP-AWARE k-fold CV."""
    if config is None:
        raise ValueError("Config must be provided")

    wide_df, shared_feats = prepare_multivariate_data_pairwise(
        df, diag1, diag2, features, config, use_all_rows
    )

    if wide_df.empty or len(shared_feats) == 0:
        return {}

    X = wide_df[shared_feats].values
    y = (wide_df['diagnosis_display'] == diag1).astype(int).values
    groups = wide_df['subject'].values

    n_class0, n_class1 = np.sum(y == 0), np.sum(y == 1)
    if n_class0 < config.MIN_N_PER_GROUP or n_class1 < config.MIN_N_PER_GROUP:
        return {}

    n_unique_groups = len(np.unique(groups))
    actual_splits = min(n_splits, n_unique_groups)
    if actual_splits < 2:
        return {}

    n_repeats = 10
    mean_fpr = np.linspace(0, 1, 100)

    all_y_true, all_y_prob = [], []
    repeat_aucs, repeat_tprs, repeat_bas = [], [], []
    n_folds_run_total = 0

    for rep in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=actual_splits, shuffle=True, random_state=rep)

        rep_y_true, rep_y_prob, rep_y_pred = [], [], []

        for train_idx, test_idx in cv.split(X, y, groups=groups):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])
            y_train, y_test = y[train_idx], y[test_idx]


            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                continue

            if solver == 'svd':
                clf = LinearDiscriminantAnalysis(solver=solver)
            else:
                clf = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)

            clf.fit(X_train, y_train)

            if hasattr(clf, 'predict_proba'):
                y_prob = clf.predict_proba(X_test)[:, 1]
            else:
                decision = clf.decision_function(X_test)
                y_prob = 1 / (1 + np.exp(-decision))

            prior = np.log(y_train.mean() / (1 - y_train.mean()))
            p_ = np.clip(y_prob, 1e-12, 1 - 1e-12)
            rep_y_pred.append(np.log(p_ / (1 - p_)) - prior > 0)
            n_folds_run_total += 1
            rep_y_true.append(y_test)
            rep_y_prob.append(y_prob)
            all_y_true.append(y_test)
            all_y_prob.append(y_prob)

        if len(rep_y_true) == 0:
            continue

        rep_y_true = np.concatenate(rep_y_true)
        rep_y_prob = np.concatenate(rep_y_prob)
        repeat_bas.append(balanced_accuracy_score(rep_y_true, np.concatenate(rep_y_pred)))
        if len(np.unique(rep_y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(rep_y_true, rep_y_prob)
        rep_tpr_interp = np.interp(mean_fpr, fpr, tpr)
        rep_tpr_interp[0] = 0.0
        repeat_tprs.append(rep_tpr_interp)
        repeat_aucs.append(auc(fpr, tpr))

    if len(all_y_true) == 0 or len(repeat_aucs) == 0:
        return {}

    pooled_y_true = np.concatenate(all_y_true)
    pooled_y_prob = np.concatenate(all_y_prob)
    if len(np.unique(pooled_y_true)) < 2:
        return {}

    pooled_fpr, pooled_tpr, _ = roc_curve(pooled_y_true, pooled_y_prob)
    pooled_auc = auc(pooled_fpr, pooled_tpr)
    mean_tpr = np.interp(mean_fpr, pooled_fpr, pooled_tpr)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    std_tpr = np.std(repeat_tprs, axis=0)

    features_display = [config.FEATURE_DISPLAY.get(f, f) for f in shared_feats]

    return {
        'mean_fpr': mean_fpr,
        'mean_tpr': mean_tpr,
        'std_tpr': std_tpr,
        'mean_auc': pooled_auc,
        'std_auc': np.std(repeat_aucs),
        'mean_ba': float(np.mean(repeat_bas)),
        'std_ba': float(np.std(repeat_bas)),
        'n_splits': n_folds_run_total,
        'n_repeats': len(repeat_aucs),
        'n_features': len(shared_feats),
        'n_class0': n_class0,
        'n_class1': n_class1,
        'diag1': diag1,
        'diag2': diag2,
        'features_used': ', '.join(features_display),
        'feature_names': shared_feats,
        'classifier': 'lda',
        'solver': solver
    }


def merge_diagnostic_classes(df, merge_classes=None, config=None):
    """Merge diagnosis cohorts into diagnostic classes."""
    df = df.copy()

    if 'diagnosis_display' in df.columns:
        df['diagnosis_class'] = df['diagnosis_display'].copy()
    elif 'diagnosis' in df.columns and config is not None:
        df['diagnosis_display'] = df['diagnosis'].map(config.DIAGNOSIS_MAP)
        df['diagnosis_class'] = df['diagnosis_display'].copy()

    if merge_classes is not None:
        for cls in merge_classes:
            if cls in DIAGNOSTIC_CLASSES:
                mask = df['diagnosis_display'].isin(DIAGNOSTIC_CLASSES[cls])
                df.loc[mask, 'diagnosis_class'] = cls

    return df


def prepare_multiclass_data(df, target_classes, features, config=None,
                            use_all_rows=True, merge_classes=None,
                            use_region_features=False):
    """Prepare data for multi-class classification."""

    print(f"Preparing multi-class data for: {target_classes}")

    if config is None:
        raise ValueError("Config must be provided")

    df = df.copy()
    print(f'🧠 Available lobar regions: {df["region"].unique()}')

    if 'diagnosis_display' not in df.columns:
        df['diagnosis_display'] = df['diagnosis'].map(config.DIAGNOSIS_MAP)

    df = merge_diagnostic_classes(df, merge_classes, config)
    class_col = 'diagnosis_class'

    if use_region_features and 'region' in df.columns:
        df['region_feature'] = df['region'] + '_' + df['feature']
        feature_col = 'region_feature'
        df_filtered = df[df['feature'].isin([f.lower() for f in features])].copy()
        available_features = sorted(df_filtered[feature_col].unique())
    else:
        feature_col = 'feature'
        df_filtered = df[df['feature'].isin([f.lower() for f in features])].copy()
        available_features = [f for f in features if f.lower() in df_filtered['feature'].str.lower().unique()]

    df_filtered = df_filtered[df_filtered[class_col].isin(target_classes)]

    if df_filtered.empty:
        raise ValueError(f"No data found for classes: {target_classes}")

    if use_all_rows and 'z' in df_filtered.columns:
        value_col = 'z'
        df_filtered['obs_id'] = df_filtered.groupby(['subject', class_col, feature_col]).cumcount()
        wide_df = df_filtered.pivot_table(
            index=['subject', class_col, 'obs_id'],
            columns=feature_col, values=value_col, aggfunc='first'
        ).reset_index()
    else:
        value_col = 'z_avg' if 'z_avg' in df_filtered.columns else 'z'
        wide_df = df_filtered.pivot_table(
            index=['subject', class_col],
            columns=feature_col, values=value_col, aggfunc='first'
        ).reset_index()

    feature_names = [f for f in available_features if f in wide_df.columns]

    n_before = len(wide_df)
    wide_df = wide_df.dropna(subset=feature_names)
    n_after = len(wide_df)

    if n_before != n_after:
        print(f"   Dropped {n_before - n_after} incomplete cases")

    class_counts = wide_df[class_col].value_counts()
    print(f"   Samples per class: {dict(class_counts)}")

    valid_classes = class_counts[class_counts >= config.MIN_N_PER_GROUP].index.tolist()
    if len(valid_classes) < 2:
        raise ValueError(f"Need at least 2 classes with {config.MIN_N_PER_GROUP}+ samples")

    wide_df = wide_df[wide_df[class_col].isin(valid_classes)]

    X = wide_df[feature_names].values
    y = wide_df[class_col].values

    info_cols = [c for c in wide_df.columns if c not in feature_names]
    info_df = wide_df[info_cols].copy()

    print(f"✔️ Final: {X.shape[0]} samples × {X.shape[1]} features")

    return X, y, feature_names, info_df


def train_multiclass_classifier(df, target_classes, features, config=None,
                                 classifier_type='logistic', merge_classes=None,
                                 use_region_features=False, use_all_rows=True,
                                 n_splits=10, test_size=0.2,
                                 penalty='l2', C=1.0,
                                 solver='svd', shrinkage=None):

    """Train multi-class classifier with CV and holdout evaluation."""
    print(f"\n🤖 Training {classifier_type.upper()} Multi-class Classifier...")
    print(f"   Classes: {target_classes}")
    if merge_classes:
        print(f"   Merged: {merge_classes}")

    if config is None:
        raise ValueError("Config must be provided")

    X, y, feature_names, info_df = prepare_multiclass_data(
            df, target_classes, features, config,
            use_all_rows=use_all_rows, merge_classes=merge_classes,
            use_region_features=use_region_features
        )

    groups = info_df['subject'].values

    classes = sort_diagnoses(list(np.unique(y)))
    n_classes = len(classes)
    is_multiclass = n_classes > 2

    le = LabelEncoder()
    le.classes_ = np.array(classes)
    y_encoded = le.transform(y)

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_idx, test_idx = next(gss.split(X, y_encoded, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    groups_train = groups[train_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    actual_splits = min(n_splits, len(np.unique(groups_train)))
    cv = GroupKFold(n_splits=actual_splits)

    cv_accuracies = []
    tprs_per_class = {c: [] for c in range(n_classes)}
    mean_fpr = np.linspace(0, 1, 100)

    for cv_train_idx, val_idx in cv.split(X_train_scaled, y_train, groups=groups_train):
        X_tr, X_val = X_train_scaled[cv_train_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train[cv_train_idx], y_train[val_idx]

        if classifier_type == 'logistic':
            clf = _create_logistic_classifier(penalty, C, is_multiclass)
        else:
            clf = _create_lda_classifier(solver, shrinkage)

        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)
        cv_accuracies.append(accuracy_score(y_val, y_pred))

        y_prob = _get_probabilities(clf, X_val, n_classes)
        for c in range(n_classes):
            if n_classes == 2 and c == 0:
                continue
            y_true_bin = (y_val == c).astype(int)
            if y_true_bin.sum() > 0 and y_true_bin.sum() < len(y_true_bin):
                fpr, tpr, _ = roc_curve(y_true_bin, y_prob[:, c])
                tprs_per_class[c].append(np.interp(mean_fpr, fpr, tpr))
                tprs_per_class[c][-1][0] = 0.0

    if classifier_type == 'logistic':
        final_clf = _create_logistic_classifier(penalty, C, is_multiclass)
    else:
        final_clf = _create_lda_classifier(solver, shrinkage)


    final_clf.fit(X_train_scaled, y_train)
    train_score = final_clf.score(X_train_scaled, y_train)

    if (train_score - np.mean(cv_accuracies)) > 0.1:
        print("⚠️ Possible overfitting: train accuracy exceeds CV mean by >{:.0f}%".format((train_score - np.mean(cv_accuracies))*100))
    else:
        print("✅ Model is NOT overfitting.")

    y_pred_test = final_clf.predict(X_test_scaled)
    y_prob_test = _get_probabilities(final_clf, X_test_scaled, n_classes)

    holdout_acc = accuracy_score(y_test, y_pred_test)
    conf_mat = confusion_matrix(y_test, y_pred_test)


    roc_data = {}
    prec_rec_data = {}
    y_test_onehot = label_binarize(y_test, classes=list(range(n_classes)))

    if y_test_onehot.ndim == 1 or y_test_onehot.shape[1] == 1:
        y_test_onehot = np.column_stack([1 - y_test_onehot.ravel(),
                                          y_test_onehot.ravel()])

    for c in range(n_classes):
        class_name = le.inverse_transform([c])[0]
        y_true_bin = (y_test == c).astype(int)
        n_pos = int(y_true_bin.sum())
        n_neg = int(len(y_true_bin) - n_pos)

        if n_pos > 0 and n_pos < len(y_true_bin):
            fpr, tpr, thresholds = roc_curve(y_true_bin, y_prob_test[:, c])
            roc_auc = auc(fpr, tpr)

            if tprs_per_class[c]:
                cv_mean_tpr = np.mean(tprs_per_class[c], axis=0)
                cv_mean_tpr[-1] = 1.0
                cv_std_tpr = np.std(tprs_per_class[c], axis=0)
                cv_auc = auc(mean_fpr, cv_mean_tpr)
            else:
                cv_mean_tpr = tpr
                cv_std_tpr = np.zeros_like(tpr)
                cv_auc = roc_auc

            roc_data[class_name] = {
                'fpr': fpr, 'tpr': tpr, 'auc': roc_auc, 'thresholds': thresholds,
                'cv_mean_fpr': mean_fpr, 'cv_mean_tpr': cv_mean_tpr,
                'cv_std_tpr': cv_std_tpr, 'cv_auc': cv_auc,
                'n_positive': n_pos, 'n_negative': n_neg,
            }

        precision, recall, _ = precision_recall_curve(y_true_bin, y_prob_test[:, c])
        ap = average_precision_score(y_true_bin, y_prob_test[:, c])

        prec_rec_data[class_name] = {
            'precision': precision,
            'recall': recall,
            'average_precision': ap,
            'prevalence': n_pos / (n_pos + n_neg) if (n_pos + n_neg) > 0 else 0.0,
        }


    fpr_micro, tpr_micro, _ = roc_curve(y_test_onehot.ravel(),
                                         y_prob_test.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    roc_data['micro-average'] = {
        'fpr': fpr_micro, 'tpr': tpr_micro, 'auc': roc_auc_micro,
    }


    all_fpr = np.linspace(0, 1, 200)
    mean_tpr_macro = np.zeros_like(all_fpr)
    n_valid = 0
    for class_name in roc_data:
        if class_name in ('micro-average', 'macro-average'):
            continue
        interp_tpr = np.interp(all_fpr, roc_data[class_name]['fpr'],
                               roc_data[class_name]['tpr'])
        interp_tpr[0] = 0.0
        mean_tpr_macro += interp_tpr
        n_valid += 1
    if n_valid > 0:
        mean_tpr_macro /= n_valid
    mean_tpr_macro[-1] = 1.0
    roc_auc_macro = auc(all_fpr, mean_tpr_macro)
    roc_data['macro-average'] = {
        'fpr': all_fpr, 'tpr': mean_tpr_macro, 'auc': roc_auc_macro,
    }


    try:
        weighted_auc = roc_auc_score(
            y_test, y_prob_test, multi_class='ovr', average='weighted',
            labels=list(range(n_classes))
        )
    except ValueError:
        weighted_auc = np.nan

    feature_importance = _extract_feature_weights(final_clf, feature_names, le, config)

    result = ClassifierResult(
        classifier_type=classifier_type,
        is_multiclass=is_multiclass,
        classes=le.classes_,
        n_classes=n_classes,
        n_features=len(feature_names),
        feature_names=feature_names,
        cv_scores={'accuracy': cv_accuracies},
        mean_cv_accuracy=np.mean(cv_accuracies),
        std_cv_accuracy=np.std(cv_accuracies),
        holdout_accuracy=holdout_acc,
        holdout_predictions=le.inverse_transform(y_pred_test),
        holdout_probabilities=y_prob_test,
        holdout_true=le.inverse_transform(y_test),
        confusion_mat=conf_mat,
        roc_data=roc_data,
        feature_importance=feature_importance,
        regularization=penalty if classifier_type == 'logistic' else None,
        regularization_strength=C if classifier_type == 'logistic' else None,
        fitted_model=final_clf,
        fitted_scaler=scaler,
        precision_recall_data=prec_rec_data,
        weighted_auc=weighted_auc,
    )

    print(f"✔️ CV Accuracy: {result.mean_cv_accuracy:.3f} ± {result.std_cv_accuracy:.3f}")
    print(f"✔️ Holdout Accuracy: {result.holdout_accuracy:.3f}")
    for class_name in sort_diagnoses(list(roc_data.keys())):
        if class_name in ('micro-average', 'macro-average'):
            continue
        rd = roc_data[class_name]
        n_info = f" (n+={rd.get('n_positive','?')}, n-={rd.get('n_negative','?')})" if 'n_positive' in rd else ''
        print(f"   {class_name}: AUC = {rd['auc']:.3f}{n_info}")
    print(f"   macro-average AUC = {roc_auc_macro:.3f}")
    print(f"   micro-average AUC = {roc_auc_micro:.3f}")
    if np.isfinite(weighted_auc):
        print(f"   weighted AUC      = {weighted_auc:.3f}")

    return result


def _create_logistic_classifier(penalty, C, multiclass):
    """Create logistic regression classifier with appropriate settings."""
    if penalty == 'l1':
        solver = 'saga'
    elif penalty == 'elasticnet':
        solver = 'saga'
    else:
        solver = 'lbfgs'

    return LogisticRegression(
        penalty=penalty if penalty != 'none' else None,
        C=C,
        solver=solver,
        multi_class='multinomial' if multiclass else 'ovr',
        max_iter=2000,
        random_state=42,
        l1_ratio=0.5 if penalty == 'elasticnet' else None
    )


def _create_lda_classifier(solver, shrinkage):
    """Create LDA classifier."""
    if solver == 'svd':
        return LinearDiscriminantAnalysis(solver=solver)
    else:
        return LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)


def _get_probabilities(clf, X, n_classes):
    """Get class probabilities from classifier."""
    if hasattr(clf, 'predict_proba'):
        return clf.predict_proba(X)
    else:
        decision = clf.decision_function(X)
        if decision.ndim == 1:
            probs = np.column_stack([1 - 1/(1 + np.exp(-decision)),
                                      1/(1 + np.exp(-decision))])
        else:
            exp_dec = np.exp(decision - decision.max(axis=1, keepdims=True))
            probs = exp_dec / exp_dec.sum(axis=1, keepdims=True)
        return probs


def _extract_feature_weights(clf, feature_names, le, config):
    """Extract feature weights/importance from classifier."""
    if not hasattr(clf, 'coef_'):
        return None

    weights = clf.coef_
    if weights.ndim == 1:
        weights = weights.reshape(1, -1)

    importance_data = []
    for i, fname in enumerate(feature_names):
        display_name = config.FEATURE_DISPLAY.get(fname, fname) if config else fname
        for c in range(weights.shape[0]):
            class_name = le.inverse_transform([c])[0] if weights.shape[0] > 1 else 'weight'
            importance_data.append({
                'feature': fname,
                'feature_display': display_name,
                'class': class_name,
                'weight': weights[c, i],
                'abs_weight': np.abs(weights[c, i])
            })

    return pd.DataFrame(importance_data)


@dataclass
class ClassifierResult:
    """Unified result container for all classifiers."""

    classifier_type: str
    is_multiclass: bool
    classes: np.ndarray
    n_classes: int
    n_features: int
    feature_names: List[str]

    cv_scores: Dict[str, List[float]] = field(default_factory=dict)
    mean_cv_accuracy: float = 0.0
    std_cv_accuracy: float = 0.0

    holdout_accuracy: float = 0.0
    holdout_predictions: np.ndarray = None
    holdout_probabilities: np.ndarray = None
    holdout_true: np.ndarray = None
    confusion_mat: np.ndarray = None

    roc_data: Dict[str, Dict] = field(default_factory=dict)
    feature_importance: pd.DataFrame = None

    precision_recall_data: Dict[str, Dict] = field(default_factory=dict)

    regularization: str = None
    regularization_strength: float = None

    weighted_auc: float = None

    fitted_model: object = None
    fitted_scaler: object = None


def permutation_test_classifier(df, target_classes, features, config=None,
                                classifier_type='lda', merge_classes=None,
                                use_region_features=False, use_all_rows=True,
                                n_permutations=1000, n_splits=10,
                                penalty='l2', C=1.0,
                                solver='svd', shrinkage=None,
                                seed=42, verbose=True) -> dict:
    """
    Leak-proof Sequential Permutation Test with standard output dictionary.
    """
    if config is None:
        raise ValueError("Config must be provided")


    X, y, feature_names, info_df = prepare_multiclass_data(
        df, target_classes, features, config,
        use_all_rows=use_all_rows, merge_classes=merge_classes,
        use_region_features=use_region_features
    )

    groups = info_df['subject'].values
    classes = sort_diagnoses(list(np.unique(y)))
    n_classes = len(classes)
    le = LabelEncoder()
    le.classes_ = np.array(classes)
    y_encoded = le.transform(y).astype(np.int32)
    X = np.asarray(X, dtype=np.float32, order='C')


    actual_splits = min(n_splits, len(np.unique(groups)))
    cv = StratifiedGroupKFold(n_splits=actual_splits, shuffle=True, random_state=72)
    splits = list(cv.split(X, y_encoded, groups=groups))
    def _cv_evaluate(y_labels):
        all_y_prob = np.empty((len(y_labels), n_classes), dtype=np.float32)
        fold_accs = []
        for train_idx, test_idx in splits:
            X_train_raw, X_test_raw = X[train_idx], X[test_idx]
            y_train, y_test = y_labels[train_idx], y_labels[test_idx]


            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_test = scaler.transform(X_test_raw)

            clf = _create_logistic_classifier(penalty, C, n_classes > 2) if classifier_type == 'logistic' else _create_lda_classifier(solver, shrinkage)
            clf.fit(X_train, y_train)
            fold_accs.append(accuracy_score(y_test, clf.predict(X_test)))
            all_y_prob[test_idx] = _get_probabilities(clf, X_test, n_classes)

        class_aucs = {}
        for c_idx, c_name in enumerate(classes):
            y_true_bin = (y_labels == c_idx).astype(int)
            if 0 < y_true_bin.sum() < len(y_true_bin):
                try:
                    class_aucs[c_name] = roc_auc_score(y_true_bin, all_y_prob[:, c_idx])
                except:
                    class_aucs[c_name] = 0.5
            else:
                class_aucs[c_name] = 0.5
        return np.mean(fold_accs), class_aucs


    obs_acc, obs_aucs = _cv_evaluate(y_encoded)
    unique_subs = np.unique(groups)
    sub_to_idx = {sub: np.where(groups == sub)[0] for sub in unique_subs}
    sub_labels = np.array([y_encoded[indices[0]] for indices in sub_to_idx.values()])


    rng = np.random.RandomState(seed)
    null_acc = np.empty(n_permutations, dtype=np.float32)
    null_auc = {c: np.empty(n_permutations, dtype=np.float32) for c in classes}

    for i in range(n_permutations):
        perm_sub_labels = rng.permutation(sub_labels)
        y_perm = np.empty_like(y_encoded)
        for sub_idx, sub_label in enumerate(perm_sub_labels):
            y_perm[sub_to_idx[unique_subs[sub_idx]]] = sub_label

        acc, class_aucs = _cv_evaluate(y_perm)
        null_acc[i] = acc
        for c in classes: null_auc[c][i] = class_aucs[c]


    p_acc = (np.sum(null_acc >= obs_acc) + 1) / (n_permutations + 1)
    p_aucs = {c: (np.sum(null_auc[c] >= obs_aucs[c]) + 1) / (n_permutations + 1) for c in classes}


    return {
        'observed_accuracy': obs_acc,
        'observed_auc': obs_aucs,
        'null_distribution_accuracy': null_acc,
        'null_distributions_auc': null_auc,
        'p_value_accuracy': p_acc,
        'p_values_auc': p_aucs,
        'n_permutations': n_permutations,
        'n_splits': actual_splits,
        'chance_level_accuracy': 1.0 / n_classes,
        'chance_level_auc': 0.5,
        'classes': classes,
        'n_classes': n_classes,
        'n_samples': len(y_encoded),
        'n_features': len(feature_names),
        'classifier_type': classifier_type,
        'mean_null_accuracy': np.mean(null_acc),
        'std_null_accuracy': np.std(null_acc),
        'mean_null_auc': {c: np.mean(null_auc[c]) for c in classes},
        'std_null_auc': {c: np.std(null_auc[c]) for c in classes},
    }
