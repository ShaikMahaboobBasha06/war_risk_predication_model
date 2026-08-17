"""
Train the conflict-risk classifier and save it to model/conflict_risk_model.joblib.

Usage:
    python -m src.train_model
"""

import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_acled, load_sipri, merge_datasets
from src.feature_engineering import FEATURE_COLUMNS, engineer_features

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'model')
TARGET_COL = 'Index Level'
RISK_ORDER = {'Low/Inactive': 0, 'Turbulent': 1, 'High': 2, 'Extreme': 3}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=4,
            class_weight='balanced', random_state=42,
        )),
    ])


def main():
    sipri_raw = load_sipri(os.path.join(DATA_DIR, 'raw', 'war2.xlsx'))
    acled_raw = load_acled(os.path.join(DATA_DIR, 'raw', 'ACLED_Conflict_Index_2025.xlsx'))

    features = engineer_features(sipri_raw)
    merged = merge_datasets(features, acled_raw)
    merged = merged.dropna(subset=[TARGET_COL])

    X = merged[FEATURE_COLUMNS]
    y = merged[TARGET_COL]

    pipe = build_pipeline()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X, y, cv=skf, scoring='balanced_accuracy')
    print(f"5-fold CV balanced accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print("\n--- Classification Report (holdout test set) ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    labels_order = ['Low/Inactive', 'Turbulent', 'High', 'Extreme']
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    print("--- Confusion Matrix ---")
    print(pd.DataFrame(cm, index=labels_order, columns=labels_order))

    importances = pd.Series(
        pipe.named_steps['clf'].feature_importances_, index=FEATURE_COLUMNS
    ).sort_values(ascending=False)
    print("\n--- Feature Importances ---")
    print(importances)

    # Refit on all data for the deployed model
    pipe.fit(X, y)

    proba = pipe.predict_proba(X)
    class_labels = pipe.named_steps['clf'].classes_
    weights = np.array([RISK_ORDER[c] for c in class_labels])
    merged['predicted_risk_score'] = proba @ weights
    merged['predicted_risk_label'] = pipe.predict(X)
    merged['our_predicted_rank'] = merged['predicted_risk_score'].rank(ascending=False, method='min')

    valid = merged.dropna(subset=['Index Ranking'])
    rho, pval = spearmanr(valid['Index Ranking'], valid['our_predicted_rank'])
    print(f"\nSpearman rank correlation vs ACLED's actual ranking: {rho:.3f} (p={pval:.4f})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipe, os.path.join(MODEL_DIR, 'conflict_risk_model.joblib'))

    out_cols = ['Country', TARGET_COL, 'Index Ranking', 'predicted_risk_label',
                'predicted_risk_score', 'our_predicted_rank'] + FEATURE_COLUMNS
    merged[out_cols].sort_values('our_predicted_rank').to_csv(
        os.path.join(DATA_DIR, 'predictions.csv'), index=False
    )
    merged.to_csv(os.path.join(DATA_DIR, 'merged_dataset.csv'), index=False)

    print(f"\nSaved model to {MODEL_DIR}/conflict_risk_model.joblib")
    print(f"Saved predictions to {DATA_DIR}/predictions.csv")


if __name__ == '__main__':
    main()
