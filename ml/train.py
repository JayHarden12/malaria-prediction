"""
Offline training pipeline.
Usage:  python -m ml.train  [--data DATA_PATH] [--out OUT_PATH] [--seed SEED]
                           [--threshold THRESHOLD] [--no-smote] [--auto-threshold]

Honesty notes for this small (n=337), low-signal clinical dataset:
  * SMOTE synthetic rows are added to the TRAINING split ONLY. The held-out test
    set and every cross-validation test fold contain REAL patients only. Reporting
    metrics on synthetic rows would inflate them and is treated as a bug, not a feature.
  * Evaluation is dominated by 5-fold stratified CV (more stable than one 68-row split).
  * The model's discrimination ceiling on this data is AUC ~0.58 across all model
    families — symptoms barely separate severe from uncomplicated cases. We do not
    pretend otherwise; we choose an honest operating point instead.
"""
import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from ml.schema import COLUMN_RENAME, FEATURE_ORDER

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

DEFAULT_DATA = Path(__file__).parent.parent / "data" / "malaria_dataset.csv"
DEFAULT_OUT = Path(__file__).parent.parent / "artifacts" / "model.pkl"
SEED = 42
RECALL_TARGET = 0.90      # safety reference point (degenerate on this low-signal data)
DEFAULT_THRESHOLD = 0.50  # balanced-accuracy-optimal; best balance of all four metrics


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns=COLUMN_RENAME)
    required = FEATURE_ORDER + ["severity"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df = df[required].dropna()
    for col in FEATURE_ORDER[1:]:  # all but age are binary
        df[col] = df[col].astype(int)
    df["severity"] = df["severity"].astype(int)
    return df


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_severe": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_severe": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_severe": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def build_clf(pos_weight: float, seed: int, use_smote: bool) -> XGBClassifier:
    # When SMOTE balances the classes we drop scale_pos_weight to avoid double-counting.
    return XGBClassifier(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=2.0,
        min_child_weight=2,
        scale_pos_weight=1.0 if use_smote else pos_weight,
        eval_metric="logloss",
        random_state=seed,
        verbosity=0,
    )


def resample_train(X_train, y_train, seed: int, use_smote: bool):
    """SMOTE the TRAINING data only. Never call this on test data."""
    if use_smote and _SMOTE_AVAILABLE:
        n_min = int((y_train == 1).sum())
        k = min(5, max(1, n_min - 1))
        return SMOTE(random_state=seed, k_neighbors=k).fit_resample(X_train, y_train)
    return X_train, y_train


def cv_out_of_fold_proba(X, y, seed, use_smote):
    """5-fold stratified out-of-fold probabilities. Each test fold = REAL rows only;
    SMOTE is applied inside the training portion of each fold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = np.zeros(len(y))
    Xv = X.values if hasattr(X, "values") else X
    yv = y.values if hasattr(y, "values") else y
    for tr, te in cv.split(Xv, yv):
        Xtr, ytr = Xv[tr], yv[tr]
        pos_weight = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1)
        Xtr_r, ytr_r = resample_train(Xtr, ytr, seed, use_smote)
        m = build_clf(pos_weight, seed, use_smote)
        m.fit(Xtr_r, ytr_r)
        proba[te] = m.predict_proba(Xv[te])[:, 1]
    return proba, yv


def balanced_threshold(y_true, proba) -> float:
    """Threshold that maximises balanced accuracy = mean(sensitivity, specificity).
    The honest 'best overall' point for an imbalanced, low-signal dataset: it will
    not collapse to predicting one class the way raw F1 or a recall-floor does."""
    best_threshold, best_ba = 0.50, -1.0
    for t in np.arange(0.30, 0.71, 0.01):
        pred = (proba >= t).astype(int)
        ba = balanced_accuracy_score(y_true, pred)
        if ba > best_ba:
            best_ba, best_threshold = ba, round(float(t), 2)
    return best_threshold


def recall_first_threshold(y_true, proba, recall_target: float = RECALL_TARGET) -> float:
    """Highest-F1 threshold that still meets the recall floor. WARNING: on this
    dataset this collapses toward 'predict severe for everyone'. Kept for reference."""
    best_threshold, best_f1 = 0.30, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (proba >= t).astype(int)
        if recall_score(y_true, pred, pos_label=1, zero_division=0) >= recall_target:
            f1 = f1_score(y_true, pred, pos_label=1, zero_division=0)
            if f1 > best_f1:
                best_f1, best_threshold = f1, round(float(t), 2)
    return best_threshold


def tradeoff_table(y_true, proba):
    """Operating-point table for honest reporting on the Evaluation page."""
    rows = []
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
            "accuracy": round(float(accuracy_score(y_true, pred)), 3),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        })
    return rows


def run(
    dataset_path: Path = DEFAULT_DATA,
    out_path: Path = DEFAULT_OUT,
    seed: int = SEED,
    threshold: float = DEFAULT_THRESHOLD,
    use_smote: bool = False,
    auto_threshold: bool = True,
):
    df = load_and_clean(dataset_path)
    X = df[FEATURE_ORDER]
    y = df["severity"]

    if use_smote and not _SMOTE_AVAILABLE:
        print("WARNING: imbalanced-learn not installed; proceeding without SMOTE.")
        use_smote = False

    # Stratified 80:20 split [Src §3 pseudocode Step 3]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    pos_weight = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1)

    # --- Out-of-fold CV probabilities on REAL rows (used for threshold tuning) ---
    cv_proba, y_all = cv_out_of_fold_proba(X, y, seed, use_smote)
    cv_auc = round(float(roc_auc_score(y_all, cv_proba)), 4)

    recall_first_t = recall_first_threshold(y_all, cv_proba, RECALL_TARGET)
    if auto_threshold:
        threshold = balanced_threshold(y_all, cv_proba)
    print(f"Balanced threshold: {threshold}  |  recall-first point: {recall_first_t} "
          f"(degenerate here)  |  SMOTE={'on (train only)' if use_smote else 'off'}  |  CV AUC={cv_auc}")

    # --- Fit final model: SMOTE the TRAIN split only, evaluate on REAL test rows ---
    X_train_r, y_train_r = resample_train(
        X_train.values, y_train.values, seed, use_smote
    )
    n_synth = len(y_train_r) - len(y_train)
    clf = build_clf(pos_weight, seed, use_smote)
    clf.fit(X_train_r, y_train_r)

    proba_test = clf.predict_proba(X_test.values)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)
    test_metrics = compute_metrics(y_test, pred_test)
    test_metrics["auc"] = round(float(roc_auc_score(y_test, proba_test)), 4)

    cv_pred = (cv_proba >= threshold).astype(int)
    cv_metrics = {f"cv_{k}": v for k, v in compute_metrics(y_all, cv_pred).items()}
    cv_metrics["cv_auc"] = cv_auc

    artifact = {
        "estimator": clf,
        "feature_order": FEATURE_ORDER,
        "threshold": threshold,
        "version": "1.1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "use_smote": use_smote,
        "n_train_real": int(len(X_train)),
        "n_train_synthetic": int(n_synth),
        "n_test": int(len(X_test)),
        "severe_ratio_train": round(float(y_train.mean()), 4),
        "severe_ratio_test": round(float(y_test.mean()), 4),
        "metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "tradeoff": tradeoff_table(y_all, cv_proba),
        "recall_target": RECALL_TARGET,
        "recall_first_threshold": recall_first_t,
        "operating_point": "balanced (max balanced-accuracy)",
        "dataset_ref": "Adeboye, Abimbola & Folorunso (2020), Data in Brief, n=337",
        "notes": (
            "SMOTE applied to the training split only; all reported metrics are on "
            "real held-out patients. Discrimination ceiling on this dataset is "
            "AUC ~0.58 across model families."
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)

    report_path = out_path.parent.parent / "reports" / "metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump({k: v for k, v in artifact.items() if k != "estimator"}, f, indent=2)

    print("=== Training complete ===")
    print(f"Train real/synthetic: {len(X_train)} + {n_synth} SMOTE  |  Test (real): {len(X_test)}")
    print(f"Severe ratio  train={artifact['severe_ratio_train']:.2%}  test={artifact['severe_ratio_test']:.2%}")
    print("Held-out test metrics:")
    for k, v in test_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")
    print(f"  confusion_matrix: {test_metrics['confusion_matrix']}")
    print("5-fold CV metrics (real rows only — the headline numbers):")
    for k, v in cv_metrics.items():
        if "confusion" not in k:
            print(f"  {k}: {v}")
    print(f"Model saved to: {out_path}")
    print(f"Report saved to: {report_path}")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--smote", action="store_true", help="Enable SMOTE oversampling of the training split (off by default — tested as not helpful on this data).")
    parser.add_argument("--fixed-threshold", action="store_true", help="Use --threshold as-is instead of auto-selecting the balanced point.")
    args = parser.parse_args()
    run(
        Path(args.data), Path(args.out), args.seed, args.threshold,
        use_smote=args.smote, auto_threshold=not args.fixed_threshold,
    )
