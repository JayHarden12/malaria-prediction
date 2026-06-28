"""ML pipeline tests — reproducibility, stratification, metric consistency."""
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent.parent / "data" / "malaria_dataset.csv"


@pytest.fixture(scope="module")
def artifact():
    from ml.train import run
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "model.pkl"
        result = run(DATA, out, seed=42)
        with open(out, "rb") as f:
            bundle = pickle.load(f)
    return bundle


def test_artifact_keys(artifact):
    for key in ("estimator", "feature_order", "threshold", "metrics", "version"):
        assert key in artifact


def test_feature_order(artifact):
    from ml.schema import FEATURE_ORDER
    assert artifact["feature_order"] == FEATURE_ORDER


def test_model_discriminates(artifact):
    """The model must do better than the always-severe degenerate classifier.
    On this low-signal dataset AUC sits ~0.55-0.59; we assert it clears chance and
    that the confusion matrix has at least some true negatives (not 'refer everyone')."""
    auc = artifact["metrics"].get("auc", 0)
    assert auc > 0.52, f"AUC {auc} no better than chance"
    cm = artifact["metrics"]["confusion_matrix"]
    tn = cm[0][0]
    assert tn > 0, "Model is degenerate (predicts severe for everyone)"


def test_metrics_present(artifact):
    for k in ("accuracy", "precision_severe", "recall_severe", "f1_severe"):
        assert k in artifact["metrics"]


def test_stratification(artifact):
    """Severe ratio should be similar in train and test."""
    ratio_train = artifact["severe_ratio_train"]
    ratio_test = artifact["severe_ratio_test"]
    assert abs(ratio_train - ratio_test) < 0.05, (
        f"Stratification failed: train={ratio_train:.2%}, test={ratio_test:.2%}"
    )


def test_metric_matrix_consistency(artifact):
    """Confusion matrix must be consistent with reported precision/recall."""
    m = artifact["metrics"]
    cm = np.array(m["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    if tp + fn > 0:
        recall = tp / (tp + fn)
        assert abs(recall - m["recall_severe"]) < 0.01
    if tp + fp > 0:
        precision = tp / (tp + fp)
        assert abs(precision - m["precision_severe"]) < 0.01


def test_reproducibility():
    """Fixed seed must produce identical metrics on two runs."""
    from ml.train import run
    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "m1.pkl"
        out2 = Path(tmp) / "m2.pkl"
        r1 = run(DATA, out1, seed=42)
        r2 = run(DATA, out2, seed=42)
    assert r1["metrics"] == r2["metrics"]
