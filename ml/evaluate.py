"""Evaluation utilities — generate confusion-matrix plot and metrics report."""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

from ml.schema import COLUMN_RENAME, FEATURE_ORDER

ARTIFACTS = Path(__file__).parent.parent / "artifacts"
REPORTS = Path(__file__).parent.parent / "reports"
DATA = Path(__file__).parent.parent / "data" / "malaria_dataset.csv"


def load_artifact(path: Path = ARTIFACTS / "model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_confusion_matrix(cm, out_path: Path = REPORTS / "confusion_matrix.png"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm),
        display_labels=["Uncomplicated", "Severe"],
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Reds")
    ax.set_title("Confusion Matrix — Held-out Test Set")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def full_report(artifact_path: Path = ARTIFACTS / "model.pkl"):
    bundle = load_artifact(artifact_path)
    metrics = bundle["metrics"]
    cm = np.array(metrics["confusion_matrix"])
    img_path = plot_confusion_matrix(cm)
    return bundle, metrics, img_path
