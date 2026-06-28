"""Evaluation dashboard — operator-facing (FR-008)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

st.set_page_config(page_title="Evaluation — Malaria Severity Triage Aid", page_icon="🦟", layout="wide")
st.title("📊 Model Evaluation")
st.caption("Operator-facing. Metrics are computed on the held-out 20% test set.")

# Load from session state (set by app.py) or fall back to direct load
bundle = st.session_state.get("model_bundle")
if bundle is None:
    try:
        from services.predict import load_model
        bundle = load_model()
    except Exception as e:
        st.error(f"Model not loaded — run `python -m ml.train` first. Detail: {e}")
        st.stop()

m = bundle.get("metrics", {})
cvm = bundle.get("cv_metrics", {})

# --- Metrics table ---
st.header("Test-set Metrics")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Overall")
    o1, o2 = st.columns(2)
    o1.metric("Accuracy", f"{m.get('accuracy', 0):.1%}")
    o2.metric("AUC", f"{m.get('auc', 0):.3f}", help="Threshold-independent discrimination. ~0.50 = chance; this dataset's ceiling is ~0.58 across all model families.")

    st.subheader("Severe Class")
    c1, c2, c3 = st.columns(3)
    c1.metric("Recall", f"{m.get('recall_severe', 0):.1%}", help="Share of severe cases caught.")
    c2.metric("Precision", f"{m.get('precision_severe', 0):.1%}")
    c3.metric("F1", f"{m.get('f1_severe', 0):.1%}")

with col2:
    st.subheader("Confusion Matrix")
    cm = np.array(m.get("confusion_matrix", [[0, 0], [0, 0]]))
    fig, ax = plt.subplots(figsize=(4, 3))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Uncomplicated", "Severe"])
    disp.plot(ax=ax, colorbar=False, cmap="Reds")
    ax.set_title("Test Set")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Verify consistency (FR-008.3 / gap G-7)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    st.caption(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    if tp + fn > 0:
        recall_check = tp / (tp + fn)
        if abs(recall_check - m.get("recall_severe", 0)) > 0.01:
            st.warning(f"Metric–matrix mismatch detected: matrix recall = {recall_check:.3f}, reported = {m.get('recall_severe'):.3f}")

# --- Cross-validation ---
if cvm:
    st.header("5-Fold Cross-Validation (the headline — more stable than one 68-row split)")
    cols = st.columns(5)
    cols[0].metric("CV AUC", f"{cvm.get('cv_auc', 0):.3f}")
    cols[1].metric("CV Accuracy", f"{cvm.get('cv_accuracy', 0):.1%}")
    cols[2].metric("CV Severe Recall", f"{cvm.get('cv_recall_severe', 0):.1%}")
    cols[3].metric("CV Severe Precision", f"{cvm.get('cv_precision_severe', 0):.1%}")
    cols[4].metric("CV Severe F1", f"{cvm.get('cv_f1_severe', 0):.1%}")

# --- Operating-point tradeoff (honest reporting) ---
tradeoff = bundle.get("tradeoff")
if tradeoff:
    st.header("Decision-threshold tradeoff (5-fold CV)")
    st.caption(
        "Accuracy, precision and F1 trade directly against recall — you cannot raise "
        "all four at once. The model is deployed at the balanced point "
        f"(threshold = {bundle.get('threshold')}). Forcing recall ≥ {bundle.get('recall_target', 0.90):.0%} "
        f"would require threshold ≈ {bundle.get('recall_first_threshold', 'N/A')}, which collapses to "
        "'refer almost everyone' and is shown only for reference."
    )
    import pandas as pd
    tdf = pd.DataFrame(tradeoff)
    deployed = bundle.get("threshold")
    styled = tdf.style.format({"threshold": "{:.2f}", "recall": "{:.3f}",
                               "precision": "{:.3f}", "accuracy": "{:.3f}", "f1": "{:.3f}"})
    st.dataframe(styled, use_container_width=True, hide_index=True)

st.info(
    "**Why these numbers are modest — and honest.** Every model family tested "
    "(logistic regression, naive Bayes, random forest, gradient boosting, XGBoost, "
    "and a voting ensemble) scores AUC ~0.55–0.59 on this data. The 15 symptoms barely "
    "separate severe from uncomplicated cases (mean symptom count 6.6 vs 7.0; strongest "
    "single correlation ≈ 0.15). This is a property of the dataset, not the model: no "
    "amount of tuning, balancing, or synthetic oversampling adds signal that isn't there. "
    "Reported metrics use real held-out patients only."
)

# --- Training info ---
st.header("Training Configuration")
st.json({
    "version": bundle.get("version"),
    "trained_at": bundle.get("trained_at"),
    "seed": bundle.get("seed"),
    "operating_point": bundle.get("operating_point"),
    "threshold": bundle.get("threshold"),
    "use_smote": bundle.get("use_smote"),
    "n_train_real": bundle.get("n_train_real"),
    "n_train_synthetic": bundle.get("n_train_synthetic"),
    "n_test": bundle.get("n_test"),
    "severe_ratio_train": bundle.get("severe_ratio_train"),
    "severe_ratio_test": bundle.get("severe_ratio_test"),
    "dataset_ref": bundle.get("dataset_ref"),
})

st.markdown("---")
st.caption(
    "Deployed at the balanced operating point (max balanced accuracy). A missed severe "
    "case is clinically the costliest error, but on this dataset a recall-first threshold "
    "degenerates to referring everyone — so the persistent disclaimer and urgent-referral "
    "prompt (not a high recall number) carry the safety burden."
)
