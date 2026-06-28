"""About / Model Card page (FR-011)."""
import streamlit as st

st.set_page_config(page_title="About — Malaria Severity Triage Aid", page_icon="🦟", layout="centered")
st.title("ℹ️ About & Model Card")

bundle = st.session_state.get("model_bundle")
if bundle is None:
    try:
        from services.predict import load_model
        bundle = load_model()
    except Exception:
        bundle = None

st.header("Dataset")
st.markdown(
    """
**Source:** Adeboye, N., Abimbola, O. & Folorunso, S. (2020).
*A dataset of malaria patients' symptoms and severity in Ogun State, Nigeria.*
**Data in Brief**, Elsevier. doi:10.1016/j.dib.2019.105130

| Property | Value |
|---|---|
| Records | 337 patients |
| Site | Federal Polytechnic Ilaro Medical Centre, Ogun State, Nigeria |
| Collection window | 4 weeks |
| Features | Age, gender + 15 binary symptoms |
| Target | Severity (0 = uncomplicated, 1 = severe) |

The dataset is fully anonymised — no patient-identifying information is included.
Ethical approval was obtained from the institution's Research Ethics Committee (CULREC).
"""
)

st.header("Model")
st.markdown(
    """
**Algorithm:** XGBoost (eXtreme Gradient Boosting) — a gradient-boosting ensemble of shallow decision trees.

**Training:**
- 80 % training / 20 % test split, stratified by severity class, fixed `random_state=42`
- Reported metrics use **real held-out patients only**; 5-fold stratified cross-validation is the headline estimate (more stable than one 68-row split)
- Hyperparameters: `n_estimators=400`, `learning_rate=0.03`, `max_depth=3`, `reg_lambda=2.0`, `min_child_weight=2`
- Operating point: **balanced** (threshold ≈ 0.49, chosen to maximise balanced accuracy)
- SMOTE oversampling was implemented and tested but **disabled** in the shipped model — on this data it did not improve discrimination (CV AUC 0.567 → 0.555). Available via `python -m ml.train --smote`.

**Honest performance note.** Across seven model families (logistic regression, naive Bayes,
random forest, extra trees, gradient boosting, XGBoost, voting ensemble) the discrimination
ceiling on this dataset is **AUC ≈ 0.55–0.59** — only marginally above chance. The 15 symptoms
barely separate severe from uncomplicated malaria (mean symptom count 6.6 vs 7.0; strongest
single correlation ≈ 0.15). This is a limitation of the **data**, not the algorithm: no tuning,
class-balancing, or synthetic oversampling can add signal that the symptoms do not carry.
"""
)

if bundle:
    m = bundle.get("metrics", {})
    cvm = bundle.get("cv_metrics", {})
    st.subheader("Reported performance (held-out test set)")
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{m.get('accuracy', 0):.1%}")
    cols[1].metric("Severe Recall", f"{m.get('recall_severe', 0):.1%}")
    cols[2].metric("Severe Precision", f"{m.get('precision_severe', 0):.1%}")
    cols[3].metric("Severe F1", f"{m.get('f1_severe', 0):.1%}")
    if cvm:
        st.subheader("5-fold cross-validation")
        cols2 = st.columns(4)
        cols2[0].metric("CV Accuracy", f"{cvm.get('cv_accuracy', 0):.1%}")
        cols2[1].metric("CV Severe Recall", f"{cvm.get('cv_recall_severe', 0):.1%}")
        cols2[2].metric("CV Severe Precision", f"{cvm.get('cv_precision_severe', 0):.1%}")
        cols2[3].metric("CV Severe F1", f"{cvm.get('cv_f1_severe', 0):.1%}")
    st.caption(
        f"Model version {bundle.get('version', 'N/A')} · "
        f"Trained {bundle.get('trained_at', 'N/A')[:10]} · "
        f"Train n={bundle.get('n_train_real')} · Test n={bundle.get('n_test')} · "
        f"AUC {bundle.get('metrics', {}).get('auc', 'N/A')}"
    )

st.header("Intended Use")
st.markdown(
    """
This tool is intended as a **preliminary triage aid** to assist frontline and community health workers
in identifying patients who may have severe malaria and require urgent referral.

**Appropriate uses:**
- Supporting preliminary triage in low-resource or remote settings where laboratory testing is unavailable
- Helping health workers prioritise patients for urgent referral

**Inappropriate uses:**
- Replacing clinical diagnosis or laboratory confirmation (microscopy / RDT)
- Making treatment or dosage decisions
- Use in patients with conditions other than suspected malaria
"""
)

st.header("Limitations")
st.markdown(
    """
- **Small, single-site dataset:** 337 patients from one facility over four weeks — results may not generalise.
- **Severity only:** the model predicts severe vs. uncomplicated malaria given that malaria is already suspected; it does *not* diagnose malaria.
- **Symptom-based:** no laboratory values — predictions carry inherent uncertainty.
- **Dataset age:** collected 2019; local epidemiology may have changed.
- **No treatment guidance:** the system outputs a triage flag only.
"""
)

st.header("Ethics & Privacy")
st.markdown(
    """
- Training data is fully anonymised; no personally identifiable information is collected or stored.
- This application collects no patient-identifying data at inference time.
- Ethical approval for the source dataset was granted by the institution's research ethics committee (CULREC).
"""
)

st.markdown("---")
st.caption(
    "⚠️ Preliminary triage aid only. Not a substitute for clinical diagnosis, "
    "laboratory testing, or professional medical judgement."
)
