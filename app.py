"""Main Streamlit entry point — loads model, sets theme, shows first-run notice."""
import os
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Malaria Severity Triage Aid",
    page_icon="🦟",
    layout="centered",
    initial_sidebar_state="expanded",
)

ARTIFACT_PATH = os.environ.get(
    "MODEL_PATH",
    str(Path(__file__).parent / "artifacts" / "model.pkl"),
)

# Load model at startup (cached across reruns/users)
try:
    from services.predict import FeatureContractMismatch, ModelNotLoaded, load_model
    bundle = load_model(ARTIFACT_PATH)
    st.session_state["model_bundle"] = bundle
    st.session_state["model_error"] = None
except ModelNotLoaded as e:
    st.session_state["model_bundle"] = None
    st.session_state["model_error"] = (
        "The prediction model could not be loaded — contact the administrator. "
        f"Detail: {e}"
    )
except FeatureContractMismatch as e:
    st.session_state["model_bundle"] = None
    st.session_state["model_error"] = (
        "Model feature contract mismatch — the model artifact is incompatible "
        f"with this version of the app. Detail: {e}"
    )
except Exception as e:
    st.session_state["model_bundle"] = None
    st.session_state["model_error"] = f"Unexpected error loading model: {e}"

# First-run notice (FR-004)
if not st.session_state.get("first_run_seen"):
    st.session_state["first_run_seen"] = True
    st.info(
        "**Welcome to the Malaria Severity Triage Aid.**\n\n"
        "This tool uses a machine-learning model to predict whether a malaria case "
        "is likely *severe* or *uncomplicated*, based on patient symptoms. "
        "**It is a preliminary triage aid — not a medical diagnosis.** "
        "All predictions must be confirmed by a qualified clinician and laboratory testing.",
        icon="🦟",
    )

# Landing page content
st.title("🦟 Malaria Severity Triage Aid")
st.markdown(
    "Use the **Predict** page to enter patient symptoms and receive a triage prediction. "
    "See the **About** page for dataset and model information, "
    "and **Evaluation** for model performance metrics."
)

if st.session_state.get("model_error"):
    st.error(st.session_state["model_error"])
else:
    bundle = st.session_state.get("model_bundle")
    if bundle:
        m = bundle.get("metrics", {})
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{m.get('accuracy', '—'):.0%}" if m.get("accuracy") else "—")
        cols[1].metric("Severe Recall", f"{m.get('recall_severe', '—'):.0%}" if m.get("recall_severe") else "—")
        cols[2].metric("Severe Precision", f"{m.get('precision_severe', '—'):.0%}" if m.get("precision_severe") else "—")
        cols[3].metric("Severe F1", f"{m.get('f1_severe', '—'):.0%}" if m.get("f1_severe") else "—")
        st.caption(f"Model v{bundle.get('version', 'N/A')} · Trained {bundle.get('trained_at', 'N/A')[:10]} · "
                   f"Dataset: {bundle.get('dataset_ref', 'N/A')}")

st.markdown("---")
st.caption(
    "⚠️ Preliminary triage aid only. Not a substitute for clinical diagnosis, "
    "laboratory testing, or professional medical judgement."
)
