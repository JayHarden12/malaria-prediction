"""Prediction page (FR-001, FR-002, FR-003, FR-004, FR-005, FR-006, FR-012)."""
import os

import streamlit as st

from components.result_card import DISCLAIMER, render_result
from components.symptom_form import render_form
from services.predict import predict_severity

SHOW_EXPLANATION = os.environ.get("SHOW_EXPLANATION", "true").lower() == "true"

st.set_page_config(page_title="Predict — Malaria Severity Triage Aid", page_icon="🦟", layout="centered")
st.title("🩺 Symptom Assessment")

# Persistent disclaimer at top of predict page (defense in depth, FR-004)
st.info(DISCLAIMER)

bundle = st.session_state.get("model_bundle")
model_error = st.session_state.get("model_error")

if bundle is None and not model_error:
    try:
        from services.predict import load_model
        bundle = load_model()
        st.session_state["model_bundle"] = bundle
    except Exception as e:
        model_error = str(e)

if model_error or bundle is None:
    st.error(
        model_error or "The prediction model could not be loaded — contact the administrator."
    )
    st.stop()

# --- Input form ---
with st.form("symptom_form"):
    inp, errors = render_form()
    submitted = st.form_submit_button("🔍 Predict Severity", use_container_width=True)

if submitted:
    if errors:
        for e in errors:
            st.error(e)
    else:
        with st.spinner("Analysing symptoms…"):
            result = predict_severity(bundle, inp)

        low_signal = inp.symptom_count() == 0

        contributors = None
        if SHOW_EXPLANATION:
            try:
                from services.explain import top_contributors
                contributors = top_contributors(bundle, inp)
            except Exception:
                contributors = None

        st.markdown("---")
        render_result(result, low_signal=low_signal, contributors=contributors)

        st.session_state["last_result"] = result

        if st.button("🔄 New Prediction", use_container_width=True):
            # Clear inputs (FR-012)
            for key in list(st.session_state.keys()):
                if key.startswith("sym_") or key == "last_result":
                    del st.session_state[key]
            st.rerun()
