"""Result display with label, confidence, disclaimer, and referral (FR-002–FR-004)."""
import streamlit as st

from services.predict import confidence_band


DISCLAIMER = (
    "⚠️ **This is a preliminary triage aid, not a medical diagnosis.** "
    "Always confirm with a clinician and laboratory testing (microscopy or RDT) "
    "before making any treatment decisions."
)

REFERRAL = (
    "🚨 **URGENT: Refer this patient for clinical care and laboratory confirmation immediately.** "
    "Severe malaria requires prompt medical attention."
)


def render_result(result: dict, low_signal: bool = False, contributors=None):
    label = result["label"]
    prob = result["probability_severe"]
    band = confidence_band(prob)
    is_severe = label == "severe"

    # Persistent disclaimer (FR-004)
    st.info(DISCLAIMER)

    if is_severe:
        st.error(REFERRAL)
        color = "red"
        label_display = "🔴 SEVERE"
    else:
        color = "green"
        label_display = "🟢 UNCOMPLICATED"

    st.markdown(f"## Prediction: **{label_display}**")

    # Confidence cue (FR-003)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Severe-class probability", f"{prob:.1%}")
    with col2:
        st.metric("Confidence band", band)

    # Progress bar as visual cue
    st.progress(prob, text=f"Severe probability: {prob:.1%}")

    if abs(prob - result.get("threshold", 0.5)) < 0.1:
        st.warning(
            "This result is near the decision boundary — confidence is borderline. "
            "Clinical assessment is especially important."
        )

    if low_signal:
        st.warning("No symptoms were selected — this result is low-confidence.")

    # Feature contributions (FR-006, optional)
    if contributors:
        with st.expander("Top contributing factors (model attribution)"):
            st.caption(
                "These are the input features that most influenced this prediction. "
                "This is model attribution — not clinical reasoning."
            )
            for c in contributors:
                arrow = "↑" if c["shap"] > 0 else "↓"
                st.write(f"**{c['label']}** {arrow} {c['direction']} (SHAP: {c['shap']:.3f})")

    if not is_severe:
        st.info(
            "An 'uncomplicated' prediction does not rule out malaria or other conditions. "
            "Please still seek clinical confirmation."
        )
