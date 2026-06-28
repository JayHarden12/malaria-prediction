"""Symptom & demographic input form (FR-001, FR-005)."""
import streamlit as st

from ml.schema import SYMPTOM_FEATURES, SYMPTOM_LABELS, PatientInput


def render_form() -> tuple[PatientInput | None, list[str]]:
    """Renders the input form and returns (PatientInput, errors).

    Returns (None, errors) on validation failure, (PatientInput, []) on success.
    """
    errors: list[str] = []

    st.subheader("Patient Information")
    col1, col2 = st.columns(2)
    with col1:
        age_raw = st.number_input(
            "Age (years)", min_value=0, max_value=120, value=None,
            placeholder="Enter age", step=1,
        )
    with col2:
        gender_label = st.radio("Gender", ["Male", "Female"], horizontal=True)
    gender = 0 if gender_label == "Male" else 1

    st.subheader("Symptoms")
    st.caption("Check all symptoms currently present in the patient.")

    symptom_values: dict[str, int] = {}
    cols = st.columns(3)
    for i, feat in enumerate(SYMPTOM_FEATURES):
        with cols[i % 3]:
            checked = st.checkbox(SYMPTOM_LABELS[feat], key=f"sym_{feat}")
            symptom_values[feat] = 1 if checked else 0

    # Validation
    if age_raw is None:
        errors.append("Please enter the patient's age.")

    if not errors:
        try:
            inp = PatientInput(
                age=int(age_raw),
                gender=gender,
                **symptom_values,
            )
        except Exception as e:
            errors.append(str(e))
            inp = None
    else:
        inp = None

    if inp and inp.symptom_count() == 0:
        # Warn but allow (FR-005)
        st.warning(
            "No symptoms selected. The prediction will be low-confidence. "
            "Please check any symptoms the patient is experiencing."
        )

    return inp, errors
