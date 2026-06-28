import pickle
from pathlib import Path

import streamlit as st

from ml.schema import FEATURE_ORDER, PatientInput

ARTIFACT_PATH = Path(__file__).parent.parent / "artifacts" / "model.pkl"


class ModelNotLoaded(Exception):
    pass


class FeatureContractMismatch(Exception):
    pass


@st.cache_resource
def load_model(path: str = str(ARTIFACT_PATH)):
    p = Path(path)
    if not p.exists():
        raise ModelNotLoaded(f"Model artifact not found at {p}.")
    with open(p, "rb") as f:
        bundle = pickle.load(f)
    if bundle.get("feature_order") != FEATURE_ORDER:
        raise FeatureContractMismatch(
            "Feature order in model artifact does not match the UI contract. "
            "Please retrain the model."
        )
    return bundle


def predict_severity(bundle, inp: PatientInput) -> dict:
    clf = bundle["estimator"]
    threshold = bundle.get("threshold", 0.5)
    proba = float(clf.predict_proba(inp.to_vector())[0][1])
    label = "severe" if proba >= threshold else "uncomplicated"
    return {"label": label, "probability_severe": proba, "threshold": threshold}


def confidence_band(prob: float) -> str:
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Medium"
    return "High"
