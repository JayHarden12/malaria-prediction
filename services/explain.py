"""Optional SHAP-based feature contribution explanations (FR-006)."""
from typing import Optional

import numpy as np

from ml.schema import FEATURE_ORDER, SYMPTOM_LABELS, PatientInput

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False


def top_contributors(bundle, inp: PatientInput, n: int = 5) -> Optional[list[dict]]:
    if not _SHAP_AVAILABLE:
        return None
    try:
        clf = bundle["estimator"]
        explainer = shap.TreeExplainer(clf)
        vector = np.array(inp.to_vector())
        shap_vals = explainer.shap_values(vector)
        # For binary XGBoost, shap_values returns a single array (log-odds of class 1)
        if isinstance(shap_vals, list):
            vals = shap_vals[1][0]
        else:
            vals = shap_vals[0]
        pairs = sorted(
            zip(FEATURE_ORDER, vals), key=lambda x: abs(x[1]), reverse=True
        )
        return [
            {
                "feature": feat,
                "label": SYMPTOM_LABELS.get(feat, feat.replace("_", " ").title()),
                "shap": round(float(val), 4),
                "direction": "increases severity risk" if val > 0 else "decreases severity risk",
            }
            for feat, val in pairs[:n]
        ]
    except Exception:
        return None
