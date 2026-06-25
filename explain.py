# explain.py  ── FIXED: handles both old and new SHAP APIs
import numpy as np
import pandas as pd

def explain_prediction(model, X: pd.DataFrame, feature_names: list):
    """
    Returns (base_value, explanations) where explanations is a list of
    {"feature", "value", "impact"} dicts sorted by |impact| descending.
    """
    try:
        import shap
    except ImportError:
        # SHAP not installed — return empty gracefully
        return 0.0, []

    explainer = shap.TreeExplainer(model)

    try:
        # Modern SHAP (>= 0.40) — Explanation object
        explanation = explainer(X)
        values = explanation.values[0]

        # XGBoost binary: values shape is (n_features,) or (n_features, 2)
        if values.ndim == 2:
            values = values[:, 1]

        base_val = explanation.base_values[0]
        if hasattr(base_val, "__len__"):
            base_val = float(base_val[1])
        else:
            base_val = float(base_val)

    except Exception:
        # Legacy SHAP fallback
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            values   = shap_values[1][0]
            base_val = float(explainer.expected_value[1])
        else:
            values   = shap_values[0]
            base_val = float(explainer.expected_value)

    result = [
        {
            "feature": feature_names[i],
            "value":   float(X.iloc[0][feature_names[i]]),
            "impact":  float(values[i]),
        }
        for i in range(len(feature_names))
    ]

    result.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return base_val, result