from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/boundaryiq_model.joblib")
FEATURE_COLUMNS = [
    "runs_scored", "wickets_lost", "balls_remaining", "runs_required",
    "target", "current_run_rate", "required_run_rate", "wickets_remaining"
]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, "Trained model not found at models/boundaryiq_model.joblib."
    try:
        artifact = joblib.load(MODEL_PATH)
        return artifact["model"], "Model loaded successfully."
    except Exception as exc:
        return None, f"Could not load model: {exc}"

def predict_win_probability(model, features):
    row = pd.DataFrame([{c: float(features.get(c, 0)) for c in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS)
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)
    # Training target 1 means the team batting second eventually won.
    return float(probabilities[classes.index(1)])
