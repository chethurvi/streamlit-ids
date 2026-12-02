
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

folder = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return joblib.load(folder / "model.joblib")


@st.cache_data
def load_examples():
    flows = pd.read_parquet(folder / "flows.parquet")
    predictions = pd.read_csv(folder / "predictions.csv")
    return flows, predictions


st.title("Explainable Network Intrusion Detection")
model_name = (folder / "model_name.txt").read_text(encoding="utf-8")
st.caption(f"Model: {model_name} | Attack threshold: probability > 0.50")

flows, predictions = load_examples()
flow_number = st.selectbox("Select a held-out flow", list(range(1, len(flows) + 1)))
position = flow_number - 1

# Run the fitted model on the selected flow.
flow = flows.iloc[[position]]
probability = float(load_model().predict_proba(flow)[0, 1])
prediction = "Attack" if probability > 0.50 else "Normal"
actual = predictions.iloc[position]["Actual"]

left, middle, right = st.columns(3)
left.metric("Actual label", actual)
middle.metric("Predicted label", prediction)
right.metric("Attack probability", f"{probability:.6%}")

st.subheader("SHAP waterfall for the selected flow")
st.image(str(folder / f"waterfall_{flow_number}.png"))

st.subheader("Mean absolute SHAP values")
st.image(str(folder / "shap_summary.png"))

with st.expander("View all held-out predictions"):
    st.dataframe(predictions, hide_index=True)
