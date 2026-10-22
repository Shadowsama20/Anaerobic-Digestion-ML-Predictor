"""Gradio web interface for the anaerobic digestion methane yield predictor."""
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "rf_model.joblib"
FEATURES = ["pH_level", "temperature_C", "organic_loading_rate", "retention_time_days"]
model = joblib.load(MODEL_PATH)


def predict(ph, temperature, olr, retention):
    X = pd.DataFrame([[ph, temperature, olr, retention]], columns=FEATURES)
    return round(float(model.predict(X)[0]), 2)


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(6.5, 8.0, value=7.2, step=0.1, label="pH level"),
        gr.Slider(30, 55, value=38, step=0.5, label="Temperature (°C)"),
        gr.Slider(1.0, 4.0, value=2.5, step=0.1, label="Organic loading rate"),
        gr.Slider(15, 40, value=25, step=1, label="Retention time (days)"),
    ],
    outputs=gr.Number(label="Predicted methane yield (L CH₄)"),
    title="Anaerobic Digestion Methane Yield Predictor",
    description="Adjust the digester parameters to estimate methane yield with a Random Forest model.",
)

if __name__ == "__main__":
    demo.launch()
