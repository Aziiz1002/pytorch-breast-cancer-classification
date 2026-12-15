import os
import joblib
import numpy as np
import streamlit as st
import torch
from torch import nn

st.set_page_config(page_title="MLP Breast Cancer Demo", page_icon="🧪")
st.title("Breast Cancer Classification — MLP Demo")
st.warning("Educational demonstration only. This is not a medical diagnostic tool.")

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "mlp_model.pt")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.joblib")

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, activation):
        super().__init__()
        acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        layers, n_in = [], input_dim
        for n_hidden in hidden_dims:
            layers.extend([nn.Linear(n_in, n_hidden), acts[activation]()])
            n_in = n_hidden
        layers.append(nn.Linear(n_in, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

@st.cache_resource
def load_artifacts():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = MLP(checkpoint["input_dim"], checkpoint["hidden_dims"], checkpoint["activation"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scaler = joblib.load(SCALER_PATH)
    return model, scaler, checkpoint["feature_names"]

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error("Model artifacts not found. Run the notebook through the artifact-export cell first.")
    st.stop()

model, scaler, feature_names = load_artifacts()
st.write("Enter the 30 feature values below. Defaults are the dataset feature means.")
defaults = {
    "mean radius":14.1, "mean texture":19.3, "mean perimeter":92.0, "mean area":654.0,
    "mean smoothness":0.096, "mean compactness":0.104, "mean concavity":0.089,
    "mean concave points":0.049, "mean symmetry":0.181, "mean fractal dimension":0.063,
    "radius error":0.405, "texture error":1.216, "perimeter error":2.866, "area error":40.3,
    "smoothness error":0.007, "compactness error":0.025, "concavity error":0.032,
    "concave points error":0.012, "symmetry error":0.020, "fractal dimension error":0.0038,
    "worst radius":16.3, "worst texture":25.7, "worst perimeter":107.0, "worst area":880.0,
    "worst smoothness":0.132, "worst compactness":0.254, "worst concavity":0.273,
    "worst concave points":0.115, "worst symmetry":0.290, "worst fractal dimension":0.084
}
values = []
with st.form("input_form"):
    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        with cols[i % 3]:
            values.append(st.number_input(feature, value=float(defaults.get(feature, 0.0)),
                                          format="%.6f", key=feature))
    submitted = st.form_submit_button("Predict")

if submitted:
    x = np.asarray(values, dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x)
    with torch.no_grad():
        logit = model(torch.tensor(x_scaled, dtype=torch.float32)).item()
        probability_malignant = float(torch.sigmoid(torch.tensor(logit)).item())
    predicted = "Malignant" if probability_malignant >= 0.5 else "Benign"
    st.subheader(f"Model output: {predicted}")
    st.metric("Estimated malignant-class probability", f"{probability_malignant:.1%}")
    st.caption("This probability is a model output, not a clinical risk estimate. Consult a qualified healthcare professional for medical interpretation.")
