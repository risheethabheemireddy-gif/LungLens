"""LungLens browser app for Render. Research demonstration only."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT
GATE_PATH = RESULTS / "chest_gate.tflite"
GATE_CONFIG = RESULTS / "chest_gate.json"
CLASSIFIER_PATH = RESULTS / "mobilenetv2_pooled.tflite"
METRICS_PATH = RESULTS / "mobilenetv2_pooled_metrics.json"
SIZE = (224, 224)

st.set_page_config(page_title="LungLens | Chest X-ray screening", page_icon="🫁", layout="wide")

@st.cache_resource(show_spinner="Loading LungLens models…")
def load_models():
    required = [GATE_PATH, GATE_CONFIG, CLASSIFIER_PATH, METRICS_PATH]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files: " + ", ".join(missing))
    gate_config = json.loads(GATE_CONFIG.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    gate_threshold = float(gate_config["threshold"])
    threshold = float(metrics["threshold_selected_on_validation"])
    if not 0 <= gate_threshold <= 1 or not 0 <= threshold <= 1:
        raise ValueError("A model threshold is outside the valid 0–1 range.")
    gate = Interpreter(model_path=str(GATE_PATH))
    classifier = Interpreter(model_path=str(CLASSIFIER_PATH))
    shape = tuple(int(n) for n in classifier.get_input_details()[0]["shape"][1:])
    if shape != (224, 224, 1):
        raise ValueError(f"Unexpected classifier input shape: {shape}")
    return gate, classifier, gate_threshold, threshold, metrics

# The interpreters are shared by all sessions and are not thread-safe.
@st.cache_resource
def model_lock():
    return threading.Lock()

def run_model(model, batch) -> float:
    with model_lock():
        model.allocate_tensors()
        model.set_tensor(model.get_input_details()[0]["index"], batch)
        model.invoke()
        return float(model.get_tensor(model.get_output_details()[0]["index"]).reshape(-1)[0])

def predict(image: Image.Image, models):
    gate, classifier, gate_threshold, threshold, metrics = models
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    gate_input = np.asarray(rgb, dtype=np.float32)[None, ...]
    chest_score = run_model(gate, gate_input)
    if not np.isfinite(chest_score) or not 0 <= chest_score <= 1:
        raise ValueError("The chest-image validation model returned an invalid score.")
    if chest_score < gate_threshold:
        return "REJECTED", None, chest_score, threshold, metrics

    gray = image.convert("L")
    gray = gray.resize(SIZE, Image.Resampling.BILINEAR)
    gray_array = np.asarray(gray, dtype=np.uint8)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_array)
    classifier_input = enhanced.astype(np.float32)[None, ..., None]
    probability = run_model(classifier, classifier_input)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The pneumonia model returned an invalid probability.")
    result = "PNEUMONIA" if probability >= threshold else "NORMAL"
    return result, probability, chest_score, threshold, metrics

st.markdown("""
<style>
.main {max-width: 1120px; padding-top: 2rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#10233f,#1d4ed8); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#dbeafe; margin:.35rem 0 0 0;}
.note {padding: .9rem 1rem; border-radius: 12px; background:#fff7e6; color:#805b12; border:1px solid #f3dfb0;}
</style>
<div class="hero"><h1>🫁 LungLens</h1><p>Chest X-ray screening · MobileNetV2 · Research demonstration</p></div>
""", unsafe_allow_html=True)

st.markdown("Upload a chest X-ray image to run the image check and pneumonia screening model.")
st.markdown('<div class="note"><b>Research use only.</b> LungLens is not a medical device. It does not provide a diagnosis and must not be used for treatment decisions. A qualified clinician must interpret medical images.</div>', unsafe_allow_html=True)

try:
    models = load_models()
except Exception as exc:
    st.error(f"Models are not ready: {exc}")
    st.info("Add the four required files to the repository's results/ folder, then redeploy.")
    st.stop()

with st.sidebar:
    st.subheader("Model details")
    st.write("**Classifier:** MobileNetV2 · pooled patient-separated split")
    st.write(f"**Test accuracy:** {float(models[4].get('test_accuracy', 0)):.1%}")
    if models[4].get("test_roc_auc") is not None:
        st.write(f"**Test ROC AUC:** {float(models[4]['test_roc_auc']):.3f}")
    st.write(f"**Pneumonia threshold:** {models[3]:.3f}")
    st.caption("Metrics are from the saved evaluation report and are not a guarantee of performance on new hospitals or populations.")

uploaded = st.file_uploader("Choose a chest X-ray", type=["png", "jpg", "jpeg", "bmp"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns([1.1, 1])
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            if st.button("Analyze image", type="primary", use_container_width=True):
                with st.spinner("Checking image and analyzing…"):
                    result, probability, chest_score, threshold, metrics = predict(image, models)
                if result == "REJECTED":
                    st.warning("Image rejected — this image did not pass the chest X-ray check.")
                    st.write(f"Chest X-ray check score: {chest_score:.1%}")
                    st.caption("No pneumonia score was produced.")
                elif result == "PNEUMONIA":
                    st.error("PNEUMONIA — the model flagged this image.")
                    st.metric("Model probability", f"{probability:.1%}")
                    st.caption("This is not a diagnosis. Please have the image assessed by a qualified clinician.")
                else:
                    st.success("NORMAL — the model did not flag this image.")
                    st.metric("Model probability", f"{probability:.1%}")
                    st.caption("A negative model result does not rule out disease. Please consult a qualified clinician about symptoms or concerns.")
                st.write(f"Chest X-ray check score: {chest_score:.1%}")
    except Exception as exc:
        st.error(f"Could not process this file: {exc}")
else:
    st.info("Select a JPG, JPEG, PNG, or BMP image to begin.")
