"""LungLens browser app for Render. Research demonstration only."""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import threading
from datetime import datetime, timedelta, timezone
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
    # same resize as training and the desktop app
    gray_array = cv2.resize(np.asarray(gray), SIZE, interpolation=cv2.INTER_AREA)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_array)
    classifier_input = enhanced.astype(np.float32)[None, ..., None]
    probability = run_model(classifier, classifier_input)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The pneumonia model returned an invalid probability.")
    result = "PNEUMONIA" if probability >= threshold else "NORMAL"
    return result, probability, chest_score, threshold, metrics

st.markdown("""<style>
.stApp{background:#f4f7fb;color:#162237}
header[data-testid="stHeader"]{display:none}
.block-container{max-width:1180px;padding:1rem 1.5rem}
[class*="st-key-card"]{background:#fff;border-radius:6px}
.top{display:flex;justify-content:space-between;align-items:center;background:#fff;padding:10px 24px}
.brand{font-size:30px;font-weight:700;color:#2159c9}
.sub,.muted{font-size:12px;color:#62738a}
.cap{font-size:12px;font-weight:700;color:#62738a}
.view{height:249px;background:#101a2b;color:#b7c6da;display:flex;align-items:center;justify-content:center}
.view img{max-width:100%;max-height:100%}
.badge{display:inline-block;padding:3px 10px;font-size:12px;font-weight:700}
.head{font-size:28px;font-weight:700;margin:8px 0 2px}
.score{font-size:40px;font-weight:700}
.bar{position:relative;height:12px;background:#dce5f0}
.fill{height:12px}
.mark{position:absolute;top:-5px;width:2px;height:22px;background:#162237}
.row{display:flex;justify-content:space-between;gap:12px;font-size:13px;padding:3px 0}
.row span{color:#62738a}
[data-testid="stFileUploaderDropzone"]{padding:0;background:none;border:0;min-height:0}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none}
[data-testid="stFileUploaderDropzone"] button{background:#2159c9;border:0;color:transparent;font-size:0;padding:8px 16px}
[data-testid="stFileUploaderDropzone"] button *{display:none}
[data-testid="stFileUploaderDropzone"] button::after{content:"Open X-ray";color:#fff;font-size:14px;font-weight:700}
.ready{color:#138263;background:#e5f6ef;padding:3px 10px;font-size:12px;font-weight:700}
.block-container{max-width:1366px;padding:0 25px 8px}
.top{padding:14px 28px}
[class*="st-key-card"]{border-color:#dce5f0;padding:14px 20px}
.stDownloadButton button,[data-testid="stPopover"] button,.stButton button{background:none;border:0;color:#162237;font-weight:700;white-space:nowrap}
button:disabled,button:disabled *{color:#8a8f98!important}
[data-testid="stExpander"] details{border:0}
.hist{width:100%;border-collapse:collapse;table-layout:fixed;font-size:13px;border:1px solid #9c978d}
.hist th{background:#f4f7fb;color:#62738a;text-align:left}
.hist th,.hist td{border:0;padding:4px 6px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.foot{text-align:center;font-size:12px;color:#62738a}
.stDownloadButton button,[data-testid="stPopover"] button,.stButton button{padding:8px 0}
.stDownloadButton button p,[data-testid="stPopover"] button p{overflow:visible;text-overflow:clip;font-size:13px}
[class*="st-key-card_history"]{padding-bottom:28px}
</style>""", unsafe_allow_html=True)

try:
    models = load_models()
except Exception as exc:
    st.error(f"Models are not ready: {exc}")
    st.stop()
threshold, metrics = models[3], models[4]
st.markdown('<div class="top"><div><div class="brand">LungLens</div><div class="sub">CHEST X-RAY SCREENING / RESEARCH DEMONSTRATION</div></div><div class="ready">Ready</div></div>', unsafe_allow_html=True)


state = st.session_state
state.setdefault("history", [])
state.setdefault("round", 0)

def clear():
    state.round += 1
    state.pop("current", None)

def card(key, title):
    box = st.container(border=True, key=f"card_{key}")
    box.markdown(f'<div class="cap">{title}</div>', unsafe_allow_html=True)
    return box

left, right = st.columns([6, 4])

with left:
    with card("image", "IMAGE PREVIEW"):
        view = st.empty()
        filename = st.empty()
        actions = st.columns([2, 2, 1.6, 1])
        uploaded = actions[0].file_uploader("Open a chest X-ray", type=["png", "jpg", "jpeg", "bmp"],
                                            key=f"upload{state.round}", label_visibility="collapsed")
        filename.caption("No file selected")
        view.markdown('<div class="view">Open a chest X-ray to preview it</div>', unsafe_allow_html=True)

current = None
if uploaded:
    try:
        data = uploaded.getvalue()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        filename.text(f"{uploaded.name}  ({image.width} x {image.height} px)")
        thumb = image.copy()
        thumb.thumbnail((800, 600))
        buffer = io.BytesIO()
        thumb.save(buffer, "PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        view.markdown(f'<div class="view"><img src="data:image/png;base64,{encoded}"></div>', unsafe_allow_html=True)
        digest = hashlib.sha256(data).hexdigest()
        current = state.get("current")
        if not current or current["id"] != digest:
            with st.spinner("Analyzing image..."):
                kind, probability, chest, _, _ = predict(image, models)
            now = datetime.now(timezone(timedelta(hours=5, minutes=30)))  # IST
            current = dict(id=digest, kind=kind, probability=probability, chest=chest,
                           name=uploaded.name, time=now)
            state.current = current
            state.history.insert(0, {"Time": now.strftime("%H:%M:%S"), "Image": uploaded.name,
                                     "Result": kind.title(),
                                     "Probability": "-" if probability is None else f"{probability:.1%}"})
    except Exception as exc:
        current = None
        st.error(f"Could not process this file: {exc}")

KINDS = {
    None: ("AWAITING IMAGE", "Ready to analyze", "Choose a chest X-ray to start.", "#62738a", "#f4f7fb"),
    "NORMAL": ("NEGATIVE SCREEN", "No pneumonia indicators", "A negative screen is not a clinical all-clear.", "#138263", "#e5f6ef"),
    "PNEUMONIA": ("POSITIVE SCREEN", "Possible pneumonia", "A qualified clinician should interpret the X-ray.", "#c44243", "#feeeee"),
    "REJECTED": ("IMAGE REJECTED", "Chest X-ray check failed", "No pneumonia score was produced.", "#a46a12", "#fff4dc"),
}
badge, title, detail, color, pale = KINDS[current["kind"] if current else None]
probability = current["probability"] if current else None
score = "&mdash;" if probability is None else f"{probability:.1%}"
gate = f"Chest X-ray check score {current['chest']:.0%}" if current else "Chest X-ray check pending"

report = ""
if current:
    report = "\n".join([
        "LungLens | Research screening report",
        f"Created: {current['time']:%Y-%m-%d %H:%M:%S} IST",
        f"Image: {current['name']}",
        f"Screen: {current['kind']}",
        f"Pneumonia probability: {'Unavailable' if probability is None else score}",
        f"Chest check score: {current['chest']:.1%}",
        f"Decision threshold: {threshold:.1%}",
        "Educational research only. Not a medical device or diagnosis."])

with left:
    _, a, b, c = actions
    a.download_button("Export report", report, "lunglens_report.txt", disabled=not current)
    with b.popover("Preview", disabled=not current):
        st.text(report)
    c.button("Clear", on_click=clear)
    with card("history", "SESSION HISTORY"):
        cols = ("Time", "Image", "Result", "Probability")
        head_row = "".join(f"<th>{c}</th>" for c in cols)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(row[c])}</td>" for c in cols) + "</tr>"
                       for row in state.history)
        st.markdown(f'<div style="max-height:90px;min-height:90px;overflow:auto;border:1px solid #9c978d">'
                    f'<table class="hist" style="border:0"><colgroup><col style="width:10%"><col style="width:58%">'
                    f'<col style="width:17%"><col style="width:15%"></colgroup><tr>{head_row}</tr>{body}</table></div>',
                    unsafe_allow_html=True)

with right:
    with card("result", "SCREENING RESULT"):
        st.markdown(f"""<div class="badge" style="color:{color};background:{pale}">{badge}</div>
<div class="head">{title}</div><div class="muted">{detail}</div><br>
<div class="cap">PNEUMONIA PROBABILITY</div><div class="score">{score}</div>
<div class="bar"><div class="fill" style="width:{(probability or 0) * 100}%;background:{color}"></div>
<div class="mark" style="left:{threshold * 100}%"></div></div>
<div class="muted" style="text-align:right;margin-top:8px">Threshold {threshold:.0%}</div>
<div class="muted">{gate}</div>""", unsafe_allow_html=True)
    with card("model", "MODEL AND EVALUATION"):
        rows = (("Model", "MobileNetV2 · pooled patient split"),
                ("Evaluation", "Pooled patient split"),
                ("Test accuracy", f"{metrics['test_accuracy']:.2%}"),
                ("ROC AUC", f"{metrics['test_roc_auc']:.3f}"),
                ("Decision threshold", f"{threshold:.1%}"))
        st.markdown("".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in rows), unsafe_allow_html=True)
        matrix = metrics.get("test_confusion_matrix")
        if matrix:
            with st.expander("View confusion matrix"):
                rows_html = "".join(f"<tr><th>Actual {label}</th><td>{row[0]}</td><td>{row[1]}</td></tr>"
                                    for label, row in zip(("NORMAL", "PNEUMONIA"), matrix))
                st.markdown(f'<table class="hist"><tr><th></th><th>Predicted NORMAL</th>'
                            f'<th>Predicted PNEUMONIA</th></tr>{rows_html}</table>', unsafe_allow_html=True)

st.markdown('<div class="foot">Educational research only · Not a medical device or diagnosis</div>', unsafe_allow_html=True)
status = f"Finished: {html.escape(current['name'])}" if current else "Open a chest X-ray to begin."
st.markdown(f'<div class="muted">{status}<br>Do not upload images showing patient names or details.</div>', unsafe_allow_html=True)
