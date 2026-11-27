"""
AGROGUARD AI - SINGLE FILE EDITION
Run:
    pip install streamlit tensorflow opencv-python-headless pillow numpy pandas plotly reportlab
    streamlit run agroguard_ai.py

Optional trained model:
    Place disease_classifier.keras beside this file in a folder named models/
    Place class_labels.json in models/ as a JSON list, e.g. ["Tomato___Early_blight", ...]
Without a trained model, the app will still run, but it will NOT invent disease predictions.
Severity is an experimental green-pixel estimate, not a validated disease segmentation model.
"""

from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import plotly.express as px
except ImportError:
    px = None

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
except ImportError:
    canvas = None

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except Exception:
    load_model = None
    preprocess_input = None


# ---------------------------- CONFIGURATION ----------------------------

APP_TITLE = "AgroGuard AI"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "disease_classifier.keras"
LABELS_PATH = BASE_DIR / "models" / "class_labels.json"
DB_PATH = BASE_DIR / "agroguard_history.db"
RECOMMENDATIONS_PATH = BASE_DIR / "diseases.json"

st.set_page_config(page_title=APP_TITLE, page_icon="🌱", layout="wide")

CUSTOM_CSS = """
<style>
.main {background: #f7faf7;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; color: white;
       background: linear-gradient(120deg,#123d2a,#26734d);}
.hero h1 {font-size: 2.2rem; margin-bottom: .25rem;}
.hero p {opacity: .9; margin: 0;}
div[data-testid="stMetric"] {background:white; border:1px solid #e5eee7;
  padding:14px; border-radius:14px;}
.small-note {color:#65756a; font-size:.88rem;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------- DATABASE ----------------------------

def db_connect():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            crop TEXT,
            prediction TEXT,
            confidence REAL,
            severity REAL,
            severity_label TEXT,
            notes TEXT
        )
    """)
    con.commit()
    return con


def save_scan(filename, crop, prediction, confidence, severity, severity_label, notes=""):
    with db_connect() as con:
        con.execute(
            """INSERT INTO scans
            (created_at, filename, crop, prediction, confidence, severity, severity_label, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().isoformat(timespec="seconds"), filename, crop,
             prediction, confidence, severity, severity_label, notes)
        )
        con.commit()


def get_scans():
    with db_connect() as con:
        return pd.read_sql_query("SELECT * FROM scans ORDER BY id DESC", con)


# ---------------------------- IMAGE PROCESSING ----------------------------

def read_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    return image


def validate_image(image):
    if image is None:
        return False, "No image was provided."
    if image.width < 64 or image.height < 64:
        return False, "Image is too small. Upload an image at least 64 × 64 pixels."
    if image.width > 10000 or image.height > 10000:
        return False, "Image dimensions are unusually large. Please resize it."
    return True, "Image accepted."


def estimate_severity(image):
    """
    Experimental visual proxy only:
    estimates the percentage of pixels outside a broad green HSV range.
    It is NOT a disease-specific lesion detector and must not be treated as
    an agronomic diagnosis.
    """
    if cv2 is None:
        return None, "OpenCV is not installed."
    rgb = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower_green = np.array([25, 35, 25], dtype=np.uint8)
    upper_green = np.array([100, 255, 255], dtype=np.uint8)
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    non_green = 255 - green_mask
    # Exclude very low-saturation background pixels from the rough estimate.
    saturation = hsv[:, :, 1]
    relevant = saturation > 25
    denom = int(np.count_nonzero(relevant))
    if denom == 0:
        return 0.0, "No sufficiently saturated pixels found."
    affected = int(np.count_nonzero((non_green > 0) & relevant))
    percent = float(100.0 * affected / denom)
    return round(min(100.0, max(0.0, percent)), 2), (
        "Experimental non-green pixel estimate. Background, lighting, crop variety "
        "and natural leaf colour can affect this value."
    )


def severity_band(value):
    if value is None:
        return "Unavailable"
    if value < 15:
        return "Low visual deviation"
    if value < 35:
        return "Moderate visual deviation"
    return "High visual deviation"


# ---------------------------- MODEL INFERENCE ----------------------------

@st.cache_resource
def load_classifier():
    if load_model is None or not MODEL_PATH.exists():
        return None, None, "No trained model found. Add models/disease_classifier.keras."
    try:
        model = load_model(MODEL_PATH)
        labels = json.loads(LABELS_PATH.read_text()) if LABELS_PATH.exists() else None
        if not labels:
            return None, None, "Model labels missing. Add models/class_labels.json."
        return model, labels, None
    except Exception as exc:
        return None, None, f"Could not load model: {exc}"


def classify_image(image):
    model, labels, error = load_classifier()
    if error:
        return None, None, error
    resized = image.convert("RGB").resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    if preprocess_input is not None:
        arr = preprocess_input(arr)
    probabilities = model.predict(arr, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return str(labels[index]), float(probabilities[index]), None


# ---------------------------- RECOMMENDATION KNOWLEDGE BASE ----------------------------

DEFAULT_RECOMMENDATIONS = {
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "overview": "A fungal disease commonly associated with concentric lesions on older leaves.",
        "actions": [
            "Confirm the symptoms with a local agricultural expert before treatment.",
            "Remove heavily affected plant material where practical and avoid leaving infected debris in the field.",
            "Maintain suitable spacing and avoid prolonged leaf wetness.",
            "Use only locally registered plant-protection products and follow the label exactly."
        ],
        "source": "Starter guidance only. Verify with Maharashtra Department of Agriculture / KVK."
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "overview": "A potentially fast-spreading disease that can affect leaves, stems and fruit.",
        "actions": [
            "Seek prompt confirmation from a KVK or qualified agricultural officer.",
            "Avoid overhead irrigation and reduce leaf wetness where possible.",
            "Remove affected plant material according to local extension guidance.",
            "Use only registered products recommended for the crop and region."
        ],
        "source": "Starter guidance only. Verify with Maharashtra Department of Agriculture / KVK."
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "overview": "A disease that can cause leaf spotting and premature foliage decline.",
        "actions": [
            "Confirm the diagnosis and distinguish it from nutrient or weather stress.",
            "Use healthy planting material and manage crop residue.",
            "Avoid unnecessary leaf wetness and maintain field hygiene.",
            "Consult local extension services for region-specific management."
        ],
        "source": "Starter guidance only. Verify with Maharashtra Department of Agriculture / KVK."
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "overview": "A serious disease that may spread rapidly under favourable weather conditions.",
        "actions": [
            "Contact a local agricultural officer or KVK quickly for confirmation.",
            "Monitor nearby plants and follow local disease-alert advice.",
            "Avoid moving potentially infected plant material between fields.",
            "Use only locally registered products under expert and label guidance."
        ],
        "source": "Starter guidance only. Verify with Maharashtra Department of Agriculture / KVK."
    },
    "healthy": {
        "crop": "Not specified",
        "overview": "The model classified the submitted image as healthy.",
        "actions": [
            "Continue regular scouting because a single image cannot rule out all disease.",
            "Maintain balanced irrigation, nutrition and field sanitation.",
            "Recheck plants if symptoms appear or conditions change."
        ],
        "source": "General preventive guidance."
    }
}


def load_recommendations():
    if RECOMMENDATIONS_PATH.exists():
        try:
            data = json.loads(RECOMMENDATIONS_PATH.read_text())
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass
    return DEFAULT_RECOMMENDATIONS


def get_recommendation(prediction):
    data = load_recommendations()
    if prediction in data:
        return data[prediction]
    # Try matching the crop prefix to a starter entry.
    crop = prediction.split("___")[0] if "___" in prediction else "Unspecified"
    return {
        "crop": crop,
        "overview": "No verified disease-specific guidance is available in the local knowledge base.",
        "actions": [
            "Do not apply pesticide based only on this model output.",
            "Confirm the diagnosis with a Maharashtra Krishi Vigyan Kendra (KVK) or qualified agronomist.",
            "Record symptoms, crop stage, recent weather and affected area for expert assessment."
        ],
        "source": "No local verified recommendation entry found."
    }


# ---------------------------- REPORT GENERATION ----------------------------

def create_pdf_report(record):
    if canvas is None:
        return None
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 55
    pdf.setTitle("AgroGuard AI Scan Report")
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawString(48, y, "AgroGuard AI - Crop Scan Report")
    y -= 35
    pdf.setFont("Helvetica", 10)
    lines = [
        f"Date: {record['created_at']}",
        f"Image: {record['filename']}",
        f"Crop: {record['crop'] or 'Not specified'}",
        f"Model result: {record['prediction'] or 'Not available'}",
        f"Model confidence: {record['confidence']:.1%}" if record['confidence'] is not None else "Model confidence: Not available",
        f"Experimental visual estimate: {record['severity']:.2f}%" if record['severity'] is not None else "Experimental visual estimate: Not available",
        f"Visual estimate band: {record['severity_label'] or 'Not available'}",
        "",
        "Important limitations:",
        "This report is an AI-assisted screening aid, not a confirmed diagnosis.",
        "The severity value is an experimental colour-based estimate, not validated lesion segmentation.",
        "Confirm findings with a qualified agricultural expert before making crop-treatment decisions."
    ]
    for line in lines:
        if y < 65:
            pdf.showPage()
            y = height - 55
            pdf.setFont("Helvetica", 10)
        pdf.drawString(48, y, line[:115])
        y -= 19
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------- UI HELPERS ----------------------------

def hero():
    st.markdown(
        '<div class="hero"><h1>🌱 AgroGuard AI</h1>'
        '<p>Crop disease screening · Experimental severity analysis · Smart guidance</p></div>',
        unsafe_allow_html=True
    )


def show_dashboard():
    st.subheader("Dashboard")
    data = get_scans()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total scans", len(data))
    c2.metric("Model-classified scans", int(data["prediction"].notna().sum()) if not data.empty else 0)
    c3.metric("Average visual estimate", f"{data['severity'].dropna().mean():.1f}%" if not data.empty and data["severity"].notna().any() else "N/A")
    if data.empty:
        st.info("No scans yet. Open **New Scan** to upload a crop image.")
    else:
        st.markdown("#### Recent activity")
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)
        if px is not None and data["severity"].notna().any():
            chart_data = data.dropna(subset=["severity"]).copy()
            fig = px.bar(chart_data.head(15), x="created_at", y="severity",
                         hover_data=["filename", "prediction"],
                         title="Experimental visual estimate by scan")
            st.plotly_chart(fig, use_container_width=True)


def show_detection():
    st.subheader("New Crop Scan")
    st.write("Upload a clear image of a single crop leaf. The classifier only reports a result when a trained model and class labels are available.")
    uploaded = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png", "webp"], key="scan_upload")
    crop = st.text_input("Crop name (optional)", placeholder="e.g. Tomato, Potato, Cotton")
    notes = st.text_area("Field notes (optional)", placeholder="Crop stage, symptoms, location/conditions...")
    if uploaded:
        try:
            image = read_image(uploaded)
            valid, message = validate_image(image)
            if not valid:
                st.error(message)
                return
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Uploaded crop image", use_container_width=True)
            with right:
                st.success(message)
                with st.spinner("Analysing image..."):
                    prediction, confidence, model_error = classify_image(image)
                    severity, severity_note = estimate_severity(image)
                if prediction:
                    st.markdown("#### Classifier result")
                    st.write(f"**{prediction.replace('___', ' / ').replace('_', ' ')}**")
                    st.metric("Model confidence", f"{confidence:.1%}")
                else:
                    st.warning(model_error)
                    st.caption("No disease label has been guessed or fabricated.")
                st.markdown("#### Experimental severity estimate")
                if severity is not None:
                    st.metric("Non-green pixel estimate", f"{severity:.2f}%")
                    st.write(severity_band(severity))
                    st.caption(severity_note)
                else:
                    st.warning(severity_note)
                if st.button("Save scan to history", type="primary"):
                    save_scan(
                        uploaded.name, crop.strip() or None, prediction,
                        confidence, severity, severity_band(severity), notes
                    )
                    st.success("Scan saved to local history.")
                if prediction:
                    st.markdown("#### Suggested next steps")
                    rec = get_recommendation(prediction)
                    st.write(rec.get("overview", ""))
                    for action in rec.get("actions", []):
                        st.markdown(f"- {action}")
                    st.caption(rec.get("source", ""))
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")


def show_severity():
    st.subheader("Severity Analysis")
    st.warning("This is a rough colour-based visual proxy. It is not a validated measurement of disease severity.")
    uploaded = st.file_uploader("Upload a leaf image for visual estimation", type=["jpg", "jpeg", "png", "webp"], key="severity_upload")
    if uploaded:
        image = read_image(uploaded)
        valid, msg = validate_image(image)
        if not valid:
            st.error(msg)
            return
        value, note = estimate_severity(image)
        st.image(image, use_container_width=True)
        if value is not None:
            st.metric("Experimental non-green pixel estimate", f"{value:.2f}%")
            st.progress(int(value))
            st.write(f"Interpretation: **{severity_band(value)}**")
        st.caption(note)


def show_recommendations():
    st.subheader("Recommendation Library")
    st.write("These entries are starter educational guidance. They are not pesticide prescriptions.")
    data = load_recommendations()
    for disease, item in data.items():
        with st.expander(disease.replace("___", " / ").replace("_", " ")):
            st.write(item.get("overview", ""))
            for action in item.get("actions", []):
                st.markdown(f"- {action}")
            st.caption(item.get("source", ""))


def show_history():
    st.subheader("Scan History")
    data = get_scans()
    if data.empty:
        st.info("Your saved scans will appear here.")
        return
    st.dataframe(data, use_container_width=True, hide_index=True)
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("Download history as CSV", csv, "agroguard_history.csv", "text/csv")
    selected_id = st.selectbox("Choose a scan to generate a PDF report", data["id"].tolist())
    selected = data[data["id"] == selected_id].iloc[0].to_dict()
    pdf = create_pdf_report(selected)
    if pdf:
        st.download_button("Download scan report (PDF)", pdf, f"agroguard_scan_{selected_id}.pdf", "application/pdf")
    else:
        st.info("Install reportlab to enable PDF reports.")


def show_model_info():
    st.subheader("Model & Project Information")
    st.markdown("""
    **Expected model files**
    - `models/disease_classifier.keras`: trained Keras image classifier.
    - `models/class_labels.json`: JSON list of class names in the exact training output order.

    **Model architecture suggestion:** MobileNetV2 or EfficientNetB0 with transfer learning.

    **Important:** A model file is not included because a model must be trained and evaluated on a suitable dataset. The app deliberately does not invent a prediction when model files are absent.

    **Severity:** The current single-file implementation uses an experimental HSV colour heuristic. For defensible severity measurement, train and validate a segmentation model (for example U-Net) using leaf images with pixel-level lesion masks.

    **Local recommendations:** Add region- and crop-specific guidance to `diseases.json`, and verify it against current Maharashtra Department of Agriculture / ICAR / KVK guidance. Do not rely on generic pesticide suggestions.
    """)
    model, labels, error = load_classifier()
    if error:
        st.warning(error)
    else:
        st.success(f"Classifier loaded with {len(labels)} classes.")
        st.write(labels)


# ---------------------------- MAIN APP ----------------------------

def main():
    hero()
    st.sidebar.title("🌾 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Dashboard", "New Scan", "Severity Analysis", "Recommendations", "Scan History", "Model Info"]
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("AgroGuard AI · Prototype")
    if page == "Dashboard":
        show_dashboard()
    elif page == "New Scan":
        show_detection()
    elif page == "Severity Analysis":
        show_severity()
    elif page == "Recommendations":
        show_recommendations()
    elif page == "Scan History":
        show_history()
    elif page == "Model Info":
        show_model_info()
    st.markdown("---")
    st.caption("AgroGuard AI is a decision-support prototype. Confirm all findings with a qualified agricultural expert.")


if __name__ == "__main__":
    main()
