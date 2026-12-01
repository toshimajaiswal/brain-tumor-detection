import json
import os

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

from preprocess import RESCALE, preprocess_image

MODEL_DIR = "model"
INFO_PATH = os.path.join(MODEL_DIR, "model_info.json")

# Display names for the folder-based class names used in training
DISPLAY_NAMES = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}
# Alphabetical folder order = Keras flow_from_directory order.
# Used only when model/model_info.json is missing (legacy .h5 models).
DEFAULT_CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# Legacy models trained with pixels / 255
LEGACY_MODELS = {
    "custom_cnn": "custom_cnn_model.h5",
    "vgg16": "vgg16_model.h5",
}
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "vgg16": "VGG16 (Transfer Learning)",
}

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠", layout="centered")

st.title("🧠 Brain Tumor Detection")
st.write("Upload a brain MRI image to classify the type of brain tumor.")
st.warning(
    "⚠️ For educational and research purposes only. This tool is **not** a medical "
    "device and must not be used for diagnosis. Always consult a qualified radiologist."
)


# --------------------------------------------------
# Model discovery
# --------------------------------------------------
def discover_models():
    """
    Prefer models produced by the current train.py (listed in model_info.json,
    with their own preprocessing); fall back to the legacy .h5 files.
    """
    info = {}
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH) as f:
            info = json.load(f)

    class_names = info.get("class_names") or DEFAULT_CLASS_NAMES
    available = {}
    for key, label in MODEL_LABELS.items():
        entry = info.get("models", {}).get(key)
        if entry and os.path.exists(os.path.join(MODEL_DIR, entry["file"])):
            available[label] = (os.path.join(MODEL_DIR, entry["file"]), entry["preprocessing"])
        elif os.path.exists(os.path.join(MODEL_DIR, LEGACY_MODELS[key])):
            available[label] = (os.path.join(MODEL_DIR, LEGACY_MODELS[key]), RESCALE)
    return class_names, available


@st.cache_resource(show_spinner="Loading model...")
def load_selected_model(model_path):
    # compile=False: inference only, skips restoring optimizer state (faster)
    return load_model(model_path, compile=False)


class_names, models = discover_models()
if not models:
    st.error(f"No trained models found in `{MODEL_DIR}/`. Run `python train.py` first.")
    st.stop()

model_choice = st.selectbox("Select Model", list(models.keys()))
model_path, preprocessing_mode = models[model_choice]
model = load_selected_model(model_path)

# --------------------------------------------------
# Image upload
# --------------------------------------------------
uploaded_file = st.file_uploader("Upload Brain MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file)
        img.load()
    except (UnidentifiedImageError, OSError):
        st.error("Could not read this file as an image. Please upload a valid JPG or PNG.")
        st.stop()

    st.image(img, caption="Uploaded MRI Image", width="stretch")
    st.caption(
        "Note: the model always picks one of the 4 classes, even for images that are "
        "not brain MRIs, so only upload brain MRI scans."
    )

    # --------------------------------------------------
    # Prediction (image is processed in memory, no temp files)
    # --------------------------------------------------
    if st.button("Predict", type="primary"):
        with st.spinner("Analysing image..."):
            processed_img = preprocess_image(img, mode=preprocessing_mode)
            predictions = model.predict(processed_img, verbose=0)[0]

        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        label = DISPLAY_NAMES.get(class_names[predicted_class], class_names[predicted_class])

        st.success(f"🩺 Prediction: **{label}**")
        st.info(f"🔍 Confidence: **{confidence * 100:.2f}%**")

        st.subheader("Probability for each class")
        for name, prob in sorted(zip(class_names, predictions), key=lambda p: -p[1]):
            st.progress(float(prob), text=f"{DISPLAY_NAMES.get(name, name)}: {prob * 100:.2f}%")
