import streamlit as st
import numpy as np
import tempfile
import os

from tensorflow.keras.models import load_model
from preprocess import preprocess_image

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Brain Tumor Detection",
    layout="centered"
)

st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI image to classify the type of brain tumor.")

# --------------------------------------------------
# Model selection
# --------------------------------------------------
MODEL_OPTIONS = {
    "Custom CNN": "model/custom_cnn_model.h5",
    "VGG16 (Transfer Learning)": "model/vgg16_model.h5"
}

model_choice = st.selectbox("Select Model", list(MODEL_OPTIONS.keys()))

@st.cache_resource
def load_selected_model(model_path):
    return load_model(model_path)

model = load_selected_model(MODEL_OPTIONS[model_choice])

# --------------------------------------------------
# Class labels (MUST match training order)
# --------------------------------------------------
CLASS_LABELS = {
    0: "Glioma Tumor",
    1: "Meningioma Tumor",
    2: "No Tumor",
    3: "Pituitary Tumor"
}

# --------------------------------------------------
# Image upload
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded MRI Image", use_column_width=True)

    # Save uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        img_path = temp_file.name

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------
    if st.button("Predict"):
        try:
            processed_img = preprocess_image(img_path)
            predictions = model.predict(processed_img)[0]

            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class]

            st.success(f"🩺 Prediction: **{CLASS_LABELS[predicted_class]}**")
            st.info(f"🔍 Confidence: **{confidence * 100:.2f}%**")

        finally:
            # Clean up temp file
            os.remove(img_path)
