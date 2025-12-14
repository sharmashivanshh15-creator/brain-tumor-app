import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import urllib.request

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

# -------------------------------
# Load Model from Hugging Face
# -------------------------------
@st.cache_resource
def load_model():
    model_url = "https://huggingface.co/Shivanshsharma/brain-tumor-cnn/resolve/main/brain_tumor_cnn.h5"
    model_path = "brain_tumor_cnn.h5"

    if not os.path.exists(model_path):
        with st.spinner("Downloading model..."):
            urllib.request.urlretrieve(model_url, model_path)

    return tf.keras.models.load_model(model_path)

model = load_model()

# -------------------------------
# Image Preprocessing
# -------------------------------
def preprocess_image(image):
    image = image.resize((150, 150))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# -------------------------------
# UI
# -------------------------------
st.title("🧠 Brain Tumor Detection")
st.markdown(
    "Upload an **MRI scan image** to check whether a **brain tumor** is present."
)

uploaded_file = st.file_uploader(
    "📤 Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Image", width=300)

    processed_image = preprocess_image(image)

    with st.spinner("Analyzing MRI scan..."):
        prediction = model.predict(processed_image)[0][0]

    confidence = prediction if prediction > 0.5 else 1 - prediction
    confidence = confidence * 100

    st.markdown("---")

    if prediction > 0.5:
        st.error(f"⚠️ **Tumor Detected**\n\nConfidence: **{confidence:.2f}%**")
    else:
        st.success(f"✅ **No Tumor Detected**\n\nConfidence: **{confidence:.2f}%**")

    st.markdown("---")
    st.caption(
        "⚠️ **Disclaimer:** This tool is for educational purposes only and should not be used as a medical diagnosis."
    )