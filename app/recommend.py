import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import os
import gdown

# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(page_title="🐟 Fish Species Classifier", layout="wide")

# -------------------------------------------------
# Custom CSS for modern UI
# -------------------------------------------------
st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
        font-family: 'Segoe UI', sans-serif;
    }
    .title {
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        color: #1f4e79;
    }
    .subheader {
        text-align: center;
        font-size: 20px;
        color: #4a4a4a;
    }
    .footer {
        text-align: center;
        font-size: 14px;
        color: #999999;
        padding-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🐟 Fish Species Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="subheader">Upload a fish image and choose a model to predict its category</div>', unsafe_allow_html=True)

# -------------------------------------------------
# Class Labels
# -------------------------------------------------
class_labels = [
    'animal fish', 'animal fish bass', 'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream', 'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet', 'fish sea_food red_sea_bream',
    'fish sea_food sea_bass', 'fish sea_food shrimp',
    'fish sea_food striped_red_mullet', 'fish sea_food trout'
]

# -------------------------------------------------
# Google Drive Model Links (Direct Download)
# -------------------------------------------------
model_drive_links = {
    "CNN": "https://drive.google.com/uc?id=1t5OTpYmnBWg18tp0l9nmlg_HUdZbOLw7",
    "VGG16": "https://drive.google.com/uc?id=1eqVEbz9u6EdlxHsldildlsRppl9pbi0q",
    "ResNet50": "https://drive.google.com/uc?id=1jDtXzUZEHK4ZUCs8zigSH_CnlRwxkzrK",
    "MobileNetV2": "https://drive.google.com/uc?id=1FDsgHu-4H4gaFUWYgnpEWEbN91gbV9kQ",
    "InceptionV3": "https://drive.google.com/uc?id=1WjVdzL8gzTgORE2ymUInJlryIj2FzS7y"
}

# -------------------------------------------------
# Ensure model exists locally, download if not
# -------------------------------------------------
def get_model_path(model_name):
    """
    Returns the local path for the model.
    If the file doesn't exist, downloads it from Google Drive.
    """
    os.makedirs("models", exist_ok=True)
    local_path = os.path.join("models", f"{model_name.lower()}_fish_model.h5")

    if not os.path.exists(local_path):
        st.warning(f"📥 Downloading {model_name} model... Please wait ⏳")
        gdown.download(model_drive_links[model_name], local_path, quiet=False)

    return local_path

# -------------------------------------------------
# Load model (cached to avoid reloading every time)
# -------------------------------------------------
@st.cache_resource
def load_selected_model(model_path):
    return tf.keras.models.load_model(model_path)

# -------------------------------------------------
# Model Selection
# -------------------------------------------------
model_choice = st.selectbox(
    "Select Model",
    ("CNN", "VGG16", "ResNet50", "MobileNetV2", "InceptionV3")
)

model_path = get_model_path(model_choice)
model = load_selected_model(model_path)

# -------------------------------------------------
# File Uploader
# -------------------------------------------------
uploaded_file = st.file_uploader("📤 Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    col1, col2 = st.columns(2)

    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

    with col2:
        st.write("### Prediction Result")
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        with st.spinner("Predicting..."):
            time.sleep(1)
            predictions = model.predict(img_array)
            predicted_class = np.argmax(predictions, axis=1)[0]
            confidence = np.max(predictions)

        st.success(f"**Predicted Class:** {class_labels[predicted_class]}")
        st.info(f"**Confidence:** {confidence*100:.2f}%")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown('<div class="footer">Created by Amit Panchal | Powered by TensorFlow & Streamlit</div>', unsafe_allow_html=True)
