import streamlit as st
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import pandas as pd
import os

# 1. Load the data and train the model (hidden in the background)
@st.cache_resource # This makes the app load super fast
def load_model():
    df = pd.read_csv("leaf_features.csv")
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = SVC(kernel='rbf', probability=True)
    model.fit(X_scaled, y)
    
    return model, scaler

# 2. Feature extraction function
def extract_features(img):
    img = cv2.resize(img, (128, 128))
    features = []
    
    # Color features
    for channel in range(3):
        channel_data = img[:, :, channel]
        features.append(np.mean(channel_data))
        features.append(np.std(channel_data))
        
    # Texture features
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = (gray / 32).astype(np.uint8)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=8, symmetric=True, normed=True)
    
    features.append(graycoprops(glcm, 'contrast')[0, 0])
    features.append(graycoprops(glcm, 'homogeneity')[0, 0])
    features.append(graycoprops(glcm, 'energy')[0, 0])
    features.append(graycoprops(glcm, 'correlation')[0, 0])
    
    return np.array(features).reshape(1, -1)

# --- WEB PAGE DESIGN STARTS HERE ---
st.title("🌿 Plant Leaf Disease Detector")
st.write("Upload a picture of a tomato leaf, and the AI will tell you if it is healthy or diseased!")

# Load model
model, scaler = load_model()

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Show the uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # Streamlit uses RGB, OpenCV uses BGR, so we convert for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Create two columns on the screen
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(img_rgb, caption='Uploaded Leaf Image', use_column_width=True)
        
    with col2:
        st.write("### Analyzing...")
        with st.spinner("Extracting features..."):
            features = extract_features(img)
            features_scaled = scaler.transform(features)
            
            # Predict
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            
            if prediction == 0:
                st.success("✅ HEALTHY LEAF")
                st.write(f"Confidence: **{probabilities[0]*100:.2f}%**")
            else:
                st.error("⚠️ EARLY BLIGHT DETECTED")
                st.write(f"Confidence: **{probabilities[1]*100:.2f}%**")