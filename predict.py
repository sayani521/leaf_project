import os
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import pandas as pd

# --- 1. RETRAIN THE MODEL QUICKLY (so we don't have to save/load files) ---
print("Loading data and training model...")
df = pd.read_csv("leaf_features.csv")
X = df.drop('label', axis=1).values
y = df['label'].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = SVC(kernel='rbf', probability=True)
model.fit(X_scaled, y)

# --- 2. DEFINE THE PREDICTION FUNCTION ---
def predict_leaf(image_path):
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not read image.")
        return
        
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
    
    # Scale the features
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    # Print result
    if prediction == 0:
        print(f"🌿 Image: {os.path.basename(image_path)}")
        print(f"✅ Prediction: HEALTHY (Confidence: {probabilities[0]*100:.2f}%)")
    else:
        print(f"🌿 Image: {os.path.basename(image_path)}")
        print(f"⚠️ Prediction: EARLY BLIGHT (Confidence: {probabilities[1]*100:.2f}%)")
    print("-" * 30)


# --- 3. TEST ON 3 BRAND NEW IMAGES ---
# We will pick 1 healthy image and 2 blight images from the dataset that the model hasn't seen in the final test
dataset_path = "archive/plantvillage dataset/color"

# Pick a healthy leaf
healthy_folder = os.path.join(dataset_path, "Tomato___healthy")
healthy_img = os.path.join(healthy_folder, os.listdir(healthy_folder)[-1]) # Pick the last one

# Pick a blight leaf
blight_folder = os.path.join(dataset_path, "Tomato___Early_blight")
blight_img = os.path.join(blight_folder, os.listdir(blight_folder)[-1]) # Pick the last one

print("\n--- PREDICTION RESULTS ---")
predict_leaf(healthy_img)
predict_leaf(blight_img)