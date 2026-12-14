import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

# 1. Define our paths
dataset_path = "archive/plantvillage dataset/color"
categories = ["Tomato___healthy", "Tomato___Early_blight"]

# This list will hold all our data
data = []

print("Starting feature extraction. This might take 1-2 minutes...")

# 2. Loop through each category
for label, category in enumerate(categories):
    folder_path = os.path.join(dataset_path, category)
    images = os.listdir(folder_path)
    
    # We will only use the first 300 images of each to keep it fast for now
    for i, img_name in enumerate(images[:300]):
        img_path = os.path.join(folder_path, img_name)
        
        # Read image
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Resize to make processing faster (128x128)
        img = cv2.resize(img, (128, 128))
        
        features = []
        
        # --- COLOR FEATURES ---
        # Calculate mean and standard deviation for B, G, R channels
        for channel in range(3):
            channel_data = img[:, :, channel]
            features.append(np.mean(channel_data))
            features.append(np.std(channel_data))
            
        # --- TEXTURE FEATURES ---
        # Convert to grayscale for texture analysis
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = (gray / 32).astype(np.uint8) # Reduce gray levels for speed
        
        # Calculate Gray-Level Co-occurrence Matrix
        glcm = graycomatrix(gray, distances=[1], angles=[0], levels=8, symmetric=True, normed=True)
        
        # Extract texture properties
        features.append(graycoprops(glcm, 'contrast')[0, 0])
        features.append(graycoprops(glcm, 'homogeneity')[0, 0])
        features.append(graycoprops(glcm, 'energy')[0, 0])
        features.append(graycoprops(glcm, 'correlation')[0, 0])
        
        # Add label (0 for healthy, 1 for blight)
        features.append(label)
        
        # Save to our list
        data.append(features)

# 3. Save to a CSV file
# Columns: B_mean, B_std, G_mean, G_std, R_mean, R_std, contrast, homogeneity, energy, correlation, label
columns = ['B_mean', 'B_std', 'G_mean', 'G_std', 'R_mean', 'R_std', 
           'contrast', 'homogeneity', 'energy', 'correlation', 'label']

df = pd.DataFrame(data, columns=columns)
df.to_csv("leaf_features.csv", index=False)

print(f"✅ Done! Extracted features for {len(df)} images.")
print("Data saved to 'leaf_features.csv'")
print("\nHere is a sneak peek at the data:")
print(df.head())