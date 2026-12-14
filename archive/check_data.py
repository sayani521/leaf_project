import os
import cv2

dataset_path = "archive/plantvillage dataset/color"

# Let's look inside the main color folder
folders = os.listdir(dataset_path)
print(f"Total folders found: {len(folders)}")

# Let's check the Tomato Early Blight folder
target_folder = os.path.join(dataset_path, "Tomato___Early_blight")

if os.path.exists(target_folder):
    images = os.listdir(target_folder)
    print(f"Images in Tomato___Early_blight: {len(images)}")
    
    # Read the first image
    first_image_path = os.path.join(target_folder, images[0])
    img = cv2.imread(first_image_path)
    
    if img is not None:
        print("✅ Success! OpenCV can read the images.")
        print(f"Image size (Height, Width, Channels): {img.shape}")
else:
    print("❌ Error: Could not find the 'Tomato___Early_blight' folder.")
    # If we can't find it, let's print the first few folder names so we can see the exact spelling
    print("Here are some folders that DO exist:", folders[:5])