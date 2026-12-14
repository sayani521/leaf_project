import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

print("1. Loading the extracted data...")
# Load the CSV file we just made
df = pd.read_csv("leaf_features.csv")

# Separate the features (X) from the answers (y)
# X is everything except the 'label' column
X = df.drop('label', axis=1).values
# y is just the 'label' column (0 for healthy, 1 for blight)
y = df['label'].values

print("2. Splitting data into Training (80%) and Testing (20%) sets...")
# We train on 80% of the data, and test on the remaining 20% to see if it learned
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("3. Scaling the data...")
# SVMs require all numbers to be on a similar scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("4. Training the SVM model (This is the 'learning' part)...")
# Create and train the model
model = SVC(kernel='rbf', probability=True)
model.fit(X_train, y_train)

print("5. Testing the model...")
# Make predictions on the 20% of data the model has never seen
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 MODEL ACCURACY: {accuracy * 100:.2f}%\n")

print("Detailed Report:")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Early Blight"]))