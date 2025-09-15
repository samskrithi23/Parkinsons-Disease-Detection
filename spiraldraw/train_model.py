import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Paths
DATASET_DIR = 'dataset'
MODEL_PATH = 'svm_model.pkl'

# Load images
def load_images(folder, label):
    data = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 128))  # Resize to fixed size
        img = img.flatten() / 255.0        # Normalize
        data.append((img, label))
    return data

# Load healthy and Parkinson's data
healthy = load_images(os.path.join(DATASET_DIR, 'healthy'), 0)
parkinsons = load_images(os.path.join(DATASET_DIR, 'parkinsons'), 1)

# Combine and prepare for training
all_data = healthy + parkinsons
X, y = zip(*all_data)
X = np.array(X)
y = np.array(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"[INFO] SVM Spiral Model Accuracy: {acc * 100:.2f}%")
# Save model
os.makedirs('model', exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
