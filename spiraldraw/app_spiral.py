# spiraldraw/app_spiral.py
from flask import Blueprint, request, jsonify, render_template,session
import numpy as np
import cv2
import base64
import re
import os
import pickle
from sklearn import svm
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
spiral_bp = Blueprint('spiral', __name__, template_folder='templates', static_folder='static')
CORS(spiral_bp)

MODEL_PATH = "svm_model.pkl"

@spiral_bp.route('/draw')
def spiraldraw():
    return render_template('spiraldraw.html')

def extract_features(image):
    image = cv2.resize(image, (200, 200))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return edges.flatten()

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Model load error: {e}")
    
    X, y = [], []
    for label in ["healthy", "parkinsons"]:
        folder = os.path.join("dataset", label)
        for fname in os.listdir(folder):
            img_path = os.path.join(folder, fname)
            img = cv2.imread(img_path)
            if img is not None:
                X.append(extract_features(img))
                y.append(0 if label == "healthy" else 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = svm.SVC(kernel='linear')
    model.fit(X_train, y_train)

    # Calculate and print accuracy (visible only in the terminal)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    #print(f"[INFO] Support Vector Machine Model Accuracy (Spiral  Test): {accuracy * 100:.2f}%")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    return model
model = load_or_train_model()

@spiral_bp.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    img_data = re.sub('^data:image/.+;base64,', '', data['image'])
    img = cv2.imdecode(np.frombuffer(base64.b64decode(img_data), np.uint8), cv2.IMREAD_COLOR)
    features = extract_features(img).reshape(1, -1)
    label = "Parkinson's" if model.predict(features)[0] == 1 else "Healthy"
    # Store the result in session
    session['spiral_result'] = label
    return jsonify({'prediction': label})
