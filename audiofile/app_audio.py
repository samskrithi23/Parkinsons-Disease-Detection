from flask import Blueprint, request, jsonify, render_template, url_for, session
import os, librosa, numpy as np, joblib, pandas as pd
import matplotlib.pyplot as plt
from werkzeug.utils import secure_filename
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")


def save_waveform_image(waveform_data):
    plt.figure(figsize=(8, 3))
    plt.plot(waveform_data)
    plt.savefig('static/waveform.png')  # Save the image in the static folder
    plt.close()  # Close the figure to avoid memory issues

audio_bp = Blueprint('audio', __name__, template_folder='templates', static_folder='static')

UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'  # This is the correct path to your static folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

@audio_bp.route('/upload')
def audiofile():
    return render_template('audiofile.html')

model = joblib.load("rf_parkinsons_model.pkl")
scaler = joblib.load("scaler.pkl")
try:
    # Replace with your test CSV file that contains the same columns used during training
    df = pd.read_csv("C:/Users/asams/OneDrive/Desktop/Parkinson's Disease Detection/data/audio test data.csv")  # You must place this file in the same directory or provide full path
    X = df.drop(['status', 'name'], axis=1)  # drop label and any non-feature column
    y = df['status']
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)
    acc = accuracy_score(y, y_pred)
    #print(f"[INFO] Random Forest Model Accuracy (Audio Test): {acc * 100:.2f}%")
except Exception as e:
    print("[WARNING] Could not evaluate accuracy:", e)

def extract_features(path):
    y, sr = librosa.load(path, sr=None)

    # Time axis (in seconds)
    time = np.arange(0, len(y)) / sr  # ensures exact alignment

    # Plot with time on X-axis
    plt.figure(figsize=(8, 3))
    plt.plot(time, y)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.title("Waveform")
    plt.tight_layout()
    waveform_path = os.path.join(STATIC_FOLDER, 'waveform.png')
    plt.savefig(waveform_path)
    plt.close()

    # Extract features
    f0 = librosa.yin(y, fmin=75, fmax=300)
    rms = librosa.feature.rms(y=y)
    features = {
        "MDVP:Fo(Hz)": np.mean(f0),
        "MDVP:Fhi(Hz)": np.max(f0),
        "MDVP:Flo(Hz)": np.min(f0),
        "MDVP:Jitter(%)": np.std(rms[0]),
        "MDVP:Jitter(Abs)": np.mean(np.abs(np.diff(y))),
        "MDVP:RAP": np.var(y[:100]),
        "MDVP:PPQ": np.std(y[:100]),
        "Jitter:DDP": np.mean(np.diff(np.diff(y))),
        "MDVP:Shimmer": np.std(rms[0]),
        "MDVP:Shimmer(dB)": np.mean(librosa.amplitude_to_db(y)),
        "Shimmer:APQ3": np.mean(y[:300]),
        "Shimmer:APQ5": np.mean(y[:500]),
        "MDVP:APQ": np.mean(np.abs(y)),
        "Shimmer:DDA": np.std(np.diff(np.diff(y))),
        "NHR": np.max(librosa.feature.zero_crossing_rate(y)[0]),
        "HNR": 10 * np.log10(np.sum(y**2) / (np.sum(np.diff(y)**2) + 1e-8)),
        "RPDE": np.mean(np.histogram(y, bins=10)[0]),
        "DFA": np.var(np.cumsum(y)),
        "spread1": np.max(y) - np.min(y),
        "spread2": np.std(y),
        "D2": np.mean(np.abs(np.diff(y))),
        "PPE": np.std(rms[0])
    }
    return pd.DataFrame([features])


@audio_bp.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided.'})

    file = request.files['audio']
    filepath = os.path.join(UPLOAD_FOLDER, secure_filename(file.filename))
    file.save(filepath)
    features_df = extract_features(filepath)

    if features_df is None:
        return jsonify({'error': 'Failed to extract features.'})

    X_scaled = scaler.transform(features_df)
    prob = model.predict_proba(X_scaled)[0][1]
    result = "Healthy ✅" if prob > 0.45 else "Parkinson's Detected 🧠⚠️"

    # Store the result and waveform in session
    session['audio_result'] = result
    session['waveform'] = 'waveform.png'

    return jsonify({'result': result, 'waveform': 'waveform.png'})

