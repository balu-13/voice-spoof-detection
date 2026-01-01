from flask import Flask, render_template, request
import os
import numpy as np
import pickle
import librosa

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

# =============================
# Load Model
# =============================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# =============================
# Feature Extraction
# =============================
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    features = np.mean(mfcc.T, axis=0)
    return features.reshape(1, -1)

# =============================
# Prediction
# =============================
def predict_voice(features):
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0]
    confidence = np.max(prob) * 100
    return pred, confidence

# =============================
# Routes
# =============================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/live_predict", methods=["POST"])
def live_predict():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    wav_path = os.path.join(app.config["UPLOAD_FOLDER"], "live.wav")
    file.save(wav_path)

    features = extract_features(wav_path)
    result, confidence = predict_voice(features)

    label = "Real Voice" if result == 0 else "Fake Voice"

    return render_template(
        "result.html",
        label=label,
        confidence=f"{confidence:.2f}"
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
