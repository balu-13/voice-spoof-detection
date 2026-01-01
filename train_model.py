import os
import numpy as np
import librosa
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =============================
# Feature Extraction (20 MFCCs)
# =============================
def extract_features(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    return np.mean(mfcc.T, axis=0)

# =============================
# Data Augmentation
# =============================
def augment_audio(audio, sr):
    samples = []

    samples.append(audio)  # original
    samples.append(audio + 0.003 * np.random.randn(len(audio)))  # noise
    samples.append(librosa.effects.time_stretch(audio, rate=0.9))
    samples.append(librosa.effects.pitch_shift(audio, sr=sr, n_steps=2))

    return samples

# =============================
# Load Dataset
# =============================
X, y = [], []
base_path = "dataset"
labels = {"real": 0, "fake": 1}

for label, class_id in labels.items():
    folder = os.path.join(base_path, label)
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)
            try:
                audio, sr = librosa.load(path, sr=16000)
                augmented = augment_audio(audio, sr)

                for sample in augmented:
                    features = extract_features(sample, sr)
                    X.append(features)
                    y.append(class_id)

            except Exception as e:
                print("Error:", path, e)

X = np.array(X)
y = np.array(y)

print("Total samples:", X.shape)

# =============================
# Train/Test Split
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =============================
# Model (NO SCALER NEEDED)
# =============================
model = RandomForestClassifier(
    n_estimators=600,
    max_depth=30,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)

# =============================
# Evaluation
# =============================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy: {acc * 100:.2f}%")

# =============================
# Save Model
# =============================
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved without scaler")
