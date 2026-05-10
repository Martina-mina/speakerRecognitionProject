# 🎙 Speaker Recognition System

A complete voice identification system using **MFCC features** and an **MLP neural network**, with a modern dark-themed GUI.

---

## 📁 Project Structure

```
speaker_recognition/
├── main.py           ← entry point (run this)
├── audio_utils.py    ← recording, preprocessing, augmentation
├── features.py       ← MFCC extraction & dataset builder
├── model.py          ← MLP training, evaluation, prediction
├── gui.py            ← customtkinter GUI
├── dataset/          ← put your .wav training files here
│   ├── Ali_1.wav
│   ├── Ali_2.wav
│   ├── Sara_1.wav
│   └── ...
├── models/           ← saved model files (auto-created)
│   ├── speaker_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone / download the project
cd speaker_recognition

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🎤 Dataset Preparation

### Naming convention
Files must follow `<SpeakerName>_<index>.wav`:

```
dataset/
├── Ali_1.wav
├── Ali_2.wav
├── Ali_3.wav
├── Sara_1.wav
├── Sara_2.wav
├── Ahmed_1.wav
└── Ahmed_2.wav
```

### Recording requirements
| Parameter | Value |
|-----------|-------|
| Format    | WAV (16-bit PCM) |
| Sample rate | 22 050 Hz (auto-resampled) |
| Length | 3–10 seconds per file |
| Minimum per speaker | **5 files** (10+ recommended) |
| Channels | Mono preferred |

### Quick recording helper (CLI)
```bash
# Records 4 seconds and saves to dataset/Ali_1.wav
python - <<'EOF'
from audio_utils import record_audio
record_audio(duration=4, output_path="dataset/Ali_1.wav")
EOF
```

---

## 🚀 Running the App

```bash
python main.py
```

---

## 💻 GUI Walkthrough

### 1 – Train the Model
1. Make sure `dataset/` contains labelled `.wav` files.
2. Click **🧠 Train** (or change the dataset path first).
3. Wait for the accuracy card to update.

### 2 – Predict from File
1. Click **Browse** to pick any `.wav` file.
2. Click **🔍 Predict from File**.
3. The identified speaker name and confidence appear in the result card.

### 3 – Live Microphone Prediction
1. Adjust the slider to choose recording duration (2–8 s).
2. Click **⏺ Start Recording** and speak.
3. Click **🔍 Predict Live Recording** when done.

---

## 🧠 Model Details

| Component | Choice |
|-----------|--------|
| Features | 20 MFCCs + Δ + ΔΔ + 4 spectral stats = **84-dim vector** |
| Classifier | `MLPClassifier` (256→128→64, ReLU, Adam) |
| Scaling | `StandardScaler` |
| Augmentation | White noise × 2 copies per sample |
| Unknown detection | Probability threshold = 0.60 |

---

## 🚫 Unknown Speaker Detection

If the model's confidence for the best match is **below 60%**, it returns **"Unknown"** instead of a possibly wrong name. Adjust `UNKNOWN_THRESH` in `model.py` to tune sensitivity.

---

## 📊 Improving Accuracy

| Tip | Expected gain |
|-----|--------------|
| Record 10+ samples per speaker | +5–15% |
| Use a quiet environment | +5–10% |
| Keep recordings 4–6 s long | +3–8% |
| Enable augmentation toggle | +3–5% |
| Lower `UNKNOWN_THRESH` to 0.45 | fewer false unknowns |

---

## 🛠 Troubleshooting

| Problem | Fix |
|---------|-----|
| `PortAudioError` | Check microphone permissions / drivers |
| `No .wav files found` | Verify `dataset/` path and file names |
| Low accuracy | Add more samples per speaker |
| GUI doesn't open | Install `customtkinter>=5.2` |
| `libsndfile` error on Linux | `sudo apt install libsndfile1` |

---

## 📦 Dependencies

```
numpy        scipy        librosa
sounddevice  scikit-learn customtkinter
joblib
```
