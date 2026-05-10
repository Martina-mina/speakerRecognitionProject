import os        #هتتعامل مع الملفات و الفولدرات وكدا 
import logging   # خاصه بال logs 
import numpy as np
import joblib            # حفظ وتحميل الموديل و كدا 

from sklearn.neural_network import MLPClassifier    #ده موديل Neural Network      3 3 layers  
from sklearn.preprocessing import StandardScaler, LabelEncoder  #بيعمل Normalization للبيانات.     -  الامتوسط و الانحراف المعياري  بيعمل ال id 
from sklearn.model_selection import train_test_split     # بيقسم البيانات للترينينج و التيستنج 
from sklearn.metrics import accuracy_score, classification_report     # دي للاكيورسي 

logger = logging.getLogger(__name__)         

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "speaker_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
 
HIDDEN_LAYERS = (256, 128, 64)  #طبقات الـ Hidden Layers
ACTIVATION = "relu"
MAX_ITER = 1000                     # عدد مرات الي هيترين  فيها علي السمبلز
LEARNING_RATE = "adaptive"
UNKNOWN_THRESH = 0.85


class SpeakerModel:    #كلاس مسؤول عن:التدريب التوقع الحفظ التحميل
    def __init__(self):        #  هنهيأ كل الحاجات اللي هنبدا بيها 
        self.clf = None
        self.scaler = None
        self.encoder = None
        self.trained = False
        self.accuracy = 0.0

    def train(self, X, y, test_size=0.20, random_state=42):
        if len(X) == 0:
            raise ValueError("Feature matrix is empty.")

        # --- تحديد 5 عينات فقط لكل سبيكر ---
        X_limited = []
        y_limited = []
        counts = {}
        for features, label in zip(X, y):
            counts[label] = counts.get(label, 0)
            if counts[label] < 5:
                X_limited.append(features)
                y_limited.append(label)
                counts[label] += 1
        X = np.array(X_limited)
        y = y_limited
        # ---------------------------------------

        n_classes = len(set(y))
        if n_classes < 2:
            raise ValueError(f"Need at least 2 speakers; found {n_classes}.")

        self.encoder = LabelEncoder()
        y_enc = self.encoder.fit_transform(y)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        min_test_size = n_classes / len(X)
        safe_test_size = max(test_size, min_test_size + 0.01)
        safe_test_size = min(safe_test_size, 0.5)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_scaled, y_enc, test_size=safe_test_size, random_state=random_state,
            stratify=y_enc if np.bincount(y_enc).min() >= 2 else None
        )

        self.clf = MLPClassifier(
            hidden_layer_sizes=HIDDEN_LAYERS, activation=ACTIVATION,
            max_iter=MAX_ITER, learning_rate=LEARNING_RATE, random_state=random_state
        )
        self.clf.fit(X_tr, y_tr)
        y_pred = self.clf.predict(X_te)
        self.accuracy = accuracy_score(y_te, y_pred)
        self.trained = True

        print(f"DEBUG: Training actually used: {len(X)} samples")

        return {
            "accuracy": self.accuracy,
            "n_speakers": n_classes,
            "n_samples": len(X)
        }

    def predict(self, feature_vector, threshold=UNKNOWN_THRESH):
        self._assert_trained()
        X = feature_vector.reshape(1, -1)
        X = self.scaler.transform(X)
        proba = self.clf.predict_proba(X)[0]
        best_idx = np.argmax(proba)
        conf = proba[best_idx]
        speaker_name = self.encoder.classes_[best_idx]

        # رجعناها تبعت قيمتين بس عشان الـ UI ميعملش Error
        if conf < threshold:
            return "Unknown", 0.0
        return speaker_name, conf

    def predict_top_n(self, feature_vector, top_n=3):
        self._assert_trained()
        X = feature_vector.reshape(1, -1)
        X = self.scaler.transform(X)
        proba = self.clf.predict_proba(X)[0]

        best_idx = np.argmax(proba)
        conf = proba[best_idx]

        # التصفير هيحصل هنا فقط لعرض النسب في الـ Dashboard
        if conf < UNKNOWN_THRESH:
            return [(self.encoder.classes_[i], 0.0) for i in range(min(top_n, len(self.encoder.classes_)))]

        idx_sorted = np.argsort(proba)[::-1][:top_n]
        return [(self.encoder.classes_[i], float(proba[i])) for i in idx_sorted]

    def save(self):
        self._assert_trained()
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.clf, MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.encoder, ENCODER_PATH)

    def load(self):
        try:
            self.clf = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            self.encoder = joblib.load(ENCODER_PATH)
            self.trained = True
            return True
        except:
            return False

    @property
    def speaker_names(self):
        return self.encoder.classes_.tolist() if self.encoder else []

    def is_trained(self):
        return self.trained

    def _assert_trained(self):
        if not self.trained or self.clf is None:
            raise RuntimeError("Model is not trained.")