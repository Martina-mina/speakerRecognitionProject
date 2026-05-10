"""
main.py
Entry point for the Speaker Recognition System.

Usage:
    python main.py
"""

import os
import os
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("speaker_recognition.log", mode="a"),
    ]
)

logger = logging.getLogger(__name__)


def check_dependencies() -> bool:
    required = {
        "numpy": "numpy",
        "librosa": "librosa",
        "sounddevice": "sounddevice",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "customtkinter": "customtkinter",
        "joblib": "joblib",
    }
    missing = []
    for module, pip_name in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print(f"Missing: {missing}")
        return False
    return True


def ensure_dirs():
    for d in ("dataset", "models"):
        os.makedirs(d, exist_ok=True)


def main():
    if not check_dependencies():
        sys.exit(1)

    ensure_dirs()

    from gui import SpeakerRecognitionApp
    app = SpeakerRecognitionApp()
    app.mainloop()


if __name__ == "__main__":
    main()