"""
features.py
MFCC-based feature extraction for speaker recognition.
"""

import logging
import numpy as np
import librosa

from audio_utils import load_wav, SAMPLE_RATE

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Feature configuration ─────────────────────────────────────────────────────
N_MFCC      = 20      # number of MFCC coefficients
HOP_LENGTH  = 512     # samples between successive frames
N_FFT       = 2048    # FFT window size
N_MELS      = 128     # mel filter banks


# ──────────────────────────────────────────────────────────────────────────────
# Core extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_features(file_path: str,
                     n_mfcc: int = N_MFCC,
                     augment: bool = False) -> np.ndarray | None:
    """
    Extract a fixed-length feature vector from a .wav file.

    Feature vector layout (length = n_mfcc * 4):
        [mfcc_mean | mfcc_std | delta_mean | delta2_mean]

    Args:
        file_path : path to a .wav audio file
        n_mfcc    : number of MFCC coefficients
        augment   : if True, apply random noise augmentation before extraction

    Returns:
        1-D numpy array or None on failure
    """
    try:
        audio, sr = load_wav(file_path, target_sr=SAMPLE_RATE)

        if augment:
            from audio_utils import add_noise
            audio = add_noise(audio, noise_factor=0.003)

        return _compute_feature_vector(audio, sr, n_mfcc)

    except Exception as e:
        logger.error(f"Feature extraction failed for '{file_path}': {e}")
        return None


def extract_features_from_array(audio: np.ndarray,
                                 sample_rate: int = SAMPLE_RATE,
                                 n_mfcc: int = N_MFCC) -> np.ndarray | None:
    """
    Extract features directly from an in-memory audio array.
    Useful for live microphone prediction.
    """
    try:
        return _compute_feature_vector(audio, sample_rate, n_mfcc)
    except Exception as e:
        logger.error(f"Feature extraction from array failed: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Internal helper
# ──────────────────────────────────────────────────────────────────────────────

def _compute_feature_vector(audio: np.ndarray,
                             sr: int,
                             n_mfcc: int) -> np.ndarray:
    """
    Compute the concatenated MFCC + delta feature vector.

    Steps:
        1. Extract MFCCs                  → (n_mfcc, T)
        2. Compute first-order delta      → (n_mfcc, T)
        3. Compute second-order delta     → (n_mfcc, T)
        4. Summarise each with mean + std → scalar statistics
        5. Concatenate into 1-D vector
    """
    # ── MFCCs ─────────────────────────────────────────────────────────────────
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=n_mfcc,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )                                          # shape: (n_mfcc, T)

    # ── Delta coefficients ────────────────────────────────────────────────────
    delta1 = librosa.feature.delta(mfcc)       # 1st order derivative
    delta2 = librosa.feature.delta(mfcc, order=2)  # 2nd order derivative

    # ── Temporal statistics ───────────────────────────────────────────────────
    mfcc_mean   = np.mean(mfcc,   axis=1)      # (n_mfcc,)
    mfcc_std    = np.std(mfcc,    axis=1)      # (n_mfcc,)
    delta1_mean = np.mean(delta1, axis=1)      # (n_mfcc,)
    delta2_mean = np.mean(delta2, axis=1)      # (n_mfcc,)

    # ── Optional: spectral features for richer representation ─────────────────
    spectral_centroid  = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))
    spectral_rolloff   = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))
    zcr                = np.mean(librosa.feature.zero_crossing_rate(audio))

    spectral_extras = np.array([
        spectral_centroid,
        spectral_bandwidth,
        spectral_rolloff,
        zcr
    ])

    # ── Concatenate everything ────────────────────────────────────────────────
    feature_vector = np.concatenate([
        mfcc_mean,
        mfcc_std,
        delta1_mean,
        delta2_mean,
        spectral_extras
    ])                                         # length = n_mfcc*4 + 4

    return feature_vector.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset builder
# ──────────────────────────────────────────────────────────────────────────────

def build_dataset(dataset_dir: str,
                  n_mfcc: int = N_MFCC,
                  augment: bool = True) -> tuple[np.ndarray, list[str]]:
    """
    Walk dataset_dir, extract features from every .wav file, and build
    the feature matrix X and label list y.

    Expected filename convention:  <SpeakerName>_<index>.wav
        e.g.  Ali_1.wav, Sara_2.wav, Ahmed_3.wav

    Args:
        dataset_dir : folder containing labelled .wav files
        n_mfcc      : number of MFCC coefficients
        augment     : whether to add augmented copies of each sample

    Returns:
        X : np.ndarray of shape (n_samples, n_features)
        y : list of speaker-name strings (length n_samples)
    """
    import os

    X, y = [], []

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: '{dataset_dir}'")

    wav_files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(".wav")]

    if not wav_files:
        raise ValueError(f"No .wav files found in '{dataset_dir}'")

    logger.info(f"Found {len(wav_files)} .wav files in '{dataset_dir}'")

    for filename in wav_files:
        # ── Extract speaker label from filename ────────────────────────────
        stem  = os.path.splitext(filename)[0]   # e.g. "Ali_1"
        label = stem.split("_")[0]              # e.g. "Ali"

        file_path = os.path.join(dataset_dir, filename)

        # ── Original sample ────────────────────────────────────────────────
        feat = extract_features(file_path, n_mfcc=n_mfcc, augment=False)
        if feat is not None:
            X.append(feat)
            y.append(label)
            logger.debug(f"  ✓ {filename}  →  '{label}'")

        # ── Augmented copies ───────────────────────────────────────────────
        if augment:
            for _ in range(2):          # 2 noisy copies per sample
                feat_aug = extract_features(file_path, n_mfcc=n_mfcc, augment=True)
                if feat_aug is not None:
                    X.append(feat_aug)
                    y.append(label)

    if not X:
        raise ValueError("Feature extraction produced no valid samples.")

    logger.info(f"Dataset built: {len(X)} samples, {len(set(y))} speakers")
    return np.array(X, dtype=np.float32), y
