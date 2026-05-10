"""
audio_utils.py
Handles microphone recording, saving, and audio preprocessing.
"""

import os
import logging
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from scipy.signal import butter, lfilter

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 22050   # Hz  – consistent across the whole project
DURATION      = 4       # seconds for live recording
CHANNELS      = 1       # mono
TEMP_WAV      = "temp_recording.wav"


# ──────────────────────────────────────────────────────────────────────────────
# Microphone recording
# ──────────────────────────────────────────────────────────────────────────────

def record_audio(duration: int = DURATION,
                 sample_rate: int = SAMPLE_RATE,
                 output_path: str = TEMP_WAV) -> str:
    """
    Record audio from the default microphone.

    Args:
        duration    : recording length in seconds
        sample_rate : target sample rate
        output_path : where to save the .wav file

    Returns:
        output_path on success, raises RuntimeError on failure
    """
    try:
        logger.info(f"Recording {duration}s at {sample_rate} Hz …")
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=CHANNELS,
            dtype="float32"
        )
        sd.wait()                          # block until recording finishes
        audio = audio.flatten()            # (N,1) → (N,)
        audio = normalize_audio(audio)
        audio = remove_silence(audio, sample_rate)
        save_wav(output_path, audio, sample_rate)
        logger.info(f"Recording saved → {output_path}")
        return output_path
    except sd.PortAudioError as e:
        raise RuntimeError(f"Microphone error: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# Audio preprocessing
# ──────────────────────────────────────────────────────────────────────────────

def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to [-1, 1]."""
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32)


def remove_silence(audio: np.ndarray,
                   sample_rate: int = SAMPLE_RATE,
                   top_db: float = 30.0) -> np.ndarray:
    """
    Remove leading/trailing silence using a simple energy threshold.
    Falls back to the original signal if trimming removes everything.
    """
    try:
        import librosa
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        if len(trimmed) < sample_rate * 0.3:     # keep at least 0.3 s
            return audio
        return trimmed.astype(np.float32)
    except Exception as e:
        logger.warning(f"Silence removal skipped: {e}")
        return audio


def apply_preemphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """High-pass pre-emphasis filter to boost high frequencies."""
    return np.append(audio[0], audio[1:] - coeff * audio[:-1]).astype(np.float32)


def butter_bandpass(lowcut: float, highcut: float,
                    fs: float, order: int = 5):
    nyq  = 0.5 * fs
    low  = lowcut  / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype="band")


def bandpass_filter(audio: np.ndarray,
                    sample_rate: int = SAMPLE_RATE,
                    lowcut: float  = 80.0,
                    highcut: float = 8000.0) -> np.ndarray:
    """Bandpass filter to focus on the speech frequency range."""
    b, a = butter_bandpass(lowcut, highcut, sample_rate)
    return lfilter(b, a, audio).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Data augmentation
# ──────────────────────────────────────────────────────────────────────────────

def add_noise(audio: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
    """Add white Gaussian noise (augmentation)."""
    noise = np.random.randn(len(audio)).astype(np.float32)
    return normalize_audio(audio + noise_factor * noise)


def pitch_shift(audio: np.ndarray,
                sample_rate: int = SAMPLE_RATE,
                n_steps: float  = 1.0) -> np.ndarray:
    """
    Shift pitch by n_steps semitones (augmentation).
    Requires librosa; falls back gracefully.
    """
    try:
        import librosa
        shifted = librosa.effects.pitch_shift(audio, sr=sample_rate, n_steps=n_steps)
        return shifted.astype(np.float32)
    except Exception as e:
        logger.warning(f"Pitch shift skipped: {e}")
        return audio


def time_stretch(audio: np.ndarray, rate: float = 1.1) -> np.ndarray:
    """
    Time-stretch audio by rate (augmentation).
    rate > 1 → faster,  rate < 1 → slower.
    """
    try:
        import librosa
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        return stretched.astype(np.float32)
    except Exception as e:
        logger.warning(f"Time stretch skipped: {e}")
        return audio


# ──────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_wav(path: str, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Save a float32 array as a 16-bit PCM .wav file."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    wav.write(path, sample_rate, audio_int16)


def load_wav(path: str,
             target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Load a .wav file as a float32 array resampled to target_sr.

    Returns:
        (audio_array, sample_rate)
    """
    try:
        import librosa
        audio, sr = librosa.load(path, sr=target_sr, mono=True)
        audio = normalize_audio(audio)
        return audio, sr
    except Exception as e:
        raise RuntimeError(f"Cannot load audio file '{path}': {e}") from e
