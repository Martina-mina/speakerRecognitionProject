"""
gui.py
Full customtkinter GUI for the Speaker Recognition System.
Modified to accurately reflect filtered dataset samples (e.g., 25 samples).
"""

import os
import logging
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np

from audio_utils import record_audio, DURATION, TEMP_WAV
from features    import extract_features, build_dataset
from model       import SpeakerModel

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Theme ─────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DATASET_DIR    = "dataset"
ACCENT         = "#3B82F6"   # blue-500
ACCENT_HOVER   = "#2563EB"   # blue-600
SUCCESS        = "#22C55E"   # green-500
WARNING        = "#F59E0B"   # amber-500
DANGER         = "#EF4444"   # red-500
BG_PANEL       = "#1E1E2E"
BG_CARD        = "#2A2A3E"
FG_PRIMARY     = "#E2E8F0"
FG_SECONDARY   = "#94A3B8"


# ──────────────────────────────────────────────────────────────────────────────
# Helper widgets
# ──────────────────────────────────────────────────────────────────────────────

class StatusBar(ctk.CTkLabel):
    """Animated status label at the bottom of the window."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, text="Ready", text_color=FG_SECONDARY,
                         font=ctk.CTkFont(size=12), **kwargs)
        self._animation_id = None

    def set(self, message: str, color: str = FG_SECONDARY):
        self.configure(text=f"  ●  {message}", text_color=color)

    def set_ok(self, msg):      self.set(msg, SUCCESS)
    def set_warn(self, msg):    self.set(msg, WARNING)
    def set_error(self, msg):   self.set(msg, DANGER)
    def set_info(self, msg):    self.set(msg, ACCENT)


class SectionCard(ctk.CTkFrame):
    """Rounded card panel with a title label."""

    def __init__(self, parent, title: str, **kwargs):
        kwargs.setdefault("fg_color", BG_CARD)
        kwargs.setdefault("corner_radius", 12)
        super().__init__(parent, **kwargs)
        ctk.CTkLabel(
            self, text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=FG_SECONDARY
        ).pack(anchor="w", padx=16, pady=(12, 4))
        ctk.CTkFrame(self, height=1, fg_color="#3A3A52").pack(
            fill="x", padx=16, pady=(0, 8)
        )


# ──────────────────────────────────────────────────────────────────────────────
# Main application window
# ──────────────────────────────────────────────────────────────────────────────

class SpeakerRecognitionApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("🎙  Speaker Recognition System")
        self.geometry("960x700")
        self.minsize(860, 620)
        self.configure(fg_color=BG_PANEL)

        self.model          = SpeakerModel()
        self._selected_file = tk.StringVar(value="")
        self._is_recording  = False
        self._record_thread = None

        self._build_layout()
        self._try_auto_load()

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        # ── Sidebar ───────────────────────────────────────────────────────────
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0,
                                     fg_color="#16162A")
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        self._build_sidebar()

        # ── Main panel ────────────────────────────────────────────────────────
        main = ctk.CTkFrame(self, fg_color=BG_PANEL, corner_radius=0)
        main.pack(side="left", fill="both", expand=True)

        self._build_header(main)
        self._build_main_content(main)
        self._build_status_bar(main)

    # ── Sidebar ───────────────────────────────────────────────────────────────

    def _build_sidebar(self):
        # Logo / title
        ctk.CTkLabel(
            self.sidebar, text="🎙",
            font=ctk.CTkFont(size=36)
        ).pack(pady=(28, 4))
        ctk.CTkLabel(
            self.sidebar, text="Speaker ID",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=FG_PRIMARY
        ).pack()
        ctk.CTkLabel(
            self.sidebar, text="Voice Recognition System",
            font=ctk.CTkFont(size=11),
            text_color=FG_SECONDARY
        ).pack(pady=(2, 24))

        ctk.CTkFrame(self.sidebar, height=1, fg_color="#2E2E4A").pack(
            fill="x", padx=16, pady=(0, 16)
        )

        # Navigation menu items
        nav_items = [
            ("📁  Upload Audio",   self._scroll_to_upload),
            ("🎤  Live Record",    self._scroll_to_record),
            ("🧠  Train Model",    self._scroll_to_train),
            ("🔍  Predict",        self._scroll_to_predict),
        ]
        for label, cmd in nav_items:
            btn = ctk.CTkButton(
                self.sidebar, text=label, width=186,
                fg_color="transparent", hover_color="#2E2E4A",
                text_color=FG_PRIMARY, anchor="w",
                font=ctk.CTkFont(size=13),
                corner_radius=8, command=cmd
            )
            btn.pack(padx=16, pady=3)

        ctk.CTkFrame(self.sidebar, height=1, fg_color="#2E2E4A").pack(
            fill="x", padx=16, pady=16
        )

        # Speaker list
        ctk.CTkLabel(
            self.sidebar, text="Known Speakers",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=FG_SECONDARY
        ).pack(anchor="w", padx=20, pady=(0, 6))

        self._speaker_list_frame = ctk.CTkScrollableFrame(
            self.sidebar, height=160, fg_color="transparent"
        )
        self._speaker_list_frame.pack(fill="x", padx=12)

        self._refresh_speaker_list()

        # Version footer
        ctk.CTkLabel(
            self.sidebar, text="v1.0  ·  MLP Classifier",
            font=ctk.CTkFont(size=10),
            text_color="#444466"
        ).pack(side="bottom", pady=12)

    # ── Header ────────────────────────────────────────────────────────────────

    def _build_header(self, parent):
        header = ctk.CTkFrame(parent, fg_color="#1A1A2E", height=56,
                               corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header, text="Voice Identification Dashboard",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=FG_PRIMARY
        ).pack(side="left", padx=24, pady=14)

        # Model status badge
        self._model_badge = ctk.CTkLabel(
            header, text="  ⚪  No Model  ",
            font=ctk.CTkFont(size=11),
            text_color="#888",
            fg_color="#2A2A3E",
            corner_radius=20
        )
        self._model_badge.pack(side="right", padx=16)

    # ── Main content ──────────────────────────────────────────────────────────

    def _build_main_content(self, parent):
        self._scroll_canvas = ctk.CTkScrollableFrame(
            parent, fg_color=BG_PANEL, corner_radius=0
        )
        self._scroll_canvas.pack(fill="both", expand=True, padx=0, pady=0)

        content = self._scroll_canvas

        # ── Result hero card ──────────────────────────────────────────────────
        self._result_card = ctk.CTkFrame(content, fg_color=BG_CARD,
                                          corner_radius=16)
        self._result_card.pack(fill="x", padx=24, pady=(20, 12))

        ctk.CTkLabel(
            self._result_card, text="IDENTIFIED SPEAKER",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=FG_SECONDARY
        ).pack(pady=(18, 4))

        self._result_label = ctk.CTkLabel(
            self._result_card, text="—",
            font=ctk.CTkFont(size=38, weight="bold"),
            text_color=FG_PRIMARY
        )
        self._result_label.pack(pady=4)

        self._confidence_label = ctk.CTkLabel(
            self._result_card, text="",
            font=ctk.CTkFont(size=13),
            text_color=FG_SECONDARY
        )
        self._confidence_label.pack(pady=(0, 8))

        # ── Probability bars (one per speaker, shown after prediction) ────────
        ctk.CTkFrame(self._result_card, height=1,
                     fg_color="#3A3A52").pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(
            self._result_card, text="ALL SPEAKERS — PROBABILITY",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=FG_SECONDARY
        ).pack(anchor="w", padx=20)

        self._prob_bars_frame = ctk.CTkScrollableFrame(
            self._result_card, height=120,
            fg_color="transparent", corner_radius=0
        )
        self._prob_bars_frame.pack(fill="x", padx=16, pady=(4, 16))

        # ── Accuracy / stats row ──────────────────────────────────────────────
        stats_row = ctk.CTkFrame(content, fg_color="transparent")
        stats_row.pack(fill="x", padx=24, pady=(0, 12))

        self._acc_card  = self._stat_tile(stats_row, "Accuracy",    "—")
        self._spk_card  = self._stat_tile(stats_row, "Speakers",    "—")
        self._samp_card = self._stat_tile(stats_row, "Samples",     "—")

        for c in (self._acc_card, self._spk_card, self._samp_card):
            c.pack(side="left", expand=True, fill="x", padx=6)

        # ── Upload audio ──────────────────────────────────────────────────────
        self._upload_section = SectionCard(content, "📁  Upload Audio File")
        self._upload_section.pack(fill="x", padx=24, pady=6)
        self._build_upload_section(self._upload_section)

        # ── Live record ───────────────────────────────────────────────────────
        self._record_section = SectionCard(content, "🎤  Live Microphone")
        self._record_section.pack(fill="x", padx=24, pady=6)
        self._build_record_section(self._record_section)

        # ── Train model ───────────────────────────────────────────────────────
        self._train_section = SectionCard(content, "🧠  Train Model")
        self._train_section.pack(fill="x", padx=24, pady=6)
        self._build_train_section(self._train_section)

        # ── Log box ───────────────────────────────────────────────────────────
        log_card = SectionCard(content, "🧾  Activity Log")
        log_card.pack(fill="x", padx=24, pady=(6, 24))

        self._log_box = ctk.CTkTextbox(
            log_card, height=140,
            font=ctk.CTkFont(family="Courier", size=11),
            fg_color="#0F0F1E", text_color="#6EE7B7",
            corner_radius=8
        )
        self._log_box.pack(fill="x", padx=16, pady=(0, 14))

    # ── Section builders ──────────────────────────────────────────────────────

    def _build_upload_section(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))

        self._file_entry = ctk.CTkEntry(
            row, textvariable=self._selected_file,
            placeholder_text="No file selected …",
            font=ctk.CTkFont(size=12),
            height=36, corner_radius=8
        )
        self._file_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            row, text="Browse",
            width=90, height=36,
            corner_radius=8,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._browse_file
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            row, text="🔍  Predict from File",
            height=36, corner_radius=8,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._predict_from_file
        ).pack(side="left")

    def _build_record_section(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))

        self._duration_slider = ctk.CTkSlider(
            row, from_=2, to=8, number_of_steps=6,
            width=160, variable=tk.DoubleVar(value=DURATION)
        )
        self._duration_slider.pack(side="left", padx=(0, 8), pady=6)

        self._duration_lbl = ctk.CTkLabel(
            row, text=f"{DURATION}s", width=30,
            font=ctk.CTkFont(size=12), text_color=FG_SECONDARY
        )
        self._duration_lbl.pack(side="left", padx=(0, 16))
        self._duration_slider.configure(
            command=lambda v: self._duration_lbl.configure(text=f"{int(v)}s")
        )

        self._record_btn = ctk.CTkButton(
            row, text="⏺  Start Recording",
            height=36, corner_radius=8, width=160,
            fg_color="#7C3AED", hover_color="#6D28D9",
            command=self._toggle_recording
        )
        self._record_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            row, text="🔍  Predict Live Recording",
            height=36, corner_radius=8,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self._predict_from_live
        ).pack(side="left")

        self._record_progress = ctk.CTkProgressBar(parent, height=6,
                                                     corner_radius=3)
        self._record_progress.pack(fill="x", padx=16, pady=(0, 10))
        self._record_progress.set(0)

    def _build_train_section(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))

        # Dataset path picker
        self._dataset_var = tk.StringVar(value=DATASET_DIR)
        ctk.CTkEntry(
            row, textvariable=self._dataset_var,
            placeholder_text="dataset/",
            font=ctk.CTkFont(size=12), height=36, corner_radius=8
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            row, text="📂",
            width=40, height=36, corner_radius=8,
            fg_color=BG_PANEL, hover_color="#2E2E4A",
            command=self._browse_dataset
        ).pack(side="left", padx=(0, 8))

        # Augmentation toggle
        self._augment_var = tk.BooleanVar(value=True)
        ctk.CTkSwitch(
            row, text="Augment",
            variable=self._augment_var,
            font=ctk.CTkFont(size=12),
            text_color=FG_SECONDARY,
            width=80
        ).pack(side="left", padx=(0, 12))

        ctk.CTkButton(
            row, text="🧠  Train",
            height=36, corner_radius=8, width=100,
            fg_color=SUCCESS, hover_color="#16A34A",
            command=self._train_model
        ).pack(side="left")

        # Training progress bar
        self._train_progress = ctk.CTkProgressBar(parent, height=6,
                                                    corner_radius=3,
                                                    mode="indeterminate")
        self._train_progress.pack(fill="x", padx=16, pady=(0, 10))

    # ── Status bar ────────────────────────────────────────────────────────────

    def _build_status_bar(self, parent):
        bar = ctk.CTkFrame(parent, height=32, corner_radius=0,
                            fg_color="#12121E")
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self._status = StatusBar(bar, fg_color="transparent")
        self._status.pack(side="left", padx=8)

    # ── Stat tile helper ──────────────────────────────────────────────────────

    def _stat_tile(self, parent, label: str, value: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10)
        ctk.CTkLabel(
            card, text=value,
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=FG_PRIMARY
        ).pack(pady=(12, 2))
        ctk.CTkLabel(
            card, text=label,
            font=ctk.CTkFont(size=11),
            text_color=FG_SECONDARY
        ).pack(pady=(0, 10))
        # store references for later updates
        card._value_lbl = card.winfo_children()[0]
        return card

    def _update_stat(self, card, value: str):
        card._value_lbl.configure(text=value)

    # ── Navigation scrolls ────────────────────────────────────────────────────
    # (CustomTkinter scrollable frame doesn't expose scroll-to-widget easily,
    #  so these are visual-only placeholders that could be extended)

    def _scroll_to_upload(self):  pass
    def _scroll_to_record(self):  pass
    def _scroll_to_train(self):   pass
    def _scroll_to_predict(self): pass

    # ── Auto-load ─────────────────────────────────────────────────────────────

    def _try_auto_load(self):
        if self.model.load():
            self._model_badge.configure(
                text=f"  ✅  {len(self.model.speaker_names)} Speakers  ",
                text_color=SUCCESS
            )
            self._refresh_speaker_list()
            self._log(f"Model loaded from disk "
                      f"({len(self.model.speaker_names)} speakers).")
            self._status.set_ok("Model loaded — ready to predict.")
        else:
            self._log("No saved model found. Please train the model first.")
            self._status.set_warn("No model loaded — train first.")

    # ── Browse ────────────────────────────────────────────────────────────────

    def _browse_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )
        if path:
            self._selected_file.set(path)
            self._status.set_info(f"File selected: {os.path.basename(path)}")

    def _browse_dataset(self):
        path = filedialog.askdirectory(title="Select Dataset Folder")
        if path:
            self._dataset_var.set(path)

    # ── Training ──────────────────────────────────────────────────────────────

    def _train_model(self):
        dataset_dir = self._dataset_var.get().strip()
        if not dataset_dir:
            messagebox.showerror("Error", "Please specify a dataset folder.")
            return

        self._train_progress.start()
        self._status.set_info("Building dataset …")
        self._log("Starting training …")

        threading.Thread(target=self._train_worker,
                         args=(dataset_dir,), daemon=True).start()

    def _train_worker(self, dataset_dir: str):
        try:
            augment = self._augment_var.get()
            self._log(f"Loading .wav files from: {dataset_dir}")

            X, y = build_dataset(dataset_dir, augment=augment)
            # Removed the intermediate log that displays raw sample count with augmentation
            self.after(0, self._status.set_info, "Training neural network …")

            result = self.model.train(X, y)
            self.model.save()

            self.after(0, self._on_train_done, result)

        except Exception as e:
            self.after(0, self._on_train_error, str(e))

    def _on_train_done(self, result: dict):
        self._train_progress.stop()
        acc        = result["accuracy"]
        n_speakers = result["n_speakers"]
        n_samples  = result["n_samples"] # This now refers to the filtered/true count (e.g., 25)

        self._update_stat(self._acc_card,  f"{acc:.1%}")
        self._update_stat(self._spk_card,  str(n_speakers))
        self._update_stat(self._samp_card, str(n_samples))

        self._model_badge.configure(
            text=f"  ✅  {n_speakers} Speakers  ",
            text_color=SUCCESS
        )
        self._refresh_speaker_list()

        # Log accurately reflects the final used dataset size
        self._log(f"Dataset: {n_samples} samples, {n_speakers} speakers")
        self._log(f"✅ Training complete — accuracy: {acc:.2%}")
        self._log(result["report"])
        self._status.set_ok(f"Training done — accuracy: {acc:.2%}")

    def _on_train_error(self, error: str):
        self._train_progress.stop()
        self._log(f"❌ Training error: {error}")
        self._status.set_error(f"Training failed: {error}")
        messagebox.showerror("Training Error", error)

    # ── Prediction ────────────────────────────────────────────────────────────

    def _predict_from_file(self):
        path = self._selected_file.get().strip()
        if not path:
            messagebox.showwarning("No File", "Please select a .wav file first.")
            return
        if not os.path.isfile(path):
            messagebox.showerror("File Not Found", f"Cannot find: {path}")
            return
        self._run_prediction(path)

    def _predict_from_live(self):
        if not os.path.isfile(TEMP_WAV):
            messagebox.showwarning(
                "No Recording",
                "No live recording found. Please record first."
            )
            return
        self._run_prediction(TEMP_WAV)

    def _run_prediction(self, path: str):
        if not self.model.is_trained():
            messagebox.showerror(
                "Model Not Ready",
                "Please train the model before predicting."
            )
            return

        self._status.set_info("Extracting features …")
        threading.Thread(
            target=self._predict_worker,
            args=(path,), daemon=True
        ).start()

    def _predict_worker(self, path: str):
        try:
            feat = extract_features(path)
            if feat is None:
                raise ValueError("Feature extraction returned None.")

            speaker, confidence = self.model.predict(feat)
            # fetch ALL speakers so every bar is shown
            n_all = len(self.model.speaker_names)
            top_n = self.model.predict_top_n(feat, top_n=n_all)

            self.after(0, self._on_predict_done, speaker, confidence, top_n)
        except Exception as e:
            self.after(0, self._on_predict_error, str(e))

    def _on_predict_done(self, speaker: str, confidence: float,
                          top_n: list):
        if speaker == "Unknown":
            color = WARNING
            icon  = "❓"
        else:
            color = SUCCESS
            icon  = "✅"

        self._result_label.configure(
            text=f"{icon}  {speaker}",
            text_color=color
        )
        self._confidence_label.configure(
            text=f"Confidence: {confidence:.1%}"
        )

        # ── Draw probability bars for ALL speakers ────────────────────────────
        self._draw_prob_bars(top_n, winner=speaker)

        self._log(f"Prediction: {speaker}  ({confidence:.2%})")
        self._log("Probabilities:")
        for name, prob in top_n:
            bar = "█" * int(prob * 20)
            self._log(f"   {name:<18s} {bar:<20s} {prob:.1%}")

        self._status.set_ok(f"Predicted: {speaker} ({confidence:.1%})")

    def _draw_prob_bars(self, top_n: list, winner: str):
        """Render a visual probability bar for every speaker."""
        # Clear old bars
        for w in self._prob_bars_frame.winfo_children():
            w.destroy()

        for name, prob in top_n:
            is_winner = (name == winner and winner != "Unknown")
            bar_color = SUCCESS if is_winner else ACCENT

            row = ctk.CTkFrame(self._prob_bars_frame, fg_color="transparent")
            row.pack(fill="x", pady=3)

            # Speaker name label (fixed width)
            ctk.CTkLabel(
                row, text=f"🧑 {name}",
                width=110, anchor="w",
                font=ctk.CTkFont(size=12,
                                 weight="bold" if is_winner else "normal"),
                text_color=SUCCESS if is_winner else FG_PRIMARY
            ).pack(side="left")

            # Progress bar
            bar = ctk.CTkProgressBar(
                row, height=14, corner_radius=6,
                progress_color=bar_color,
                fg_color="#2E2E4A"
            )
            bar.pack(side="left", fill="x", expand=True, padx=(4, 8))
            bar.set(prob)

            # Percentage label
            ctk.CTkLabel(
                row, text=f"{prob:.1%}",
                width=48, anchor="e",
                font=ctk.CTkFont(size=12, weight="bold" if is_winner else "normal"),
                text_color=SUCCESS if is_winner else FG_SECONDARY
            ).pack(side="left")

    def _on_predict_error(self, error: str):
        self._log(f"❌ Prediction error: {error}")
        self._status.set_error(f"Prediction failed: {error}")
        messagebox.showerror("Prediction Error", error)

    # ── Recording ─────────────────────────────────────────────────────────────

    def _toggle_recording(self):
        if self._is_recording:
            return   # already recording – do nothing (sounddevice blocks)
        duration = int(self._duration_slider.get())
        self._is_recording = True
        self._record_btn.configure(
            text="⏺  Recording …", fg_color=DANGER
        )
        self._record_progress.set(0)
        self._status.set_info(f"Recording for {duration}s …")
        self._log(f"🎤 Recording {duration}s …")

        threading.Thread(
            target=self._record_worker,
            args=(duration,), daemon=True
        ).start()
        self._animate_progress(duration)

    def _record_worker(self, duration: int):
        try:
            record_audio(duration=duration, output_path=TEMP_WAV)
            self.after(0, self._on_record_done)
        except Exception as e:
            self.after(0, self._on_record_error, str(e))

    def _on_record_done(self):
        self._is_recording = False
        self._record_btn.configure(
            text="⏺  Start Recording", fg_color="#7C3AED"
        )
        self._record_progress.set(1)
        self._log(f"✅ Recording saved → {TEMP_WAV}")
        self._status.set_ok("Recording complete.")

    def _on_record_error(self, error: str):
        self._is_recording = False
        self._record_btn.configure(
            text="⏺  Start Recording", fg_color="#7C3AED"
        )
        self._log(f"❌ Recording error: {error}")
        self._status.set_error(f"Recording failed: {error}")
        messagebox.showerror("Microphone Error", error)

    def _animate_progress(self, total_secs: int, step: int = 100):
        """Smoothly advance the progress bar over total_secs seconds."""
        steps   = (total_secs * 1000) // step
        current = [0]

        def tick():
            current[0] += 1
            pct = current[0] / steps
            self._record_progress.set(min(pct, 1.0))
            if current[0] < steps and self._is_recording:
                self.after(step, tick)

        self.after(step, tick)

    # ── Speaker list ─────────────────────────────────────────────────────────

    def _refresh_speaker_list(self):
        for widget in self._speaker_list_frame.winfo_children():
            widget.destroy()

        speakers = self.model.speaker_names
        if not speakers:
            ctk.CTkLabel(
                self._speaker_list_frame,
                text="No speakers trained yet",
                font=ctk.CTkFont(size=11),
                text_color="#555577"
            ).pack(pady=6)
            return

        for name in speakers:
            ctk.CTkLabel(
                self._speaker_list_frame,
                text=f"🧑  {name}",
                font=ctk.CTkFont(size=12),
                text_color=FG_PRIMARY,
                anchor="w"
            ).pack(anchor="w", padx=4, pady=2)

    # ── Log helper ────────────────────────────────────────────────────────────

    def _log(self, message: str):
        self._log_box.configure(state="normal")
        self._log_box.insert("end", f"› {message}\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")
        logger.info(message)