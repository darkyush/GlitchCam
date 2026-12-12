import os
import shutil
import tempfile
import time
import cv2
from pathlib import Path
from contextlib import contextmanager
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QTabWidget, QSlider, QComboBox, QFileDialog, QMessageBox, QLineEdit,
    QFormLayout, QCheckBox, QInputDialog
)
from .effects import apply_glitch, EFFECT_NAMES
from .media import (
    prepare_video_note, list_microphones, start_audio_capture,
    stop_audio_capture, finalize_recording,
)
from .telegram_client import TelegramWorker, secure_config_dir, session_exists, CONFIG_DIR
from .workers import FuncWorker

secure_config_dir()
SETTINGS = CONFIG_DIR / "settings.ini"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GlitchCam — Live Glitch Studio")
        self.resize(1120, 760)
        self.cap = None
        self.recording = False
        self.writer = None
        self.current_frame = None
        self.converted_path = None
        self.audio_proc = None
        self.rec_tmp = None
        self.rec_frames = 0
        self.rec_start = 0.0
        self.jobs = []
        self.tg_worker = None
        self.output_file = str(Path.home() / "Videos" / "glitchcam_recording.mp4")
        Path(self.output_file).parent.mkdir(parents=True, exist_ok=True)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel("GLITCHCAM")
        title.setObjectName("heading")
        layout.addWidget(title)
        layout.addWidget(QLabel("LIVE CAMERA  /  VIDEO LAB  /  TELEGRAM VIDEO NOTE"))

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # ---------------- Live tab ----------------
        self.live_tab = QWidget()
        self.tabs.addTab(self.live_tab, "Live Camera")
        live = QVBoxLayout(self.live_tab)
        self.preview = QLabel("Camera is stopped")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(720, 420)
        self.preview.setStyleSheet("background:#08080d;border:1px solid #49365f;border-radius:12px;")
        live.addWidget(self.preview, 1)

        controls = QHBoxLayout()
        self.camera_btn = QPushButton("Start Camera")
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.record_btn = QPushButton("●  Start Recording")
        self.record_btn.clicked.connect(self.toggle_recording)
        self.record_btn.setEnabled(False)
        controls.addWidget(self.camera_btn)
        controls.addWidget(self.record_btn)
        live.addLayout(controls)

        mic_row = QHBoxLayout()
        self.mic_check = QCheckBox("Record microphone")
        self.mic_check.setChecked(True)
        self.mic_combo = QComboBox()
        self.mic_combo.addItems(list_microphones())
        mic_row.addWidget(self.mic_check)
        mic_row.addWidget(self.mic_combo, 1)
        live.addLayout(mic_row)

        effect_row = QHBoxLayout()
        self.effect = QComboBox()
        self.effect.addItems(EFFECT_NAMES)
        self.intensity = QSlider(Qt.Horizontal)
        self.intensity.setRange(1, 100)
        self.intensity.setValue(45)
        effect_row.addWidget(QLabel("Effect"))
        effect_row.addWidget(self.effect)
        effect_row.addWidget(QLabel("Intensity"))
        effect_row.addWidget(self.intensity, 1)
        live.addLayout(effect_row)

        # ---------------- Video tab ----------------
        self.video_tab = QWidget()
        self.tabs.addTab(self.video_tab, "Video Converter")
        vbox = QVBoxLayout(self.video_tab)
        vbox.addWidget(QLabel("Choose a video (with sound), then render a square Telegram-ready video message."))
        self.source_edit = QLineEdit()
        browse = QPushButton("Choose Video…")
        browse.clicked.connect(self.choose_video)
        row = QHBoxLayout()
        row.addWidget(self.source_edit, 1)
        row.addWidget(browse)
        vbox.addLayout(row)
        self.convert_btn = QPushButton("Prepare Round Video")
        self.convert_btn.clicked.connect(self.convert_video)
        vbox.addWidget(self.convert_btn)
        self.converted_label = QLabel("Output: not prepared")
        vbox.addWidget(self.converted_label)
        vbox.addStretch()

        # ---------------- Telegram tab ----------------
        self.telegram_tab = QWidget()
        self.tabs.addTab(self.telegram_tab, "Telegram")
        form = QFormLayout(self.telegram_tab)
        self.api_id = QLineEdit()
        self.api_hash = QLineEdit()
        self.api_hash.setEchoMode(QLineEdit.Password)
        self.destination = QLineEdit()
        self.api_id.setPlaceholderText("api_id from my.telegram.org")
        self.api_hash.setPlaceholderText("api_hash from my.telegram.org")
        self.destination.setPlaceholderText("@username, chat ID, or 'me' for Saved Messages")
        form.addRow("API ID", self.api_id)
        form.addRow("API Hash", self.api_hash)
        form.addRow("Destination chat", self.destination)
        self.save_btn = QPushButton("Save Telegram Settings")
        self.save_btn.clicked.connect(lambda: self.save_settings(True))
        form.addRow(self.save_btn)
        self.login_btn = QPushButton("Log in to Telegram (only needed once)")
        self.login_btn.clicked.connect(lambda: self.run_telegram(send=False))
        form.addRow(self.login_btn)
        self.send_btn = QPushButton("Send Prepared Video Message")
        self.send_btn.clicked.connect(lambda: self.run_telegram(send=True))
        form.addRow(self.send_btn)
        self.telegram_status = QLabel(
            "Saved login found — no need to log in again." if session_exists()
            else "Not logged in yet. Press the login button once."
        )
        self.telegram_status.setWordWrap(True)
        form.addRow(self.telegram_status)
        self.load_settings()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # ---------------- helpers ----------------
    @contextmanager
    def preview_paused(self):
        """Stop the heavy per-frame timer while a dialog is open, so the dialog can paint."""
        self.timer.stop()
        try:
            yield
        finally:
            self.timer.start(30)

    def keep_job(self, job):
        self.jobs.append(job)
        job.finished.connect(lambda: self.jobs.remove(job) if job in self.jobs else None)
        job.start()

    # ---------------- camera ----------------
    def toggle_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
                QMessageBox.critical(self, "Camera error", "Could not open camera 0.")
                return
            self.camera_btn.setText("Stop Camera")
            self.record_btn.setEnabled(True)
        else:
            if self.recording:
                self.stop_recording()
            self.cap.release()
            self.cap = None
            self.current_frame = None
            self.camera_btn.setText("Start Camera")
            self.record_btn.setEnabled(False)
            self.preview.setText("Camera is stopped")

    def update_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        frame = cv2.flip(frame, 1)
        processed = apply_glitch(frame, self.intensity.value(), self.effect.currentText())
        self.current_frame = processed
        if self.recording and self.writer is not None:
            self.writer.write(processed)
            self.rec_frames += 1
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    # ---------------- recording (video + microphone) ----------------
    def toggle_recording(self):
        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        if self.current_frame is None:
            QMessageBox.warning(self, "Not ready", "Wait for the first camera frame, then try again.")
            return
        with self.preview_paused():
            path, _ = QFileDialog.getSaveFileName(
                self, "Save recording", self.output_file, "MP4 Video (*.mp4)"
            )
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"

        self.rec_tmp = Path(tempfile.mkdtemp(prefix="glitchcam_"))
        h, w = self.current_frame.shape[:2]
        self.writer = cv2.VideoWriter(str(self.rec_tmp / "video.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        if not self.writer.isOpened():
            self.writer = None
            shutil.rmtree(self.rec_tmp, ignore_errors=True)
            QMessageBox.critical(self, "Recording error", "Could not create video file.")
            return

        if self.mic_check.isChecked():
            try:
                self.audio_proc = start_audio_capture(self.mic_combo.currentText(), self.rec_tmp / "audio.wav")
            except Exception as e:
                self.writer.release()
                self.writer = None
                shutil.rmtree(self.rec_tmp, ignore_errors=True)
                QMessageBox.critical(self, "Microphone error", str(e))
                return

        self.output_file = path
        self.rec_frames = 0
        self.rec_start = time.monotonic()
        self.recording = True
        self.record_btn.setText("■  Stop Recording")

    def _finish_job(self, tmp, with_audio, dest, elapsed, frames):
        try:
            return finalize_recording(
                tmp / "video.mp4", (tmp / "audio.wav") if with_audio else None,
                dest, elapsed, frames)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def stop_recording(self, wait=False):
        elapsed = time.monotonic() - self.rec_start
        frames = self.rec_frames
        self.recording = False
        if self.writer:
            self.writer.release()
            self.writer = None
        with_audio = self.audio_proc is not None
        stop_audio_capture(self.audio_proc)
        self.audio_proc = None
        tmp, dest = self.rec_tmp, self.output_file
        self.record_btn.setText("●  Start Recording")
        if tmp is None:
            return
        if wait:                      # window is closing: finish synchronously
            try:
                self._finish_job(tmp, with_audio, dest, elapsed, frames)
            except Exception:
                pass
            return
        self.record_btn.setEnabled(False)
        self.record_btn.setText("Saving…")
        job = FuncWorker(self._finish_job, tmp, with_audio, dest, elapsed, frames)

        def ok(path):
            self.record_btn.setText("●  Start Recording")
            self.record_btn.setEnabled(self.cap is not None)
            self.source_edit.setText(path)
            note = "with sound" if with_audio else "WITHOUT sound (microphone was off)"
            QMessageBox.information(
                self, "Saved",
                f"Recording saved {note}:\n{path}\n\nIt was also selected in the Video Converter tab.")

        def bad(msg):
            self.record_btn.setText("●  Start Recording")
            self.record_btn.setEnabled(self.cap is not None)
            QMessageBox.critical(self, "Saving failed", msg)

        job.succeeded.connect(ok)
        job.failed.connect(bad)
        self.keep_job(job)

    # ---------------- converter ----------------
    def choose_video(self):
        with self.preview_paused():
            path, _ = QFileDialog.getOpenFileName(
                self, "Choose video", str(Path.home()), "Videos (*.mp4 *.mov *.mkv *.avi)"
            )
        if path:
            self.source_edit.setText(path)

    def convert_video(self):
        source = self.source_edit.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "Missing video", "Choose a valid video file first.")
            return
        with self.preview_paused():
            dest, _ = QFileDialog.getSaveFileName(
                self, "Save Telegram video message", str(Path.home() / "Videos" / "glitchcam_round.mp4"),
                "MP4 Video (*.mp4)"
            )
        if not dest:
            return
        if not dest.lower().endswith(".mp4"):
            dest += ".mp4"
        self.convert_btn.setEnabled(False)
        self.converted_label.setText("Converting…")
        job = FuncWorker(prepare_video_note, source, dest)

        def ok(path):
            self.convert_btn.setEnabled(True)
            self.converted_path = path
            self.converted_label.setText(f"Output: {path}")
            QMessageBox.information(self, "Ready", "Square video message (with sound) prepared.")

        def bad(msg):
            self.convert_btn.setEnabled(True)
            self.converted_label.setText("Output: not prepared")
            QMessageBox.critical(self, "Conversion error", msg)

        job.succeeded.connect(ok)
        job.failed.connect(bad)
        self.keep_job(job)

    # ---------------- settings ----------------
    def load_settings(self):
        if SETTINGS.exists():
            values = {}
            for line in SETTINGS.read_text().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    values[k] = v
            self.api_id.setText(values.get("api_id", ""))
            self.api_hash.setText(values.get("api_hash", ""))
            self.destination.setText(values.get("destination", ""))

    def save_settings(self, notify=False):
        data = (f"api_id={self.api_id.text().strip()}\n"
                f"api_hash={self.api_hash.text().strip()}\n"
                f"destination={self.destination.text().strip()}\n")
        fd = os.open(SETTINGS, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(data)
        if notify:
            QMessageBox.information(self, "Saved", "Settings saved locally with restricted permissions.")

    # ---------------- telegram ----------------
    def run_telegram(self, send):
        api_id, api_hash = self.api_id.text().strip(), self.api_hash.text().strip()
        dest = self.destination.text().strip()
        if not (api_id.isdigit() and api_hash):
            QMessageBox.warning(self, "Telegram settings", "Fill a numeric API ID and the API Hash first.")
            return
        video = ""
        if send:
            if not dest:
                QMessageBox.warning(self, "Telegram settings", "Fill the destination chat.")
                return
            if not self.converted_path or not Path(self.converted_path).is_file():
                QMessageBox.warning(self, "No prepared video", "Prepare a round video first.")
                return
            video = self.converted_path
        self.save_settings()
        self.send_btn.setEnabled(False)
        self.login_btn.setEnabled(False)

        worker = TelegramWorker(api_id, api_hash, dest, video)
        self.tg_worker = worker
        worker.status.connect(self.telegram_status.setText)
        worker.prompt.connect(self.ask_telegram)

        def done(msg):
            self.telegram_status.setText(msg)
            self.send_btn.setEnabled(True)
            self.login_btn.setEnabled(True)
            QMessageBox.information(self, "Telegram", msg)

        def bad(msg):
            self.telegram_status.setText("Failed: " + msg)
            self.send_btn.setEnabled(True)
            self.login_btn.setEnabled(True)
            QMessageBox.critical(self, "Telegram error", msg)

        worker.finished_ok.connect(done)
        worker.failed.connect(bad)
        self.keep_job(worker)

    def ask_telegram(self, text, secret):
        with self.preview_paused():
            value, ok = QInputDialog.getText(
                self, "Telegram login", text,
                QLineEdit.Password if secret else QLineEdit.Normal)
        value = value.strip()
        self.tg_worker.provide_answer(value if ok and value else None)

    def closeEvent(self, event):
        if self.recording:
            self.stop_recording(wait=True)
        if self.cap:
            self.cap.release()
        for job in list(self.jobs):
            job.wait(5000)
        event.accept()
