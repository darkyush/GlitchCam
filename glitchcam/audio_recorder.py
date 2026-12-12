import sounddevice as sd
import soundfile as sf
import numpy as np
from PySide6.QtCore import QThread

class AudioRecorder(QThread):
    def __init__(self, output_wav_path, samplerate=44100, channels=1):
        super().__init__()
        self.output_wav_path = output_wav_path
        self.samplerate = samplerate
        self.channels = channels
        self._is_recording = False
        self.frames = []

    def run(self):
        self._is_recording = True
        try:
            with sd.InputStream(samplerate=self.samplerate, channels=self.channels, dtype='float32') as stream:
                while self._is_recording:
                    data, overflowed = stream.read(int(self.samplerate * 0.1)) # 100ms blocks
                    self.frames.append(data.copy())
        except Exception as e:
            print(f"Audio recording error: {e}")
        finally:
            if self.frames:
                audio_data = np.concatenate(self.frames, axis=0)
                sf.write(self.output_wav_path, audio_data, self.samplerate)

    def stop(self):
        self._is_recording = False
        self.wait()