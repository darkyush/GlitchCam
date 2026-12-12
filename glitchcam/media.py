import json
import shutil
import subprocess
import time
from pathlib import Path

NOTE_SIZE = 640
NOTE_MAX_SECONDS = 60


def _need(tool):
    if not shutil.which(tool):
        raise RuntimeError(f"{tool} not found. Install it: sudo apt install ffmpeg")


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "FFmpeg failed")[-1800:])
    return p


def probe(path):
    """Return {'has_audio': bool, 'duration': float} for a media file."""
    _need("ffprobe")
    p = _run(["ffprobe", "-v", "error", "-show_entries",
              "format=duration:stream=codec_type", "-of", "json", str(path)])
    info = json.loads(p.stdout or "{}")
    streams = [s.get("codec_type") for s in info.get("streams", [])]
    try:
        duration = float(info.get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        duration = 0.0
    return {"has_audio": "audio" in streams, "duration": duration}


def prepare_video_note(source, destination):
    """Square 640x640 H.264 + AAC MP4, max 60 s. Audio is required."""
    _need("ffmpeg")
    source = Path(source).expanduser()
    destination = Path(destination).expanduser()
    if not probe(source)["has_audio"]:
        raise RuntimeError(
            "This video has no audio track, so the video message would be silent.\n"
            "Record with the microphone enabled, or pick a video that has sound."
        )
    cmd = [
        "ffmpeg", "-y", "-i", str(source), "-t", str(NOTE_MAX_SECONDS),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", f"crop='min(iw,ih)':'min(iw,ih)',scale={NOTE_SIZE}:{NOTE_SIZE}:flags=lanczos,fps=30,format=yuv420p",
        # Smaller file: higher CRF, slower preset (better compression), and a bitrate cap.
        "-c:v", "libx264", "-preset", "slow", "-crf", "28",
        "-maxrate", "800k", "-bufsize", "1600k",
        "-c:a", "aac", "-b:a", "64k", "-ar", "48000", "-ac", "1",
        "-movflags", "+faststart", str(destination),
    ]
    _run(cmd)
    return str(destination)


# ---------- microphone capture (PulseAudio / PipeWire-Pulse via ffmpeg) ----------

def list_microphones():
    names = ["default"]
    if shutil.which("pactl"):
        p = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
        for line in p.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) > 1 and not parts[1].endswith(".monitor"):
                names.append(parts[1])
    return names


def start_audio_capture(device, wav_path):
    """Start recording the microphone to a WAV file. Returns the ffmpeg process."""
    _need("ffmpeg")
    wav_path = Path(wav_path)
    log_path = wav_path.with_suffix(".log")
    log = open(log_path, "w")
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-f", "pulse", "-i", device or "default",
         "-ac", "1", "-ar", "48000", str(wav_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
    )
    # Wait until audio is really flowing so video and sound start together.
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log.close()
            raise RuntimeError("Microphone could not be opened:\n" + log_path.read_text()[-800:])
        if wav_path.exists() and wav_path.stat().st_size > 4096:
            return proc
        time.sleep(0.03)
    stop_audio_capture(proc)
    raise RuntimeError("Microphone did not deliver any audio. Check the selected input device.")


def stop_audio_capture(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.wait(timeout=5)
    except Exception:
        proc.kill()
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass


# Extra seconds to DELAY the sound if it still plays too early compared with the picture
# (webcams show frames slightly late). Increase in small steps like 0.05 if sound is early;
# use a negative value if the sound is still late.
AUDIO_SYNC_OFFSET = 0.0


def finalize_recording(video_path, audio_path, destination, elapsed, frames):
    """Mux the silent webcam video with the microphone audio into the final MP4.

    Two sync fixes:
    1. The webcam timeline is stretched to the real elapsed time (capture fps varies).
    2. The microphone starts recording BEFORE the first video frame, so its file has
       extra sound at the start. We measure that head start (audio length - video
       length) and cut it off, so sound and picture begin together.
    """
    _need("ffmpeg")
    if frames < 1:
        raise RuntimeError("No frames were recorded.")
    factor = max(0.1, elapsed / (frames / 30.0))
    vf = f"setpts=PTS*{factor:.6f},fps=30,format=yuv420p"
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    af = None
    if audio_path:
        cmd += ["-i", str(audio_path)]
        head_start = probe(audio_path)["duration"] - elapsed - AUDIO_SYNC_OFFSET
        if head_start > 0.005:
            af = f"atrim=start={head_start:.3f},asetpts=PTS-STARTPTS"
        elif head_start < -0.005:
            ms = int(-head_start * 1000)
            af = f"adelay={ms}:all=1"
    cmd += ["-vf", vf, "-map", "0:v:0"]
    if audio_path:
        cmd += ["-map", "1:a:0"]
        if af:
            cmd += ["-af", af]
        cmd += ["-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", str(destination)]
    _run(cmd)
    return str(destination)
