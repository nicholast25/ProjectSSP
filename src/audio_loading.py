"""Decode mono audio at the model sample rate."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16_000
WINDOW_SECONDS = 7.0
WINDOW_SAMPLES = int(SR * WINDOW_SECONDS)


def _resample_mono(audio: np.ndarray, source_sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if int(source_sr) != SR and len(audio):
        audio = resample_poly(audio, SR, int(source_sr)).astype(np.float32)
    return audio


def _ffmpeg_path() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise FileNotFoundError(
            "FFmpeg is required to decode compressed audio such as AudioSet MP3 files, but it was not found on PATH."
        )
    return executable


def _load_with_ffmpeg(
    path: str | Path, start_sec: float, duration_sec: float
) -> np.ndarray:
    command = [
        _ffmpeg_path(),
        "-v",
        "error",
        "-ss",
        str(max(0.0, float(start_sec))),
        "-i",
        str(path),
        "-t",
        str(max(0.0, float(duration_sec))),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def load_audio(path: str | Path, start_sec: float, duration_sec: float) -> np.ndarray:
    path = str(path)
    try:
        info = sf.info(path)
        start_frame = max(0, round(float(start_sec) * info.samplerate))
        frame_count = max(0, round(float(duration_sec) * info.samplerate))
        audio, source_sr = sf.read(
            path,
            start=start_frame,
            frames=frame_count,
            dtype="float32",
            always_2d=True,
        )
        return _resample_mono(audio, source_sr)
    except (OSError, sf.SoundFileError, ValueError):
        return _load_with_ffmpeg(path, start_sec, duration_sec)


def load_window_audio(path: str | Path, start_sec: float) -> np.ndarray:
    audio = load_audio(path, start_sec, WINDOW_SECONDS)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    return audio[:WINDOW_SAMPLES]


def load_interval_audio(
    path: str | Path, start_sec: float, end_sec: float
) -> np.ndarray:
    duration = max(0.0, float(end_sec) - float(start_sec))
    return load_audio(path, start_sec, duration)
