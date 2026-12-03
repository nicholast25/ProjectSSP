"""Load the repository's audio windows and assemble frame-classification batches."""

import json
from pathlib import Path, PureWindowsPath
from typing import TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor

if __package__:
    from .audio_loading import SR, WINDOW_SAMPLES, WINDOW_SECONDS, load_interval_audio
else:
    from audio_loading import SR, WINDOW_SAMPLES, WINDOW_SECONDS, load_interval_audio

IGNORE_INDEX = -100


class AudioWindow(TypedDict):
    waveform: np.ndarray
    intervals: list[dict[str, float]]


class WindowDataset(Dataset[AudioWindow]):
    """Read real or synthetic window records and decode audio on demand."""

    def __init__(self, manifest: Path, split: str) -> None:
        self.windows: list[tuple[Path, float, list[dict[str, float]]]] = []
        with manifest.open(encoding="utf-8-sig") as records:
            for line_number, line in enumerate(records, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["split"] != split:
                    raise ValueError(
                        f"{manifest}:{line_number} must belong to {split!r}"
                    )

                path = manifest.parent / row["audio_path"]
                if "label_intervals" in row:
                    start_sec = row["start_sec"]
                    intervals = row["label_intervals"]
                else:
                    if split != "train":
                        raise ValueError(
                            f"{manifest}:{line_number} is a synthetic training window"
                        )
                    if not path.is_file():
                        # Exported manifests can contain absolute Windows paths from another machine.
                        filename = PureWindowsPath(row["audio_path"]).name
                        path = manifest.parent / "audio" / filename
                    start_sec = 0.0
                    intervals = row["metadata"]["laughter"]

                if not path.is_file():
                    raise FileNotFoundError(
                        f"{manifest}:{line_number} audio file is missing: {path}"
                    )
                self.windows.append((path, start_sec, intervals))

        if not self.windows:
            raise ValueError(f"{manifest} has no {split} windows")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> AudioWindow:
        path, start_sec, intervals = self.windows[index]
        waveform = load_interval_audio(path, start_sec, start_sec + WINDOW_SECONDS)
        return {"waveform": waveform[:WINDOW_SAMPLES], "intervals": intervals}


class LaughterDataCollator:
    """Normalize and pad audio, then sample labels on the released model's grid."""

    def __init__(
        self, feature_extractor: Wav2Vec2FeatureExtractor, config: Wav2Vec2Config
    ) -> None:
        self.feature_extractor = feature_extractor
        receptive_field = 1
        stride = 1
        for kernel, step in zip(config.conv_kernel, config.conv_stride, strict=True):
            receptive_field += (kernel - 1) * stride
            stride *= step
        starts = np.arange(0, WINDOW_SAMPLES - receptive_field + 1, stride)
        self.label_samples = np.linspace(0, WINDOW_SAMPLES - 1, starts.size, dtype=int)
        self.min_audio_samples = np.maximum(
            starts + receptive_field, self.label_samples + 1
        )

    def __call__(self, windows: list[AudioWindow]) -> dict[str, torch.Tensor]:
        waveforms = []
        targets = []
        for window in windows:
            audio = window["waveform"]
            valid_frames = self.min_audio_samples <= len(audio)
            if audio.ndim != 1 or len(audio) > WINDOW_SAMPLES or not valid_frames.any():
                raise ValueError(
                    "Expected mono audio with at least one frame and at most 7 seconds"
                )

            is_laughter = np.zeros_like(valid_frames)
            for interval in window["intervals"]:
                start = round(interval["start_sec"] * SR)
                end = round(interval["end_sec"] * SR)
                is_laughter |= (self.label_samples >= start) & (
                    self.label_samples < end
                )

            waveforms.append(audio)
            targets.append(np.where(valid_frames, is_laughter, IGNORE_INDEX))

        batch = self.feature_extractor(
            waveforms,
            sampling_rate=SR,
            padding="max_length",
            max_length=WINDOW_SAMPLES,
            return_attention_mask=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.from_numpy(np.stack(targets)).long()
        return dict(batch)
