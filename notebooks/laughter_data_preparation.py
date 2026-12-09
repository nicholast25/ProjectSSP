"""Prepare real and synthetic laughter data for the fine-tuning notebook.

This module intentionally stops before model training. It creates source-level
splits, fixed 7-second real windows, duration-validation reports, and a
training-only pool for on-the-fly synthesis from a separate future dataset.
"""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import subprocess
import wave
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, filtfilt, resample_poly
from sklearn.model_selection import train_test_split

try:
    import pedalboard
except ImportError:  # Optional; NumPy/SciPy fallbacks remain available.
    pedalboard = None


logger = logging.getLogger(__name__)


SR = 16_000
WINDOW_SECONDS = 7.0
WINDOW_SAMPLES = int(SR * WINDOW_SECONDS)
MODEL_FRAMES = 349
MAX_REAL_LAUGHTER_GAP_SECONDS = 0.20
MIN_REAL_LAUGHTER_SECONDS = 0.20
SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS = 0.20
MIN_SYNTHETIC_EPISODE_SECONDS = 0.30
NEGATIVE_GUARD_SECONDS = 0.20
SEED = 42
NEW_SYNTHESIS_DATASET = "NewSynthesis"
LABEL_DURATION_TOLERANCE_SECONDS = 0.05

# Probabilities and thresholds used by Omine et al.'s released Data.py.
# These apply to the synthesis augmentation, not to the real-data splits.
OMINE_PRE_LAUGHTER_MUSIC_PROB = 0.10
OMINE_SHORT_MUSIC_PROB = 0.20
OMINE_NO_LAUGHTER_SOUND_PROB = 0.75
OMINE_MIN_NO_LAUGHTER_SECONDS = 5.0
OMINE_SHORT_FRAGMENT_SECONDS = 3.0


@dataclass
class Source:
    source_id: str
    dataset: str
    audio_path: str
    duration_sec: float
    intervals: list[dict[str, float]]
    label_type: str
    split: str | None = None
    group_id: str | None = None
    duration_source: str = "unknown"


@dataclass
class Window:
    window_id: str
    source_id: str
    dataset: str
    audio_path: str
    split: str
    start_sec: float
    duration_sec: float
    label_intervals: list[dict[str, float]]
    labels: list[int]
    window_type: str


def _float(value: Any, default: float | None = None) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_jsonable),
        encoding="utf-8",
    )


def _ffprobe_path() -> str:
    executable = shutil.which("ffprobe")
    if not executable:
        raise FileNotFoundError(
            "FFprobe is required to inspect compressed audio duration, but it was not found on PATH."
        )
    return executable


def _audio_duration_info(
    path: Path, fallback: float | None = None
) -> tuple[float, str]:
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as handle:
                return handle.getnframes() / float(handle.getframerate()), "wave"
        return float(sf.info(str(path)).duration), "soundfile"
    # SoundFile versions do not expose one consistent exception class. The
    # project's older 0.9.0 environment raises RuntimeError for decoder errors.
    except (EOFError, OSError, RuntimeError, wave.Error, ZeroDivisionError):
        try:
            command = [
                _ffprobe_path(),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            duration = float(result.stdout.strip())
            if duration > 0:
                return duration, "ffprobe"
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            logger.debug("FFprobe could not read duration for %s (%s)", path, error)
        if fallback is not None:
            return float(fallback), "fallback"
        raise RuntimeError(f"Could not read audio duration for {path}")


def audio_duration(path: Path, fallback: float | None = None) -> float:
    return _audio_duration_info(path, fallback=fallback)[0]


def merge_intervals(
    intervals: Iterable[dict[str, float]], max_gap_seconds: float = 0.0
) -> list[dict[str, float]]:
    """Merge overlapping intervals, optionally bridging gaps below a threshold.

    A gap exactly equal to ``max_gap_seconds`` stays separate. With the default
    of zero, the function keeps its original overlap/adjacency behavior.
    """
    if max_gap_seconds < 0:
        raise ValueError("max_gap_seconds must be non-negative")
    valid = sorted(
        (
            {"start_sec": float(x["start_sec"]), "end_sec": float(x["end_sec"])}
            for x in intervals
            if float(x["end_sec"]) > float(x["start_sec"])
        ),
        key=lambda x: (x["start_sec"], x["end_sec"]),
    )
    merged: list[dict[str, float]] = []
    for item in valid:
        if not merged:
            merged.append(dict(item))
            continue
        gap = item["start_sec"] - merged[-1]["end_sec"]
        should_merge = gap <= 0.0 or (
            max_gap_seconds > 0.0
            and gap < max_gap_seconds
            and not math.isclose(gap, max_gap_seconds, abs_tol=1e-9)
        )
        if should_merge:
            merged[-1]["end_sec"] = max(merged[-1]["end_sec"], item["end_sec"])
        else:
            merged.append(dict(item))
    return merged


def clean_real_laughter_sources(
    sources: list[Source],
) -> tuple[list[Source], dict[str, Any]]:
    """Merge nearby laughter labels and remove events shorter than 0.2 seconds.

    This runs before source-level split assignment, so train, validation, and
    test windows all use the same cleaned annotation policy.
    """
    cleaned_sources: list[Source] = []
    by_dataset: dict[str, dict[str, int]] = {}
    overall = {
        "sources_before": 0,
        "sources_after": 0,
        "positive_sources_before": 0,
        "positive_sources_after": 0,
        "negative_sources_created": 0,
        "intervals_before": 0,
        "intervals_after_gap_merge": 0,
        "short_intervals_removed": 0,
        "intervals_after_cleaning": 0,
    }

    for source in sources:
        original_intervals = [dict(interval) for interval in source.intervals]
        merged_intervals = merge_intervals(
            original_intervals,
            max_gap_seconds=MAX_REAL_LAUGHTER_GAP_SECONDS,
        )
        retained_intervals = [
            interval
            for interval in merged_intervals
            if (
                interval["end_sec"] - interval["start_sec"]
                >= MIN_REAL_LAUGHTER_SECONDS
                or math.isclose(
                    interval["end_sec"] - interval["start_sec"],
                    MIN_REAL_LAUGHTER_SECONDS,
                    abs_tol=1e-9,
                )
            )
        ]
        updated = Source(**asdict(source))
        updated.intervals = retained_intervals
        updated.label_type = "positive" if retained_intervals else "negative"
        cleaned_sources.append(updated)

        stats = by_dataset.setdefault(
            source.dataset,
            {
                "sources_before": 0,
                "sources_after": 0,
                "positive_sources_before": 0,
                "positive_sources_after": 0,
                "negative_sources_created": 0,
                "intervals_before": 0,
                "intervals_after_gap_merge": 0,
                "short_intervals_removed": 0,
                "intervals_after_cleaning": 0,
            },
        )
        source_stats = {
            "sources_before": 1,
            "sources_after": 1,
            "positive_sources_before": int(bool(original_intervals)),
            "positive_sources_after": int(bool(retained_intervals)),
            "negative_sources_created": int(
                bool(original_intervals) and not retained_intervals
            ),
            "intervals_before": len(original_intervals),
            "intervals_after_gap_merge": len(merged_intervals),
            "short_intervals_removed": len(merged_intervals)
            - len(retained_intervals),
            "intervals_after_cleaning": len(retained_intervals),
        }
        for key, value in source_stats.items():
            stats[key] += value
            overall[key] += value

    return cleaned_sources, {
        "policy": "merge_laughter_gaps_then_remove_short_intervals_before_split",
        "merge_gap_seconds_strictly_less_than": MAX_REAL_LAUGHTER_GAP_SECONDS,
        "minimum_retained_interval_seconds": MIN_REAL_LAUGHTER_SECONDS,
        "overall": overall,
        "by_dataset": by_dataset,
    }


def intervals_overlap(
    start: float, end: float, interval: dict[str, float], guard: float = 0.0
) -> bool:
    return (interval["start_sec"] - guard) < end and (
        interval["end_sec"] + guard
    ) > start


def relative_intervals(
    intervals: list[dict[str, float]],
    start_sec: float,
    duration_sec: float = WINDOW_SECONDS,
) -> list[dict[str, float]]:
    end_sec = start_sec + duration_sec
    output = []
    for interval in intervals:
        if interval["end_sec"] <= start_sec or interval["start_sec"] >= end_sec:
            continue
        output.append(
            {
                "start_sec": max(0.0, interval["start_sec"] - start_sec),
                "end_sec": min(duration_sec, interval["end_sec"] - start_sec),
            }
        )
    return merge_intervals(output)


def intervals_to_labels(intervals: list[dict[str, float]]) -> list[int]:
    mask = np.zeros(WINDOW_SAMPLES, dtype=np.int8)
    for interval in intervals:
        start = max(0, min(WINDOW_SAMPLES, round(interval["start_sec"] * SR)))
        end = max(0, min(WINDOW_SAMPLES, round(interval["end_sec"] * SR)))
        if end > start:
            mask[start:end] = 1
    indices = np.linspace(0, WINDOW_SAMPLES - 1, MODEL_FRAMES, dtype=int)
    return mask[indices].astype(int).tolist()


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


def _load_audio(path: str | Path, start_sec: float, duration_sec: float) -> np.ndarray:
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
    # Older SoundFile releases raise RuntimeError; newer releases may use
    # their own exception subclass. RuntimeError covers the legacy API.
    except (OSError, RuntimeError, ValueError):
        return _load_with_ffmpeg(path, start_sec, duration_sec)


def load_window_audio(path: str | Path, start_sec: float) -> np.ndarray:
    audio = _load_audio(path, start_sec, WINDOW_SECONDS)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    return audio[:WINDOW_SAMPLES]


def load_interval_audio(
    path: str | Path, start_sec: float, end_sec: float
) -> np.ndarray:
    duration = max(0.0, float(end_sec) - float(start_sec))
    return _load_audio(path, start_sec, duration)


def trim_silence(audio: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if not len(audio):
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return audio
    threshold = peak * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(np.abs(audio) >= threshold)
    return audio[active[0] : active[-1] + 1] if len(active) else audio


def _source_from_json(path: Path, audio_path: Path, group_id: str) -> Source:
    raw = json.loads(path.read_text(encoding="utf-8"))
    intervals = []
    for value in raw.values() if isinstance(raw, dict) else raw:
        start = _float(value.get("start_sec"))
        end = _float(value.get("end_sec"))
        if start is not None and end is not None and end > start:
            intervals.append({"start_sec": start, "end_sec": end})
    intervals = merge_intervals(intervals)
    duration, duration_source = _audio_duration_info(audio_path)
    return Source(
        source_id=audio_path.stem,
        dataset="AMI",
        audio_path=str(audio_path),
        duration_sec=duration,
        intervals=intervals,
        label_type="positive" if intervals else "negative",
        group_id=group_id,
        duration_source=duration_source,
    )


def load_ami_sources(root: Path) -> list[Source]:
    audio_root = root / "data" / "AMIcorpus" / "amicorpus"
    label_root = root / "data" / "AMIcorpus" / "laughter_label"
    labels = {path.stem: path for path in label_root.glob("*.json")}
    sources = []
    for audio_path in sorted(audio_root.rglob("*.wav")):
        label_path = labels.get(audio_path.stem)
        if label_path is None:
            raise FileNotFoundError(f"No AMI laughter label for {audio_path.name}")
        group_id = audio_path.stem[:6]
        sources.append(_source_from_json(label_path, audio_path, group_id))
    if len(sources) != len(labels):
        raise ValueError(
            f"AMI audio/label mismatch: audio={len(sources)}, labels={len(labels)}"
        )
    return sources


def _find_csv(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} below {root}")
    return matches[0]


def _annotation_intervals(row: pd.Series) -> list[dict[str, float]]:
    offset = _float(row.get("window_start"), 0.0) or 0.0
    intervals = []
    for suffix in ("", ".1", ".2", ".3", ".4"):
        start = _float(row.get("Start" + suffix))
        end = _float(row.get("End" + suffix))
        if start is not None and end is not None and end > start:
            intervals.append({"start_sec": start + offset, "end_sec": end + offset})
    return intervals


def load_audioset_sources(root: Path) -> list[Source]:
    audio_root = root / "data" / "AudioSet-Gillick"
    laughter_csv = _find_csv(audio_root, "clean_laughter_annotations.csv")
    distractor_csv = _find_csv(audio_root, "clean_distractor_annotations.csv")
    laughter = pd.read_csv(laughter_csv, dtype=str).fillna("")
    distractor = pd.read_csv(distractor_csv, dtype=str).fillna("")

    audio_by_id = {
        path.stem.removeprefix("yt_"): path
        for path in audio_root.rglob("yt_*.mp3")
    }
    sources: list[Source] = []

    for file_id, group in laughter.groupby("FileID", sort=True):
        if file_id not in audio_by_id:
            continue
        intervals = merge_intervals(
            i for _, row in group.iterrows() for i in _annotation_intervals(row)
        )
        if not intervals:
            continue
        row0 = group.iloc[0]
        duration = _float(row0.get("audio_length"), 10.0) or 10.0
        duration_source = "annotation"
        sources.append(
            Source(
                source_id=f"AudioSet:{file_id}",
                dataset="AudioSet-Gillick",
                audio_path=str(audio_by_id[file_id]),
                duration_sec=duration,
                intervals=intervals,
                label_type="positive",
                group_id=file_id,
                duration_source=duration_source,
            )
        )

    for file_id, group in distractor.groupby("FileID", sort=True):
        if file_id not in audio_by_id:
            continue
        row0 = group.iloc[0]
        duration = _float(row0.get("audio_length"), 10.0) or 10.0
        duration_source = "annotation"
        sources.append(
            Source(
                source_id=f"AudioSet:{file_id}",
                dataset="AudioSet-Gillick",
                audio_path=str(audio_by_id[file_id]),
                duration_sec=duration,
                intervals=[],
                label_type="negative",
                group_id=file_id,
                duration_source=duration_source,
            )
        )

    # The two annotation files are expected to be disjoint.
    ids = [source.source_id for source in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("AudioSet laughter and distractor annotations overlap")
    return sorted(sources, key=lambda source: source.source_id)


def load_yousmile_sources(root: Path) -> list[Source]:
    data_root = root / "data" / "YouSmile"
    metadata_path = data_root / "temporal_combined_existing.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sources = []
    for entry in metadata:
        stem = Path(str(entry["name"])).stem
        audio_path = data_root / f"{stem}.wav"
        if not audio_path.exists():
            raise FileNotFoundError(f"Missing YouSmile audio for {entry['name']}")
        intervals = []
        for event in entry.get("laughter_events", []) or []:
            start = _float(event.get("start"))
            end = _float(event.get("end"))
            if start is not None and end is not None and end > start:
                intervals.append({"start_sec": start, "end_sec": end})
        intervals = merge_intervals(intervals)
        duration, duration_source = _audio_duration_info(audio_path)
        sources.append(
            Source(
                source_id=f"YouSmile:{stem}",
                dataset="YouSmile",
                audio_path=str(audio_path),
                duration_sec=duration,
                intervals=intervals,
                label_type="positive" if intervals else "negative",
                split=str(entry.get("split", "train")),
                group_id=stem,
                duration_source=duration_source,
            )
        )
    return sources


def _audio_files(root: Path) -> list[Path]:
    extensions = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def _environment_dataset_name(path: str | Path) -> str:
    normalized = str(path).lower().replace("\\", "/")
    if "irmas" in normalized:
        return "IRMAS"
    if "esc-50" in normalized or "/esc50/" in normalized:
        return "ESC-50"
    return "OtherEnvironment"


def load_environment_audio_paths(
    root: str | Path | None,
) -> tuple[list[str], dict[str, int]]:
    """Collect IRMAS, ESC-50, and other environmental audio files."""
    if root is None:
        return [], {}
    root = Path(root).resolve()
    if not root.exists():
        return [], {}
    paths = [str(path) for path in _audio_files(root)]
    counts: dict[str, int] = {}
    for path in paths:
        dataset = _environment_dataset_name(path)
        counts[dataset] = counts.get(dataset, 0) + 1
    return paths, counts


def _is_laughter_file(path: Path, laughter_root: Path) -> bool:
    """Keep laughter clips and exclude VocalSound cough/sigh/sneeze files."""
    relative_parts = {
        part.lower() for part in path.relative_to(laughter_root).parts[:-1]
    }
    stem = path.stem.lower()
    # Laughterscape's denoised directory contains laughter-only clips.
    return (
        "denoised" in relative_parts
        or "laughter" in relative_parts
        or "laughter" in stem
    )


def load_new_synthesis_sources(
    background_root: str | Path | None,
    laughter_root: str | Path | None = None,
) -> list[Source]:
    """Load a separate future synthesis dataset.

    Expected layout::

        LJSpeech-1.1/wavs/             # clean background audio
        new_synthesis_data/laughter/   # optional future laughter clips

    ``background_root`` may be an LJSpeech directory containing ``wavs/`` or a
    directory containing ``backgrounds/``. The entire file in ``laughter/`` is
    treated as one laughter interval. These sources never enter the real
    AMI/AudioSet/YouSmile evaluation manifests.
    """
    if background_root is None:
        return []
    root = Path(background_root).resolve()
    if not root.exists():
        return []
    if (root / "wavs").exists():
        background_dir = root / "wavs"
    elif (root / "backgrounds").exists():
        background_dir = root / "backgrounds"
    else:
        background_dir = root
    if laughter_root is None and (root / "laughter").exists():
        laughter_root = root / "laughter"
    laughter_dir = Path(laughter_root).resolve() if laughter_root is not None else None

    sources: list[Source] = []
    ljspeech_backgrounds = (
        background_dir.name.lower() == "wavs"
        and root.name.lower().startswith("ljspeech")
    )
    for audio_path in _audio_files(background_dir):
        if ljspeech_backgrounds:
            # LJSpeech utterances are used as one base example and padded or
            # truncated to the model's fixed 7-second window on load.
            duration, duration_source = WINDOW_SECONDS, "ljspeech_window"
        else:
            duration, duration_source = _audio_duration_info(audio_path)
        sources.append(
            Source(
                source_id=f"{NEW_SYNTHESIS_DATASET}:background:{audio_path.stem}",
                dataset=NEW_SYNTHESIS_DATASET,
                audio_path=str(audio_path),
                duration_sec=duration,
                intervals=[],
                label_type="negative",
                split="train",
                group_id=audio_path.stem,
                duration_source=duration_source,
            )
        )

    laughter_files = (
        [
            path
            for path in _audio_files(laughter_dir)
            if _is_laughter_file(path, laughter_dir)
        ]
        if laughter_dir and laughter_dir.exists()
        else []
    )
    for audio_path in laughter_files:
        # Laughter clips are decoded lazily and limited to the first 10 s,
        # matching the source implementation's laughter-load limit.
        duration, duration_source = 10.0, "lazy_first_10_seconds"
        sources.append(
            Source(
                source_id=f"{NEW_SYNTHESIS_DATASET}:laughter:{audio_path.stem}",
                dataset=NEW_SYNTHESIS_DATASET,
                audio_path=str(audio_path),
                duration_sec=duration,
                intervals=[{"start_sec": 0.0, "end_sec": duration}],
                label_type="positive",
                split="train",
                group_id=audio_path.stem,
                duration_source=duration_source,
            )
        )
    return sources


def assign_splits(
    sources: list[Source], fold_id: int = 0, seed: int = SEED
) -> list[Source]:
    rng = random.Random(seed)
    output = [Source(**asdict(source)) for source in sources]

    ami = [source for source in output if source.dataset == "AMI"]
    groups = sorted({source.group_id for source in ami})
    if len(groups) < 3:
        raise ValueError(f"AMI needs at least three groups, found {groups}")
    test_group = groups[fold_id % len(groups)]
    val_group = groups[(fold_id + 1) % len(groups)]
    for source in ami:
        source.split = (
            "test"
            if source.group_id == test_group
            else "validation"
            if source.group_id == val_group
            else "train"
        )

    audioset = [source for source in output if source.dataset == "AudioSet-Gillick"]
    ids = np.arange(len(audioset))
    labels = np.array([source.label_type for source in audioset])
    train_ids, temp_ids = train_test_split(
        ids, test_size=0.20, random_state=seed, stratify=labels
    )
    temp_labels = labels[temp_ids]
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.50, random_state=seed, stratify=temp_labels
    )
    for index in train_ids:
        audioset[index].split = "train"
    for index in val_ids:
        audioset[index].split = "validation"
    for index in test_ids:
        audioset[index].split = "test"

    for source in output:
        if source.dataset == "YouSmile":
            # YouSmile is held out completely for final cross-dataset testing.
            source.split = "test"

    rng.shuffle(output)
    return output


def validate_label_durations(
    sources: list[Source], tolerance_sec: float = LABEL_DURATION_TOLERANCE_SECONDS
) -> dict[str, Any]:
    """Check that every label interval lies inside its audio duration.

    A source with no laughter intervals is valid by definition. Small boundary
    differences up to ``tolerance_sec`` are accepted, because annotation and
    decoder durations can differ slightly due to rounding.
    """

    def measure(source: Source) -> tuple[Source, float, str]:
        if not source.intervals and source.duration_source == "annotation":
            return source, source.duration_sec, "annotation_no_labels"
        measured, measured_source = _audio_duration_info(
            Path(source.audio_path), fallback=source.duration_sec
        )
        return source, measured, measured_source

    # MP3 duration probing starts a process per file, so use a small worker
    # pool. WAV files are handled quickly through soundfile.
    with ThreadPoolExecutor(max_workers=16) as executor:
        measured_sources = list(executor.map(measure, sources))

    rows = []
    for source, measured_duration, measured_source in measured_sources:
        starts = [float(interval["start_sec"]) for interval in source.intervals]
        ends = [float(interval["end_sec"]) for interval in source.intervals]
        label_start = min(starts) if starts else None
        label_end = max(ends) if ends else None
        start_violation = (
            max(0.0, -(label_start or 0.0)) if label_start is not None else 0.0
        )
        end_violation = (
            max(0.0, (label_end or 0.0) - measured_duration)
            if label_end is not None
            else 0.0
        )
        valid = (
            start_violation <= tolerance_sec
            and end_violation <= tolerance_sec
            and measured_duration > 0
        )
        rows.append(
            {
                "source_id": source.source_id,
                "dataset": source.dataset,
                "audio_path": source.audio_path,
                "declared_duration_sec": float(source.duration_sec),
                "audio_duration_sec": float(measured_duration),
                "declared_duration_source": source.duration_source,
                "measured_duration_source": measured_source,
                "duration_difference_sec": float(
                    measured_duration - source.duration_sec
                ),
                "label_start_sec": label_start,
                "label_end_sec": label_end,
                "start_violation_sec": start_violation,
                "end_violation_sec": end_violation,
                "valid": valid,
            }
        )
    invalid = [row for row in rows if not row["valid"]]
    mismatch_count_by_dataset = {}
    by_dataset = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        mismatch_count_by_dataset[dataset] = sum(not row["valid"] for row in subset)
        by_dataset[dataset] = {
            "sources": len(subset),
            "valid": sum(row["valid"] for row in subset),
            "invalid": sum(not row["valid"] for row in subset),
            "max_end_violation_sec": max(
                (row["end_violation_sec"] for row in subset), default=0.0
            ),
        }
    return {
        "tolerance_sec": tolerance_sec,
        "sources": len(rows),
        "valid_sources": len(rows) - len(invalid),
        "invalid_sources": len(invalid),
        "mismatch_count": len(invalid),
        "mismatch_count_by_dataset": mismatch_count_by_dataset,
        "by_dataset": by_dataset,
        "invalid": invalid,
        "rows": rows,
    }


def repair_label_durations(
    sources: list[Source], duration_report: dict[str, Any]
) -> tuple[list[Source], dict[str, Any]]:
    """Clip out-of-bounds labels to the measured audio duration.

    The original intervals remain available in ``label_duration_report.json``.
    The returned sources are safe for window extraction and evaluation because
    their labels cannot extend past the audio they describe.
    """
    measured_durations = {
        row["source_id"]: float(row["audio_duration_sec"])
        for row in duration_report["rows"]
    }
    repaired: list[Source] = []
    corrections = []
    interval_corrections = 0
    duration_updates = 0
    for source in sources:
        updated = Source(**asdict(source))
        if source.source_id in measured_durations:
            updated.duration_sec = measured_durations[source.source_id]
            matching = next(
                row
                for row in duration_report["rows"]
                if row["source_id"] == source.source_id
            )
            updated.duration_source = matching["measured_duration_source"]
        original_intervals = [dict(interval) for interval in source.intervals]
        clipped_intervals = merge_intervals(
            {
                "start_sec": max(
                    0.0, min(float(interval["start_sec"]), updated.duration_sec)
                ),
                "end_sec": max(
                    0.0, min(float(interval["end_sec"]), updated.duration_sec)
                ),
            }
            for interval in original_intervals
        )
        updated.intervals = clipped_intervals
        updated.label_type = "positive" if clipped_intervals else "negative"
        intervals_changed = original_intervals != clipped_intervals
        duration_changed = source.duration_sec != updated.duration_sec
        if intervals_changed:
            interval_corrections += 1
        if duration_changed:
            duration_updates += 1
        if intervals_changed or duration_changed:
            corrections.append(
                {
                    "source_id": source.source_id,
                    "dataset": source.dataset,
                    "original_duration_sec": source.duration_sec,
                    "measured_duration_sec": updated.duration_sec,
                    "original_intervals": original_intervals,
                    "repaired_intervals": clipped_intervals,
                }
            )
        repaired.append(updated)
    return repaired, {
        "policy": "clip_interval_boundaries_to_measured_audio_duration",
        "sources_changed": len(corrections),
        "sources_with_interval_clipping": interval_corrections,
        "sources_with_duration_update": duration_updates,
        "corrections": corrections,
    }


def exclude_invalid_sources(
    sources: list[Source], duration_report: dict[str, Any]
) -> tuple[list[Source], dict[str, Any]]:
    """Remove sources whose labels exceed the measured audio duration."""
    invalid_ids = {row["source_id"] for row in duration_report["invalid"]}
    kept = [source for source in sources if source.source_id not in invalid_ids]
    excluded = [source for source in sources if source.source_id in invalid_ids]
    by_dataset: dict[str, int] = {}
    for source in excluded:
        by_dataset[source.dataset] = by_dataset.get(source.dataset, 0) + 1
    return kept, {
        "policy": "exclude_sources_with_audio_label_duration_mismatch",
        "excluded_sources": len(excluded),
        "excluded_by_dataset": by_dataset,
        "excluded_source_ids": sorted(invalid_ids),
    }


def _window_start_for_interval(source: Source, interval: dict[str, float]) -> float:
    if source.duration_sec <= WINDOW_SECONDS:
        return 0.0
    center = (interval["start_sec"] + interval["end_sec"]) / 2.0
    return max(
        0.0, min(center - WINDOW_SECONDS / 2.0, source.duration_sec - WINDOW_SECONDS)
    )


def _make_window(source: Source, start: float, window_type: str, index: int) -> Window:
    rel = relative_intervals(source.intervals, start)
    return Window(
        window_id=f"{source.source_id}:{window_type}:{index}:{start:.3f}",
        source_id=source.source_id,
        dataset=source.dataset,
        audio_path=source.audio_path,
        split=source.split or "train",
        start_sec=float(start),
        duration_sec=WINDOW_SECONDS,
        label_intervals=rel,
        labels=intervals_to_labels(rel),
        window_type=window_type,
    )


def _is_clean_window(source: Source, start: float) -> bool:
    end = start + WINDOW_SECONDS
    return not any(
        intervals_overlap(start, end, interval, NEGATIVE_GUARD_SECONDS)
        for interval in source.intervals
    )


def build_real_windows(sources: list[Source]) -> list[Window]:
    windows: list[Window] = []
    for source in sources:
        if source.label_type == "positive":
            for index, interval in enumerate(source.intervals):
                start = _window_start_for_interval(source, interval)
                windows.append(_make_window(source, start, "real_positive", index))

        allow_negative = source.dataset == "AMI" or source.label_type == "negative"
        if allow_negative:
            if source.duration_sec <= WINDOW_SECONDS:
                starts = [0.0]
            else:
                starts = list(
                    np.arange(
                        0.0, source.duration_sec - WINDOW_SECONDS + 1e-6, WINDOW_SECONDS
                    )
                )
            negative_index = 0
            for start in starts:
                if _is_clean_window(source, float(start)):
                    windows.append(
                        _make_window(
                            source, float(start), "real_negative", negative_index
                        )
                    )
                    negative_index += 1
    return windows


def build_synthetic_pools(
    sources: list[Source], environment_paths: list[str] | None = None
) -> dict[str, Any]:
    """Build synthesis pools directly, without making frame labels for every source."""
    train_sources = [
        source
        for source in sources
        if source.dataset == NEW_SYNTHESIS_DATASET and source.split == "train"
    ]
    base_windows = [
        {
            "window_id": f"{source.source_id}:real_negative:0:0.000",
            "source_id": source.source_id,
            "dataset": source.dataset,
            "audio_path": source.audio_path,
            "split": source.split or "train",
            "start_sec": 0.0,
            "duration_sec": WINDOW_SECONDS,
            "label_intervals": [],
            "labels": [],
            "window_type": "real_negative",
        }
        for source in train_sources
        if not source.intervals
    ]
    laughter_sources = [
        {
            "source_id": source.source_id,
            "dataset": source.dataset,
            "audio_path": source.audio_path,
            "intervals": source.intervals,
        }
        for source in train_sources
        if source.intervals
    ]
    return {
        "base_windows": base_windows,
        "laughter_sources": laughter_sources,
        "num_base_windows": len(base_windows),
        "num_laughter_sources": len(laughter_sources),
        "source_datasets": sorted({source.dataset for source in sources}),
        "dataset": NEW_SYNTHESIS_DATASET,
        "environment_sources": environment_paths or [],
        "min_laughter_episode_seconds": MIN_SYNTHETIC_EPISODE_SECONDS,
        "merge_laughter_gap_seconds_strictly_less_than": (
            SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS
        ),
        "max_laughter_episodes": 4,
        "environment_rules": {
            "pre_laughter_irmas_probability": OMINE_PRE_LAUGHTER_MUSIC_PROB,
            "pre_laughter_short_irmas_probability": OMINE_SHORT_MUSIC_PROB,
            "post_laughter_esc_probability_in_no_laughter_gap": OMINE_NO_LAUGHTER_SOUND_PROB,
            "post_laughter_min_gap_seconds": OMINE_MIN_NO_LAUGHTER_SECONDS,
            "short_fragment_max_seconds": OMINE_SHORT_FRAGMENT_SECONDS,
            "post_laughter_effects": {
                "quantization": 0.02,
                "reverb": 0.12,
                "compression": 0.15,
                "low_pass": 0.08,
            },
        },
        "seed": SEED,
    }


def split_nonsilent_segments(
    audio: np.ndarray,
    top_db: float = 40.0,
    min_silence_seconds: float = SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS,
) -> list[tuple[int, int]]:
    """Return active episodes, joining gaps below 0.2 seconds and dropping
    episodes shorter than 0.3 seconds.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if not len(audio):
        return []
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return []
    active = np.abs(audio) >= peak * (10.0 ** (-top_db / 20.0))
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    if not len(starts):
        return []
    merged: list[list[int]] = []
    min_silence_samples = int(min_silence_seconds * SR)
    for start, end in zip(starts.tolist(), ends.tolist()):
        if merged and start - merged[-1][1] < min_silence_samples:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [
        (start, end)
        for start, end in merged
        if end - start >= int(MIN_SYNTHETIC_EPISODE_SECONDS * SR)
    ]


def extract_first_laughter_episode(audio: np.ndarray) -> np.ndarray:
    """Return the first usable episode; continue if trimming makes one too short."""
    segments = split_nonsilent_segments(audio)
    min_samples = int(MIN_SYNTHETIC_EPISODE_SECONDS * SR)
    for start, end in segments:
        start = max(0, start - int(0.1 * SR))
        candidate = trim_silence(np.asarray(audio[start:end], dtype=np.float32))
        if len(candidate) >= min_samples:
            return candidate
    return np.zeros(0, dtype=np.float32)


def _low_pass_filter(
    audio: np.ndarray, cutoff_hz: float, rng: np.random.Generator
) -> np.ndarray:
    if len(audio) < 32:
        return audio
    cutoff_hz = float(np.clip(cutoff_hz, 100.0, SR / 2.0 - 100.0))
    try:
        b, a = butter(5, cutoff_hz / (0.5 * SR), btype="low")
        padlen = min(len(audio) - 1, 3 * max(len(a), len(b)))
        return filtfilt(b, a, audio, padlen=padlen).astype(np.float32)
    except (ValueError, np.linalg.LinAlgError):
        return audio


def _pedalboard_effect(audio: np.ndarray, effect: Any) -> np.ndarray:
    if pedalboard is None:
        return audio
    try:
        output = pedalboard.Pedalboard([effect])(audio.astype(np.float32), SR)
        return np.asarray(output, dtype=np.float32)
    except (RuntimeError, ValueError):
        return audio


def _change_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    if len(audio) < 2 or abs(speed - 1.0) < 1e-3:
        return audio
    new_length = max(2, round(len(audio) / speed))
    old_x = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    new_x = np.linspace(0.0, 1.0, new_length, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def augment_laughter_clip(
    audio: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, list[str]]:
    """Apply the paper's probabilistic laughter loudness/pitch/speed/effect changes."""
    audio = np.asarray(audio, dtype=np.float32).copy()
    applied: list[str] = []
    audio *= float(rng.uniform(0.3, 1.2))
    applied.append("random_loudness")
    if pedalboard is not None and rng.random() < 0.5:
        audio = _pedalboard_effect(
            audio, pedalboard.PitchShift(float(rng.uniform(-10.0, 10.0)))
        )
        applied.append("pitch_shift")
    if rng.random() < 0.5:
        audio = _change_speed(audio, float(np.clip(rng.normal(1.0, 0.3), 0.75, 2.0)))
        applied.append("speed_change")
    if rng.random() < 0.05:
        if pedalboard is not None:
            audio = _pedalboard_effect(
                audio,
                pedalboard.Reverb(
                    room_size=float(rng.random()),
                    damping=float(rng.uniform(0.1, 1.0)),
                    wet_level=float(rng.uniform(0.0, 0.5)),
                    dry_level=1.0,
                    width=1.0,
                    freeze_mode=0.0,
                ),
            )
        else:
            delay = int(rng.uniform(0.03, 0.08) * SR)
            if delay < len(audio):
                audio[delay:] += 0.2 * audio[:-delay]
        applied.append("reverb")
    if pedalboard is not None and rng.random() < 0.15:
        audio = _pedalboard_effect(
            audio,
            pedalboard.Compressor(
                threshold_db=-30.0,
                ratio=float(rng.uniform(1.0, 10.0)),
                attack_ms=1.0,
                release_ms=100.0,
            ),
        )
        applied.append("compression")
    if rng.random() < 0.05:
        audio = _low_pass_filter(audio, float(rng.uniform(2000.0, 3000.0)), rng)
        applied.append("low_pass")
    return audio.astype(np.float32), applied


def _environment_paths(environment_paths: list[str], dataset: str) -> list[str]:
    return [
        path for path in environment_paths if _environment_dataset_name(path) == dataset
    ]


def _load_environment_clip(path: str, max_seconds: float) -> np.ndarray:
    duration = min(audio_duration(Path(path), fallback=max_seconds), max_seconds)
    return _load_audio(path, 0.0, duration)


def _change_pitch_and_speed_environment(
    audio: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, list[str]]:
    """Match Data.py's pitch/speed augmentation for short sound fragments."""
    audio = np.asarray(audio, dtype=np.float32).copy()
    applied: list[str] = []
    if pedalboard is not None and rng.random() < 0.5:
        audio = _pedalboard_effect(
            audio, pedalboard.PitchShift(float(rng.uniform(-10.0, 10.0)))
        )
        applied.append("pitch_shift")
    if rng.random() < 0.5:
        audio = _change_speed(audio, float(np.clip(rng.normal(1.0, 0.3), 0.75, 2.0)))
        applied.append("speed_change")
    return audio.astype(np.float32), applied


def _insert_sound_fragment(
    base: np.ndarray,
    fragment: np.ndarray,
    start_idx: int,
    rng: np.random.Generator,
    volume: float,
    attenuate_base: bool = True,
    fade: bool = True,
) -> tuple[np.ndarray, int]:
    """Overlay a fragment using the placement and fade rules from Data.py."""
    fragment = np.asarray(fragment, dtype=np.float32).copy()
    if len(fragment) == 0:
        return base, 0
    if fade:
        fade_len = min(len(fragment) // 2, int(SR * rng.uniform(0.01, 0.5)))
        if fade_len > 0 and start_idx > 0:
            fragment[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
        if fade_len > 0 and start_idx + len(fragment) < len(base):
            fragment[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)
    fragment *= float(volume)
    visible_start = max(0, int(start_idx))
    visible_end = min(len(base), int(start_idx) + len(fragment))
    if visible_end <= visible_start:
        return base, 0
    fragment_start = max(0, -int(start_idx))
    fragment_end = fragment_start + (visible_end - visible_start)
    if attenuate_base:
        base[visible_start:visible_end] *= float(rng.uniform(0.01, 0.95))
    base[visible_start:visible_end] += fragment[fragment_start:fragment_end]
    return base, visible_end - visible_start


def _add_short_irmas_fragment(
    base: np.ndarray, paths: list[str], rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    """Add an IRMAS fragment as in Data.py's short-music branch."""
    path = paths[int(rng.integers(len(paths)))]
    fragment = _load_environment_clip(path, OMINE_SHORT_FRAGMENT_SECONDS)
    fragment, effects = _change_pitch_and_speed_environment(fragment, rng)
    fragment = fragment[: int(OMINE_SHORT_FRAGMENT_SECONDS * SR)]
    if len(fragment) == 0:
        return base, ""
    low = -(len(fragment) // 2)
    high = len(base) - (len(fragment) // 2)
    start_idx = int(rng.integers(low, max(low + 1, high + 1)))
    base, visible = _insert_sound_fragment(
        base,
        fragment,
        start_idx,
        rng,
        volume=float(rng.uniform(0.2, 1.0)),
        attenuate_base=True,
        fade=True,
    )
    if visible == 0:
        return base, ""
    suffix = ":" + ":".join(effects) if effects else ""
    return base, f"IRMAS_short{suffix}"


def _add_full_irmas_music(
    base: np.ndarray, paths: list[str], rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    """Add IRMAS music using Data.py's full-music branch."""
    path = paths[int(rng.integers(len(paths)))]
    music = _load_environment_clip(path, 20.0)
    if len(music) == 0:
        return base, ""
    music *= float(rng.uniform(0.7, 1.0))
    if len(music) > len(base):
        start = int(rng.integers(0, len(music) - len(base) + 1))
        music = music[start : start + len(base)]
        base += music
    else:
        start_idx = int(rng.integers(0, max(1, len(base) - len(music) + 1)))
        base[start_idx : start_idx + len(music)] += music
    return base, "IRMAS_full"


def _add_short_esc_fragment(
    base: np.ndarray,
    paths: list[str],
    start_idx: int,
    margin: int,
    rng: np.random.Generator,
    volume: float = 1.0,
) -> tuple[np.ndarray, str]:
    """Add an ESC-50 fragment to a long non-laughter region."""
    path = paths[int(rng.integers(len(paths)))]
    fragment = _load_environment_clip(path, max(3.0, margin / SR))
    fragment, effects = _change_pitch_and_speed_environment(fragment, rng)
    fragment = fragment[: max(1, int(margin))]
    if len(fragment) == 0:
        return base, ""
    base, visible = _insert_sound_fragment(
        base,
        fragment,
        start_idx,
        rng,
        volume=volume,
        attenuate_base=True,
        fade=True,
    )
    if visible == 0:
        return base, ""
    suffix = ":" + ":".join(effects) if effects else ""
    return base, f"ESC-50_short{suffix}"


def _add_sound_to_no_laughter_part(
    base: np.ndarray,
    labels: np.ndarray,
    esc_paths: list[str],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Match Data.py's 5-second silent-region ESC-50 augmentation."""
    if not esc_paths:
        return base, []
    labels = np.asarray(labels)
    min_gap = int(OMINE_MIN_NO_LAUGHTER_SECONDS * SR)
    applied: list[str] = []
    start_idx = None
    for index, value in enumerate(labels.tolist() + [1]):
        if value == 0 and start_idx is None:
            start_idx = index
            continue
        if start_idx is None:
            continue
        end_idx = index
        if (
            end_idx - start_idx > min_gap
            and rng.random() < OMINE_NO_LAUGHTER_SOUND_PROB
        ):
            margin = int(rng.integers(min_gap, end_idx - start_idx + 1))
            max_start = end_idx - margin
            insertion = int(rng.integers(start_idx, max_start + 1))
            base, effect = _add_short_esc_fragment(
                base, esc_paths, insertion, margin, rng, volume=1.0
            )
            if effect:
                applied.append(effect)
        start_idx = None
    return base, applied


def _amplify_quiet_sections(audio: np.ndarray) -> np.ndarray:
    """Approximate Data.py's custom_amplituder_small_portion operation."""
    audio = np.asarray(audio, dtype=np.float32).copy()
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 0.0:
        return audio
    threshold = peak * (10.0 ** (-35.0 / 20.0))
    quiet = np.abs(audio) < threshold
    starts = np.flatnonzero(quiet & ~np.r_[False, quiet[:-1]])
    ends = np.flatnonzero(quiet & ~np.r_[quiet[1:], False]) + 1
    min_silence = int(0.270 * SR)
    for start, end in zip(starts.tolist(), ends.tolist()):
        if end - start < min_silence:
            continue
        fade_len = min(int(0.15 * SR), (end - start) // 2)
        if fade_len <= 0:
            audio[start:end] *= 5.0
            continue
        audio[start : start + fade_len] *= np.linspace(1.0, 5.0, fade_len)
        if start + fade_len < end - fade_len:
            audio[start + fade_len : end - fade_len] *= 5.0
        audio[end - fade_len : end] *= np.linspace(5.0, 1.0, fade_len)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return (audio / peak).astype(np.float32) if peak > 0.0 else audio


def augment_base_audio(
    audio: np.ndarray,
    rng: np.random.Generator,
    environment_paths: list[str],
    stage: str,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Apply the Omine/Data.py base-audio procedure around laughter insertion.

    The base recording is still LJSpeech in this project. IRMAS is used as the
    music pool and ESC-50 is used for fragments added to long non-laughter
    regions, following the source implementation's placement and probabilities.
    """
    audio = np.asarray(audio, dtype=np.float32).copy()
    applied: list[str] = []
    irmas_paths = _environment_paths(environment_paths, "IRMAS")
    # The reference code uses IRMAS/voi for the short-fragment branch and
    # separate IRMAS testing recordings for the full-music branch. This
    # project currently has only IRMAS-TrainingData, so all IRMAS files are
    # the fallback for the full branch.
    irmas_short_paths = [
        path for path in irmas_paths if Path(path).parent.name.lower() == "voi"
    ]
    if not irmas_short_paths:
        irmas_short_paths = irmas_paths
    esc_paths = _environment_paths(environment_paths, "ESC-50")

    if stage == "before":
        if irmas_paths and rng.random() < OMINE_PRE_LAUGHTER_MUSIC_PROB:
            if rng.random() < OMINE_SHORT_MUSIC_PROB:
                audio, effect = _add_short_irmas_fragment(audio, irmas_short_paths, rng)
            else:
                audio, effect = _add_full_irmas_music(audio, irmas_paths, rng)
            if effect:
                applied.append(effect + ":before")
        return audio.astype(np.float32), applied

    if stage != "after":
        raise ValueError(f"Unknown base augmentation stage: {stage}")

    if labels is not None and esc_paths:
        audio, effects = _add_sound_to_no_laughter_part(audio, labels, esc_paths, rng)
        applied.extend(effect + ":after" for effect in effects)

    # Omine/Data.py applies these effects after laughter synthesis.
    audio -= float(audio.mean()) if len(audio) else 0.0
    if rng.random() < 0.02:
        audio = np.round(audio, 2)
        applied.append("quantization:after")
    if rng.random() < 0.12 and pedalboard is not None:
        audio = _pedalboard_effect(
            audio,
            pedalboard.Reverb(
                room_size=float(rng.random()),
                damping=float(rng.uniform(0.1, 1.0)),
                wet_level=float(rng.uniform(0.0, 0.5)),
                dry_level=1.0,
                width=1.0,
                freeze_mode=0.0,
            ),
        )
        applied.append("reverb:after")
    if rng.random() < 0.15 and pedalboard is not None:
        audio = _pedalboard_effect(
            audio,
            pedalboard.Compressor(
                threshold_db=-30.0,
                ratio=float(rng.uniform(1.0, 10.0)),
                attack_ms=1.0,
                release_ms=100.0,
            ),
        )
        applied.append("compression:after")
    if rng.random() < 0.08:
        audio = _low_pass_filter(audio, float(rng.uniform(2000.0, 3000.0)), rng)
        audio *= 1.2
        applied.append("low_pass:after")
    return _amplify_quiet_sections(audio), applied


def _merge_synthetic_laughter_events(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge inserted events across gaps under 0.2 seconds and enforce 0.3 s."""
    ordered = sorted(events, key=lambda event: (event["start_sec"], event["end_sec"]))
    clusters: list[dict[str, Any]] = []
    for event in ordered:
        member = {
            key: value
            for key, value in event.items()
            if key not in {"start_sec", "end_sec"}
        }
        if not clusters:
            clusters.append(
                {
                    "start_sec": float(event["start_sec"]),
                    "end_sec": float(event["end_sec"]),
                    "members": [member],
                }
            )
            continue
        gap = float(event["start_sec"]) - clusters[-1]["end_sec"]
        if gap <= 0.0 or (
            gap < SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS
            and not math.isclose(
                gap, SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS, abs_tol=1e-9
            )
        ):
            clusters[-1]["end_sec"] = max(
                clusters[-1]["end_sec"], float(event["end_sec"])
            )
            clusters[-1]["members"].append(member)
        else:
            clusters.append(
                {
                    "start_sec": float(event["start_sec"]),
                    "end_sec": float(event["end_sec"]),
                    "members": [member],
                }
            )
    return [
        {
            "start_sec": cluster["start_sec"],
            "end_sec": cluster["end_sec"],
            "duration_sec": cluster["end_sec"] - cluster["start_sec"],
            "merged_episode_count": len(cluster["members"]),
            "members": cluster["members"],
        }
        for cluster in clusters
        if (
            cluster["end_sec"] - cluster["start_sec"]
            >= MIN_SYNTHETIC_EPISODE_SECONDS
            or math.isclose(
                cluster["end_sec"] - cluster["start_sec"],
                MIN_SYNTHETIC_EPISODE_SECONDS,
                abs_tol=1e-9,
            )
        )
    ]


class SyntheticSampler:
    """Generate one synthetic 7-second example from the new-data training pools."""

    def __init__(self, pool: dict[str, Any], seed: int = SEED):
        self.pool = pool
        self.rng = np.random.default_rng(seed)
        self.environment_paths = list(pool.get("environment_sources", []))

    def _choose_laughter(
        self, apply_augmentation: bool = True
    ) -> tuple[np.ndarray, dict[str, Any]]:
        sources = self.pool["laughter_sources"]
        min_samples = int(MIN_SYNTHETIC_EPISODE_SECONDS * SR)
        for source_index in self.rng.permutation(len(sources)):
            source = sources[int(source_index)]
            intervals = source["intervals"]
            for interval_index in self.rng.permutation(len(intervals)):
                interval = intervals[int(interval_index)]
                audio = load_interval_audio(
                    source["audio_path"], interval["start_sec"], interval["end_sec"]
                )
                # Merge sub-0.2-second gaps and advance to the next active
                # episode when a candidate does not survive the 0.3 s filter.
                audio = extract_first_laughter_episode(audio)
                if len(audio) < min_samples:
                    continue
                audio = trim_silence(audio, top_db=40)
                if len(audio) < min_samples:
                    continue
                augmentation = []
                if apply_augmentation:
                    audio, augmentation = augment_laughter_clip(audio, self.rng)
                # Speed changes may shorten an episode below the requirement.
                if len(audio) < min_samples:
                    continue
                return audio.astype(np.float32, copy=False), {
                    "source_id": source["source_id"],
                    "interval": interval,
                    "augmentation": augmentation,
                }
        return np.zeros(0, dtype=np.float32), {
            "source_id": None,
            "interval": None,
            "augmentation": [],
        }

    def _insert_laughter(
        self,
        waveform: np.ndarray,
        laugh: np.ndarray,
        info: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> bool:
        """Insert an episode only if at least 0.3 seconds remain in the window."""
        min_samples = int(MIN_SYNTHETIC_EPISODE_SECONDS * SR)
        if len(laugh) < min_samples:
            return False
        if len(laugh) > WINDOW_SAMPLES:
            offset = int(self.rng.integers(0, len(laugh) - WINDOW_SAMPLES + 1))
            laugh = laugh[offset : offset + WINDOW_SAMPLES]

        margin = len(laugh) // 3
        lower = max(-margin, min_samples - len(laugh))
        upper = min(
            WINDOW_SAMPLES - min(SR, len(laugh)),
            WINDOW_SAMPLES - min_samples,
        )
        if upper < lower:
            return False
        start = int(self.rng.integers(lower, upper + 1))
        visible_start = max(0, start)
        visible_end = min(WINDOW_SAMPLES, start + len(laugh))
        if visible_end - visible_start < min_samples:
            return False

        laugh_start = max(0, -start)
        laugh_end = laugh_start + (visible_end - visible_start)
        waveform[visible_start:visible_end] *= float(self.rng.uniform(0.01, 0.95))
        waveform[visible_start:visible_end] += laugh[laugh_start:laugh_end]
        events.append(
            {
                "start_sec": visible_start / SR,
                "end_sec": visible_end / SR,
                **info,
            }
        )
        return True

    def _make_crowd_laughter(self) -> tuple[np.ndarray, dict[str, Any]]:
        crowd = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        count = int(self.rng.integers(5, 31))
        used = 0
        for _ in range(count):
            laugh, _ = self._choose_laughter(apply_augmentation=False)
            if len(laugh) < int(MIN_SYNTHETIC_EPISODE_SECONDS * SR):
                continue
            laugh, effects = augment_laughter_clip(laugh, self.rng)
            if pedalboard is not None:
                laugh = _pedalboard_effect(
                    laugh,
                    pedalboard.Compressor(
                        threshold_db=-30.0,
                        ratio=float(self.rng.uniform(1.0, 7.0)),
                        attack_ms=1.0,
                        release_ms=100.0,
                    ),
                )
                effects.append("crowd_compression")
            laugh = _low_pass_filter(
                laugh, float(self.rng.uniform(2000.0, 8000.0)), self.rng
            )
            effects.append("crowd_low_pass")
            start = max(0, int(self.rng.normal(SR, SR / 5.0)))
            end = min(len(crowd), start + len(laugh))
            if end > start:
                crowd[start:end] += laugh[: end - start]
                used += 1
        crowd = trim_silence(crowd, top_db=40)
        if len(crowd) > int(6.0 * SR):
            crowd = crowd[: int(self.rng.uniform(3.0, 6.0) * SR)]
        return crowd, {"crowd": True, "requested_samples": count, "used_samples": used}

    def sample(
        self, positive: bool = True
    ) -> tuple[np.ndarray, list[int], dict[str, Any]]:
        if not self.pool["base_windows"]:
            raise RuntimeError(
                "The synthetic base pool is empty. Add new synthesis backgrounds/ before sampling."
            )
        if positive and not self.pool["laughter_sources"]:
            raise RuntimeError(
                "The synthetic laughter pool is empty. Add new synthesis laughter/ before sampling."
            )
        base = self.pool["base_windows"][
            int(self.rng.integers(len(self.pool["base_windows"])))
        ]
        waveform = load_window_audio(base["audio_path"], base["start_sec"])
        waveform, base_effects_before = augment_base_audio(
            waveform, self.rng, self.environment_paths, stage="before"
        )
        labels = np.zeros(WINDOW_SAMPLES, dtype=np.int8)
        metadata: dict[str, Any] = {
            "base_window_id": base["window_id"],
            "laughter": [],
            "base_augmentation_before": base_effects_before,
            "base_augmentation_after": [],
            "num_laughter_episodes_requested": 0,
        }
        if positive:
            # A positive file must contain at least one real inserted laughter
            # episode. Every visible insertion is at least 0.3 seconds long.
            count = int(self.rng.integers(1, 5))
            metadata["num_laughter_episodes_requested"] = count
            inserted_events: list[dict[str, Any]] = []
            for _ in range(count):
                if self.rng.random() < 0.05:
                    laugh, info = self._make_crowd_laughter()
                else:
                    laugh, info = self._choose_laughter()
                if len(laugh) >= int(MIN_SYNTHETIC_EPISODE_SECONDS * SR):
                    self._insert_laughter(waveform, laugh, info, inserted_events)

            # Retry until at least one valid clip is inserted; do not emit a
            # positive-labelled sample with no laughter.
            for _ in range(20):
                if inserted_events:
                    break
                laugh, info = self._choose_laughter()
                self._insert_laughter(waveform, laugh, info, inserted_events)
            if not inserted_events:
                raise RuntimeError(
                    "Could not create a valid >=0.3-second laughter episode for a positive synthetic sample."
                )

            metadata["laughter_merge_gap_seconds_strictly_less_than"] = (
                SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS
            )
            metadata["minimum_laughter_episode_seconds"] = (
                MIN_SYNTHETIC_EPISODE_SECONDS
            )
            metadata["laughter"] = _merge_synthetic_laughter_events(inserted_events)
            if not metadata["laughter"]:
                raise RuntimeError(
                    "Laughter cleanup removed every episode from a positive synthetic sample."
                )
            # Rebuild the mask from merged events so the filled <0.2-second
            # gaps in each continuous laughter segment are labelled positive.
            for episode in metadata["laughter"]:
                start_idx = max(0, min(WINDOW_SAMPLES, round(episode["start_sec"] * SR)))
                end_idx = max(0, min(WINDOW_SAMPLES, round(episode["end_sec"] * SR)))
                if end_idx - start_idx < int(MIN_SYNTHETIC_EPISODE_SECONDS * SR):
                    raise RuntimeError("A synthetic laughter label is shorter than 0.3 seconds.")
                labels[start_idx:end_idx] = 1
        waveform, base_effects_after = augment_base_audio(
            waveform, self.rng, self.environment_paths, stage="after", labels=labels
        )
        metadata["base_augmentation_after"] = base_effects_after
        peak = np.max(np.abs(waveform))
        if peak > 1.0:
            waveform = waveform / peak
        frame_indices = np.linspace(0, WINDOW_SAMPLES - 1, MODEL_FRAMES, dtype=int)
        return (
            waveform.astype(np.float32),
            labels[frame_indices].astype(int).tolist(),
            metadata,
        )


def save_synthetic_dataset(
    pool: dict[str, Any],
    output_dir: str | Path,
    num_positive: int = 0,
    num_negative: int = 0,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate and save synthetic WAV files, frame labels, and a manifest.

    Audio is written at 16 kHz as 7-second mono WAV. Each label JSON contains
    the 349 frame labels, frame times, and the insertion metadata used to create
    the waveform. Positive samples require a separate laughter pool; LJSpeech
    supplies only the clean background audio.
    """
    num_positive = int(num_positive)
    num_negative = int(num_negative)
    if num_positive < 0 or num_negative < 0:
        raise ValueError("num_positive and num_negative must be non-negative")
    if num_positive and not pool["laughter_sources"]:
        raise RuntimeError(
            "Cannot save positive synthetic examples: the laughter pool is empty. "
            "Add clips under the configured new synthesis laughter directory."
        )
    if not pool["base_windows"] and (num_positive or num_negative):
        raise RuntimeError(
            "Cannot save synthetic examples: the LJSpeech/background pool is empty."
        )

    output_dir = Path(output_dir).resolve()
    audio_dir = output_dir / "audio"
    label_dir = output_dir / "labels"
    audio_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "synthetic_manifest.jsonl"
    sampler = SyntheticSampler(pool, seed=seed)
    rows = []
    frame_indices = np.linspace(0, WINDOW_SAMPLES - 1, MODEL_FRAMES, dtype=int)
    frame_times = (frame_indices / SR).astype(float).tolist()

    sample_specs = [("positive", True, num_positive), ("negative", False, num_negative)]
    for label_type, positive, count in sample_specs:
        for index in range(count):
            waveform, labels, metadata = sampler.sample(positive=positive)
            stem = f"synthetic_{label_type}_{index:06d}"
            audio_path = audio_dir / f"{stem}.wav"
            label_path = label_dir / f"{stem}.json"
            sf.write(str(audio_path), waveform, SR, subtype="FLOAT")
            label_payload = {
                "audio_path": str(audio_path),
                "sample_rate": SR,
                "duration_sec": WINDOW_SECONDS,
                "num_samples": WINDOW_SAMPLES,
                "num_frames": MODEL_FRAMES,
                "frame_times_sec": frame_times,
                "labels": labels,
                "label_type": label_type,
                "metadata": metadata,
            }
            write_json(label_path, label_payload)
            rows.append(
                {
                    "sample_id": stem,
                    "dataset": NEW_SYNTHESIS_DATASET,
                    "split": "train",
                    "label_type": label_type,
                    "audio_path": str(audio_path),
                    "label_path": str(label_path),
                    "sample_rate": SR,
                    "duration_sec": WINDOW_SECONDS,
                    "num_samples": WINDOW_SAMPLES,
                    "num_frames": MODEL_FRAMES,
                    "positive_frames": int(sum(labels)),
                    "num_laughter_episodes": len(metadata.get("laughter", [])),
                    "metadata": metadata,
                }
            )
    write_jsonl(manifest_path, rows)
    return {
        "output_dir": str(output_dir),
        "audio_dir": str(audio_dir),
        "label_dir": str(label_dir),
        "manifest_path": str(manifest_path),
        "num_positive": num_positive,
        "num_negative": num_negative,
        "total": len(rows),
    }


def summarize(
    sources: list[Source],
    windows: list[Window],
    pools: dict[str, Any],
    synthetic_sources: list[Source],
    duration_report: dict[str, Any],
) -> dict[str, Any]:
    source_summary: dict[str, Any] = {}
    for dataset in sorted({source.dataset for source in sources}):
        subset = [source for source in sources if source.dataset == dataset]
        source_summary[dataset] = {
            "sources": len(subset),
            "positive_sources": sum(bool(source.intervals) for source in subset),
            "negative_sources": sum(not source.intervals for source in subset),
            "intervals": sum(len(source.intervals) for source in subset),
            "splits": pd.Series([source.split for source in subset])
            .value_counts()
            .to_dict(),
        }
    window_summary = {
        "total": len(windows),
        "by_dataset": pd.Series([window.dataset for window in windows])
        .value_counts()
        .to_dict(),
        "by_split": pd.Series([window.split for window in windows])
        .value_counts()
        .to_dict(),
        "by_type": pd.Series([window.window_type for window in windows])
        .value_counts()
        .to_dict(),
    }
    synthetic_summary = {
        "sources": len(synthetic_sources),
        "background_sources": sum(not source.intervals for source in synthetic_sources),
        "laughter_sources": sum(bool(source.intervals) for source in synthetic_sources),
        "base_windows": pools["num_base_windows"],
        "laughter_pool_sources": pools["num_laughter_sources"],
        "environment_sources": len(pools.get("environment_sources", [])),
        "environment_datasets": pools.get("environment_summary", {}),
        "dataset": NEW_SYNTHESIS_DATASET,
        "backgrounds_available": bool(pools["num_base_windows"]),
        "laughter_available": bool(pools["num_laughter_sources"]),
        "ready_for_positive_synthesis": bool(
            pools["num_base_windows"] and pools["num_laughter_sources"]
        ),
    }
    return {
        "source_summary": source_summary,
        "window_summary": window_summary,
        "synthetic_pool_summary": synthetic_summary,
        "label_duration_summary": {
            "sources": duration_report["sources"],
            "valid_sources": duration_report["valid_sources"],
            "invalid_sources": duration_report["invalid_sources"],
            "mismatch_count": duration_report["mismatch_count"],
            "mismatch_count_by_dataset": duration_report["mismatch_count_by_dataset"],
            "excluded_sources": duration_report.get("exclusion", {}).get(
                "excluded_sources", 0
            ),
            "excluded_by_dataset": duration_report.get("exclusion", {}).get(
                "excluded_by_dataset", {}
            ),
            "tolerance_sec": duration_report["tolerance_sec"],
            "by_dataset": duration_report["by_dataset"],
        },
        "experiment_datasets": {
            "training": ["AMI", "AudioSet-Gillick"],
            "validation": ["AMI", "AudioSet-Gillick"],
            "test": ["AMI", "AudioSet-Gillick", "YouSmile"],
            "synthetic_training_source": NEW_SYNTHESIS_DATASET,
        },
    }


def prepare_all(
    root: str | Path,
    output_dir: str | Path | None = None,
    fold_id: int = 0,
    new_synthesis_root: str | Path | None = None,
    new_synthesis_laughter_root: str | Path | None = None,
    environment_root: str | Path | None = None,
    strict_label_duration: bool = False,
) -> dict[str, Any]:
    root = Path(root).resolve()
    output = Path(output_dir) if output_dir else root / "artifacts" / "data_preparation"
    output.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    sources = (
        load_ami_sources(root)
        + load_audioset_sources(root)
        + load_yousmile_sources(root)
    )
    duration_report = validate_label_durations(sources)
    if strict_label_duration and duration_report["invalid_sources"]:
        raise ValueError(
            f"{duration_report['invalid_sources']} source labels exceed their audio duration; "
            "inspect label_duration_report.json"
        )
    sources, exclusion_report = exclude_invalid_sources(sources, duration_report)
    duration_report["exclusion"] = exclusion_report
    sources, label_cleaning_report = clean_real_laughter_sources(sources)
    sources = assign_splits(sources, fold_id=fold_id, seed=SEED)
    windows = build_real_windows(sources)

    if new_synthesis_root is None:
        candidates = [
            root / "LJSpeech-1.1",
            root / "Environment_and_Laughter_Data",
            root / "NewSynthesisData",
            root / "new_synthesis_data",
        ]
        new_synthesis_root = next(
            (candidate for candidate in candidates if candidate.exists()), None
        )
    if new_synthesis_laughter_root is None:
        candidates = [
            root / "Environment_and_Laughter_Data" / "laughter",
            root / "NewSynthesisData" / "laughter",
        ]
        new_synthesis_laughter_root = next(
            (candidate for candidate in candidates if candidate.exists()), None
        )
    if environment_root is None:
        candidates = [
            root / "Environment_and_Laughter_Data" / "environment noise",
            root / "NewSynthesisData" / "environment noise",
        ]
        environment_root = next(
            (candidate for candidate in candidates if candidate.exists()), None
        )
    environment_paths, environment_summary = load_environment_audio_paths(
        environment_root
    )
    synthetic_sources = load_new_synthesis_sources(
        new_synthesis_root,
        laughter_root=new_synthesis_laughter_root,
    )
    pools = build_synthetic_pools(
        synthetic_sources, environment_paths=environment_paths
    )
    pools["environment_summary"] = environment_summary

    write_jsonl(
        output / "source_manifest.jsonl", (asdict(source) for source in sources)
    )
    write_jsonl(
        output / "real_window_manifest.jsonl", (asdict(window) for window in windows)
    )
    for split in ("train", "validation", "test"):
        write_jsonl(
            output / f"source_manifest_{split}.jsonl",
            (asdict(source) for source in sources if source.split == split),
        )
        write_jsonl(
            output / f"real_window_manifest_{split}.jsonl",
            (asdict(window) for window in windows if window.split == split),
        )
    write_jsonl(
        output / "synthetic_source_manifest.jsonl",
        (asdict(source) for source in synthetic_sources),
    )
    write_jsonl(
        output / "synthetic_base_window_manifest.jsonl",
        pools["base_windows"],
    )
    write_json(output / "synthetic_pool_manifest.json", pools)
    write_json(output / "label_duration_report.json", duration_report)
    write_json(output / "laughter_label_cleaning_report.json", label_cleaning_report)
    summary = summarize(sources, windows, pools, synthetic_sources, duration_report)
    summary["label_cleaning"] = label_cleaning_report
    summary["config"] = {
        "root": str(root),
        "output_dir": str(output),
        "sample_rate": SR,
        "window_seconds": WINDOW_SECONDS,
        "window_samples": WINDOW_SAMPLES,
        "model_frames": MODEL_FRAMES,
        "real_laughter_merge_gap_seconds_strictly_less_than": (
            MAX_REAL_LAUGHTER_GAP_SECONDS
        ),
        "minimum_real_laughter_interval_seconds": MIN_REAL_LAUGHTER_SECONDS,
        "synthetic_laughter_merge_gap_seconds_strictly_less_than": (
            SYNTHETIC_LAUGHTER_MERGE_GAP_SECONDS
        ),
        "minimum_synthetic_laughter_episode_seconds": (
            MIN_SYNTHETIC_EPISODE_SECONDS
        ),
        "ami_fold_id": fold_id,
        "seed": SEED,
        "new_synthesis_root": str(new_synthesis_root) if new_synthesis_root else None,
        "new_synthesis_laughter_root": (
            str(new_synthesis_laughter_root) if new_synthesis_laughter_root else None
        ),
        "environment_root": str(environment_root) if environment_root else None,
        "strict_label_duration": strict_label_duration,
    }
    write_json(output / "summary.json", summary)
    return {
        "sources": sources,
        "windows": windows,
        "synthetic_sources": synthetic_sources,
        "synthetic_pools": pools,
        "label_duration_report": duration_report,
        "label_cleaning_report": label_cleaning_report,
        "summary": summary,
        "output_dir": output,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    result = prepare_all(project_root)
    print(json.dumps(result["summary"], indent=2, default=_jsonable))
