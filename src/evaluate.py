"""Evaluate a saved laughter segmentation model on held-out audio windows."""

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    TrainingArguments,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
)

if TYPE_CHECKING:
    from peft import PeftModel

if __package__:
    from .laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset
    from .train import (
        MODEL_ID,
        MODEL_REVISION,
        WINDOW_DETECTION_THRESHOLD,
        LaughterTrainer,
        calibrated_window_detection_metrics,
        load_omine_model,
        score_window_detections,
    )
else:
    from laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset
    from train import (
        MODEL_ID,
        MODEL_REVISION,
        WINDOW_DETECTION_THRESHOLD,
        LaughterTrainer,
        calibrated_window_detection_metrics,
        load_omine_model,
        score_window_detections,
    )

def _metrics(expected: np.ndarray, detected: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, detected, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(expected, detected)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _score(labels: np.ndarray, detected: np.ndarray) -> dict[str, object]:
    valid = labels != IGNORE_INDEX
    expected = labels == 1
    return {
        "windows": len(labels),
        "valid_frames": int(valid.sum()),
        "positive_frames": int(expected.sum()),
        "window_level": score_window_detections(labels, detected),
        "frame_level": _metrics(expected[valid], detected[valid]),
    }


def load_evaluation_model(model_dir: Path) -> "Wav2Vec2ForAudioFrameClassification | PeftModel":
    """Restore a complete model or a local adapter on its pinned Omine base."""
    adapter_config = model_dir / "adapter_config.json"
    if not adapter_config.is_file():
        return Wav2Vec2ForAudioFrameClassification.from_pretrained(
            model_dir, local_files_only=True
        )

    metadata = json.loads(adapter_config.read_text(encoding="utf-8"))
    if (metadata.get("base_model_name_or_path"), metadata.get("revision")) != (
        MODEL_ID,
        MODEL_REVISION,
    ):
        raise ValueError("The adapter must use ProjectSSP's pinned Omine checkpoint")
    from peft import PeftModel

    return PeftModel.from_pretrained(load_omine_model(), model_dir, local_files_only=True)


def _evaluate(
    model_dir: Path,
    manifest: Path,
    threshold: float,
    *,
    validation_manifest: Path | None = None,
) -> dict[str, object]:
    dataset = WindowDataset(manifest, "test")
    with manifest.open(encoding="utf-8-sig") as records:
        corpora = np.array(
            [json.loads(line)["dataset"] for line in records if line.strip()]
        )

    model = load_evaluation_model(model_dir)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        model_dir, local_files_only=True
    )
    using_cuda = torch.cuda.is_available()
    trainer = LaughterTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(model_dir),
            per_device_eval_batch_size=5,
            use_cpu=not using_cuda,
            fp16=using_cuda,
            dataloader_drop_last=False,
            remove_unused_columns=False,
            report_to="none",
        ),
        data_collator=LaughterDataCollator(feature_extractor, model.config),
    )
    calibration = {}
    if validation_manifest is not None:
        validation = trainer.predict(WindowDataset(validation_manifest, "validation"))
        metrics = calibrated_window_detection_metrics(validation)
        threshold = metrics["threshold"]
        calibration = {
            "validation_manifest": validation_manifest.as_posix(),
            "validation_window_f1": metrics["f1"],
        }

    prediction = trainer.predict(dataset)
    labels = prediction.label_ids
    logits = prediction.predictions
    if logits.shape != (*labels.shape, 1) or len(labels) != len(corpora):
        raise ValueError(
            "Predictions do not match the manifest windows and frame labels"
        )
    if not np.isfinite(logits).all():
        raise ValueError("Model returned non-finite laughter scores")

    detected = expit(logits.squeeze(-1)) >= threshold
    results = {"overall": _score(labels, detected)}
    for name in sorted(set(corpora)):
        rows = corpora == name
        results[name] = _score(labels[rows], detected[rows])
    return {
        "model_dir": model_dir.as_posix(),
        "test_manifest": manifest.as_posix(),
        "laughter_probability_threshold": threshold,
        **calibration,
        "trainer_metrics": prediction.metrics,
        "results": results,
    }


def main() -> None:
    """Write a JSON report with overall and per-corpus test metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_dir", type=Path, required=True, help="Saved run directory"
    )
    parser.add_argument("--test_manifest", type=Path, required=True)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument(
        "--threshold",
        type=float,
        help="Override the saved validation cutoff (0.7 if none is saved)",
    )
    calibration.add_argument(
        "--validation_manifest",
        type=Path,
        help="Select a cutoff by validation window F1 before scoring the test set",
    )
    parser.add_argument(
        "--output", type=Path, help="Defaults to MODEL_DIR/test_results.json"
    )
    args = parser.parse_args()
    threshold = args.threshold
    if threshold is None:
        metrics_path = args.model_dir / "eval_results.json"
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.is_file() and args.validation_manifest is None
            else {}
        )
        threshold = metrics.get("eval_threshold", WINDOW_DETECTION_THRESHOLD)
    if not 0 <= threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    report_path = args.output or args.model_dir / "test_results.json"
    if report_path.exists():
        parser.error(
            f"Report already exists: {report_path}. Choose another --output path."
        )

    report = _evaluate(
        args.model_dir,
        args.test_manifest,
        threshold,
        validation_manifest=args.validation_manifest,
    )
    report_text = json.dumps(report, indent=2) + "\n"
    with report_path.open("x", encoding="utf-8") as output:
        output.write(report_text)
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
