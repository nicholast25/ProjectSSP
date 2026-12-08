import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import (
    EvalPrediction,
    TrainingArguments,
    Wav2Vec2Config,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
)

from laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset
from train import LaughterTrainer, load_laughter_model, window_detection_metrics


class LaughterTrainingTest(unittest.TestCase):
    def test_trainer_step_with_real_and_synthetic_windows(self):
        config = Wav2Vec2Config(
            num_labels=1,
            hidden_size=8,
            num_hidden_layers=2,
            layerdrop=0.0,
            num_attention_heads=2,
            intermediate_size=16,
            conv_dim=(4,) * 7,
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
            feat_extract_norm="layer",
            mask_time_prob=0.0,
        )
        source_model = Wav2Vec2ForAudioFrameClassification(config)
        torch.nn.init.constant_(source_model.classifier.bias, 0.75)
        collate = LaughterDataCollator(Wav2Vec2FeatureExtractor(), config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            save_file(
                {
                    f"audio_model.{name}": tensor
                    for name, tensor in source_model.state_dict().items()
                },
                checkpoint,
            )
            model = load_laughter_model(checkpoint, config, train_last_n_layers=1)
            expected_trainable = set(model.wav2vec2.encoder.layers[-1].parameters())
            expected_trainable.update(model.classifier.parameters())
            self.assertEqual(
                {param for param in model.parameters() if param.requires_grad},
                expected_trainable,
            )
            torch.testing.assert_close(
                model.classifier.weight, source_model.classifier.weight
            )
            torch.testing.assert_close(
                model.classifier.bias, source_model.classifier.bias
            )
            (root / "audio").mkdir()
            # The real window starts one second into a 1.1-second recording.
            sf.write(root / "real.wav", np.zeros(17_600, dtype=np.float32), 16_000)
            sf.write(
                root / "audio" / "synthetic.wav",
                np.zeros(112_000, dtype=np.float32),
                16_000,
            )
            manifest = root / "train.jsonl"
            rows = [
                {
                    "split": "train",
                    "audio_path": "real.wav",
                    "start_sec": 1.0,
                    "label_intervals": [{"start_sec": 0.0, "end_sec": 0.01}],
                },
                {
                    "split": "train",
                    "audio_path": "D:/previous_export/audio/synthetic.wav",
                    "metadata": {"laughter": [{"start_sec": 6.99, "end_sec": 7.0}]},
                },
            ]
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            dataset = WindowDataset(manifest, "train")
            with self.assertRaisesRegex(ValueError, "validation"):
                WindowDataset(manifest, "validation")

            trainer = LaughterTrainer(
                model=model,
                args=TrainingArguments(
                    output_dir=str(root / "run"),
                    per_device_train_batch_size=2,
                    remove_unused_columns=False,
                    max_steps=1,
                    use_cpu=True,
                    save_strategy="no",
                    report_to=[],
                    disable_tqdm=True,
                ),
                data_collator=collate,
                train_dataset=dataset,
                eval_dataset=dataset,
                compute_metrics=window_detection_metrics,
            )
            batch = collate([dataset[0], dataset[1]])
            self.assertEqual(tuple(batch["labels"].shape), (2, 349))
            self.assertEqual(batch["attention_mask"][0].sum().item(), 1600)
            self.assertEqual(
                batch["labels"][0, :5].tolist(), [1, 0, 0, 0, IGNORE_INDEX]
            )
            self.assertEqual(batch["labels"][1, -1].item(), 1)

            model.train()
            features = model.wav2vec2.feature_extractor(batch["input_values"])
            self.assertFalse(features.requires_grad)
            loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
            valid = batch["labels"] != IGNORE_INDEX
            logits = outputs.logits.squeeze(-1)
            self.assertEqual(tuple(outputs.logits.shape), (2, 349, 1))
            expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[valid], batch["labels"][valid].float()
            )
            dice_scores = []
            for row_logits, row_labels, row_mask in zip(
                logits, batch["labels"], valid, strict=True
            ):
                probs = row_logits[row_mask].sigmoid()
                targets = row_labels[row_mask].float()
                dice_scores.append(
                    2
                    * probs[targets.bool()].sum()
                    / (probs.sum() + targets.sum() + 1e-5)
                )
            expected = expected_bce + (1 - torch.stack(dice_scores).mean())
            torch.testing.assert_close(loss, expected)
            self.assertEqual(trainer.train().global_step, 1)
            for name, weights in source_model.state_dict().items():
                if name.startswith(("wav2vec2.encoder.layers.1.", "classifier.")):
                    continue
                torch.testing.assert_close(model.state_dict()[name], weights)
            metrics = trainer.evaluate()
            self.assertTrue(np.isfinite(metrics["eval_loss"]))
            self.assertTrue(0 <= metrics["eval_f1"] <= 1)


def test_window_detection_metrics_exclude_padding() -> None:
    logits = np.array(
        [
            [2] * 11,
            [0] + [2] * 10,
            [2] * 9 + [0, 2],
            [2] * 11,
        ]
    )
    labels = np.zeros(logits.shape, dtype=int)
    labels[0, 5] = IGNORE_INDEX
    labels[1:3, 1] = 1
    prediction = EvalPrediction(
        predictions=logits[..., None],
        label_ids=labels,
    )

    assert window_detection_metrics(prediction) == {
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }


def test_validation_reuses_prepared_batches(tmp_path, monkeypatch) -> None:
    (tmp_path / "audio.wav").touch()
    manifest = tmp_path / "validation.jsonl"
    rows = [
        {
            "split": "validation",
            "audio_path": "audio.wav",
            "start_sec": float(index),
            "label_intervals": [{"start_sec": 0.0, "end_sec": 0.01}] if index == 1 else [],
        }
        for index in range(3)
    ]
    manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    decoded_starts = []

    def load_audio(path: Path, start_sec: float, end_sec: float) -> np.ndarray:
        decoded_starts.append(start_sec)
        return np.arange(1_600, dtype=np.float32)

    monkeypatch.setattr("laughter_data.load_interval_audio", load_audio)
    validation = WindowDataset(manifest, "validation")
    collate = LaughterDataCollator(Wav2Vec2FeatureExtractor(), Wav2Vec2Config())
    expected = [collate([validation[0], validation[1]]), collate([validation[2]])]
    decoded_starts.clear()

    trainer = LaughterTrainer(
        model=torch.nn.Linear(1, 1),
        args=TrainingArguments(
            output_dir=str(tmp_path / "run"),
            per_device_eval_batch_size=2,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            use_cpu=True,
            report_to=[],
        ),
        data_collator=collate,
        eval_dataset=validation,
    )
    first_pass = list(trainer.get_eval_dataloader())
    second_pass = list(trainer.get_eval_dataloader(validation))
    for first, second, original in zip(first_pass, second_pass, expected, strict=True):
        torch.testing.assert_close(first, original, rtol=0, atol=0)
        for name, tensor in first.items():
            assert tensor.device.type == "cpu"
            assert second[name].data_ptr() == tensor.data_ptr()
    assert decoded_starts == [0.0, 1.0, 2.0]
