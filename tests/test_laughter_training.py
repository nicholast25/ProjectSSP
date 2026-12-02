import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import (
    TrainingArguments,
    Wav2Vec2Config,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
)

from src.laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset
from src.train import LaughterTrainer


class LaughterTrainingTest(unittest.TestCase):
    def test_trainer_step_with_real_and_synthetic_windows(self):
        config = Wav2Vec2Config(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            conv_dim=(4,) * 7,
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
            feat_extract_norm="layer",
            mask_time_prob=0.0,
        )
        model = Wav2Vec2ForAudioFrameClassification(config)
        collate = LaughterDataCollator(Wav2Vec2FeatureExtractor(), config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
                    "label_intervals": [{"start_sec": 0.01, "end_sec": 0.02}],
                },
                {
                    "split": "train",
                    "audio_path": "D:/previous_export/audio/synthetic.wav",
                    "metadata": {"laughter": [{"start_sec": 6.97, "end_sec": 6.98}]},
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
            )
            batch = collate([dataset[0], dataset[1]])
            self.assertEqual(tuple(batch["labels"].shape), (2, 349))
            self.assertEqual(batch["attention_mask"][0].sum().item(), 1600)
            self.assertEqual(
                batch["labels"][0, :5].tolist(), [1, 0, 0, 0, IGNORE_INDEX]
            )
            self.assertEqual(batch["labels"][1, -1].item(), 1)

            loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
            valid = batch["labels"] != IGNORE_INDEX
            expected = torch.nn.functional.cross_entropy(
                outputs.logits[valid], batch["labels"][valid]
            )
            torch.testing.assert_close(loss, expected)
            self.assertEqual(trainer.train().global_step, 1)
            self.assertTrue(np.isfinite(trainer.evaluate()["eval_loss"]))
