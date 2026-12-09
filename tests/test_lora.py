import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    EvalPrediction,
    Wav2Vec2Config,
    Wav2Vec2ForAudioFrameClassification,
)

import evaluate
import train


def test_calibration_maximizes_window_f1_and_excludes_padding() -> None:
    probabilities = np.array([[0.85] * 10, [0.74] * 10, [0.99] * 10])
    logits = np.log(probabilities / (1 - probabilities))
    labels = np.zeros(logits.shape, dtype=int)
    labels[0, 0] = 1
    labels[2, -1] = train.IGNORE_INDEX
    prediction = EvalPrediction(predictions=logits[..., None], label_ids=labels)

    metrics = train.calibrated_window_detection_metrics(prediction)
    assert metrics["threshold"] == 0.75
    assert metrics["f1"] == 1.0
    assert metrics["f1"] == evaluate._score(
        labels, probabilities >= metrics["threshold"]
    )["window_level"]["f1"]


def test_adapter_updates_and_reloads_with_omine_base(tmp_path, monkeypatch) -> None:
    pytest.importorskip("peft")
    config = Wav2Vec2Config(
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        num_hidden_layers=2,
        conv_dim=(8,),
        conv_stride=(2,),
        conv_kernel=(3,),
        num_conv_pos_embedding_groups=2,
        num_conv_pos_embeddings=8,
        mask_time_prob=0,
        layerdrop=0,
        id2label={0: "laughter"},
        label2id={"laughter": 0},
    )
    base = Wav2Vec2ForAudioFrameClassification(config)
    base_path = tmp_path / "omine.safetensors"
    save_file(base.state_dict(), base_path)
    model = train.load_laughter_model(base_path, config)
    model = train.add_lora_adapter(model, rank=2, last_n_layers=1)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert any(".layers.1." in name and "lora_B" in name for name in trainable)
    assert any(".classifier.modules_to_save." in name for name in trainable)
    assert all(
        ".layers.1." in name or ".classifier.modules_to_save." in name
        for name in trainable
    )

    batch = torch.randn(2, 64)
    samples = [
        {
            "input_values": waveform,
            "attention_mask": torch.ones(64, dtype=torch.long),
            "labels": torch.cat([torch.ones(15), torch.zeros(16)]).long(),
        }
        for waveform in batch
    ]
    f1s = iter([1.0, 0.0])

    def metrics(prediction: EvalPrediction) -> dict[str, float]:
        results = train.calibrated_window_detection_metrics(prediction)
        results["f1"] = next(f1s, results["f1"])
        return results

    adapter_dir = tmp_path / "adapter"
    _, args = train.parse_training_args(
        [
            "--output_dir", str(adapter_dir),
            "--train_manifest", "train.jsonl",
            "--validation_manifest", "validation.jsonl",
            "--lora_rank", "2",
            "--lora_last_n_layers", "1",
            "--use_cpu",
            "--gradient_checkpointing", "true",
            "--max_steps", "2",
            "--eval_steps", "1",
            "--save_steps", "1",
            "--save_total_limit", "2",
            "--per_device_train_batch_size", "2",
        ]
    )
    assert args.learning_rate == 1e-4
    assert not args.dataloader_drop_last
    assert args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    trainer = train.LaughterTrainer(
        model=model,
        args=args,
        train_dataset=samples,
        eval_dataset=samples,
        compute_metrics=metrics,
    )
    trainer.train()
    assert Path(trainer.state.best_model_checkpoint).name == "checkpoint-1"
    trainer.save_model()
    scores = trainer.evaluate()
    trainer.save_metrics("eval", scores)
    assert 0 < scores["eval_threshold"] < 1
    assert (adapter_dir / "adapter_model.safetensors").is_file()
    assert not (adapter_dir / "model.safetensors").exists()
    monkeypatch.setattr(
        evaluate, "load_omine_model", lambda: train.load_laughter_model(base_path, config)
    )
    checkpoint = evaluate.load_evaluation_model(adapter_dir / "checkpoint-1").eval()
    restored = evaluate.load_evaluation_model(adapter_dir).eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(batch).logits, checkpoint(batch).logits)
        assert not torch.allclose(restored(batch).logits, base.eval()(batch).logits)


def test_middle_lora_targets_blocks_nine_through_sixteen() -> None:
    pytest.importorskip("peft")
    _, args = train.parse_training_args(
        [
            "--train_manifest", "train.jsonl",
            "--validation_manifest", "validation.jsonl",
            "--lora_rank", "16",
            "--lora_layers", *map(str, range(9, 17)),
            "--use_cpu",
        ]
    )
    config = Wav2Vec2Config(
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        num_hidden_layers=24,
        num_conv_pos_embedding_groups=2,
    )
    base = Wav2Vec2ForAudioFrameClassification(config)
    model = train.add_lora_adapter(base, rank=args.lora_rank, layers=args.lora_layers)

    lora_parameters = {
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".lora_" in name
    }
    assert {int(name.split(".layers.")[1].split(".")[0]) for name in lora_parameters} == set(
        range(8, 16)
    )
    assert len(lora_parameters) == 8 * 4 * 2
    assert model.config.num_hidden_layers == 24
    assert any(
        ".classifier.modules_to_save." in name and parameter.requires_grad
        for name, parameter in model.named_parameters()
    )


def test_evaluator_defaults_to_saved_validation_threshold(tmp_path, monkeypatch) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "eval_results.json").write_text('{"eval_threshold": 0.81}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--model_dir", str(tmp_path), "--test_manifest", "test.jsonl"],
    )
    captured = {}

    def evaluate_model(
        model_dir: Path, manifest: Path, threshold: float, *, validation_manifest: Path | None
    ) -> dict[str, object]:
        captured["threshold"] = threshold
        return {}

    monkeypatch.setattr(evaluate, "_evaluate", evaluate_model)
    evaluate.main()
    assert captured["threshold"] == 0.81
