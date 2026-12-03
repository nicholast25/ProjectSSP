from pathlib import Path

import pytest
import torch
from transformers import TrainingArguments

from train import parse_training_args


def test_training_cli_defaults():
    manifests, config = parse_training_args(
        ["--train_manifest", "train.jsonl", "--validation_manifest", "val.jsonl"]
    )

    assert manifests.train_manifest == [Path("train.jsonl")]
    assert manifests.validation_manifest == Path("val.jsonl")
    assert Path(config.output_dir).parent == Path("output")
    assert config.learning_rate == 5e-6
    assert config.num_train_epochs == 5
    assert config.max_steps == 2500
    assert config.train_last_n_layers is None
    assert config.per_device_train_batch_size == 5
    assert config.per_device_eval_batch_size == 5
    assert config.gradient_accumulation_steps == 1
    assert config.do_train
    assert config.do_eval
    assert config.eval_steps == config.save_steps == 250
    assert config.save_strategy == "steps"
    assert config.load_best_model_at_end is True
    assert config.dataloader_drop_last is True
    assert config.metric_for_best_model == "f1"
    assert config.ignore_data_skip is True
    assert config.optim == "adamw_torch"
    assert config.adam_epsilon == 1e-6
    assert config.weight_decay == 0
    assert config.warmup_steps == 0
    assert config.lr_scheduler_type == "linear"
    assert config.fp16 == torch.cuda.is_available()


def test_cli_flags_override_training_defaults():
    eval_flag = (
        "--eval_strategy"
        if hasattr(TrainingArguments, "eval_strategy")
        else "--evaluation_strategy"
    )
    manifests, config = parse_training_args(
        [
            "--train_manifest",
            "real.jsonl",
            "synthetic.jsonl",
            "--output_dir",
            "custom-output",
            "--learning_rate",
            "1e-5",
            "--max_steps",
            "1",
            "--train_last_n_layers",
            "4",
            eval_flag,
            "no",
        ]
    )

    assert manifests.train_manifest == [Path("real.jsonl"), Path("synthetic.jsonl")]
    assert config.output_dir == "custom-output"
    assert config.learning_rate == 1e-5
    assert config.max_steps == 1
    assert config.train_last_n_layers == 4
    assert config.do_eval is False
    assert config.load_best_model_at_end is False


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        (["--load_best_model_at_end", "false"], False),
        (["--load_best_model_at_end"], True),
        (["--save_strategy", "no"], False),
        (["--save_steps", "500"], False),
        (["--save_strategy", "best"], True),
    ],
)
def test_best_checkpoint_default_respects_save_settings(extra_args, expected):
    _, config = parse_training_args(
        ["--train_manifest", "train.jsonl", "--validation_manifest", "val.jsonl"]
        + extra_args
    )
    assert config.load_best_model_at_end is expected


def test_default_evaluation_requires_a_validation_manifest(capsys):
    with pytest.raises(SystemExit) as error:
        parse_training_args(["--train_manifest", "train.jsonl"])

    assert error.value.code == 2
    assert (
        "--validation_manifest is required when evaluation is enabled"
        in capsys.readouterr().err
    )


def test_cpu_override_disables_automatic_fp16(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _, config = parse_training_args(
        [
            "--train_manifest",
            "train.jsonl",
            "--validation_manifest",
            "val.jsonl",
            "--use_cpu",
        ]
    )

    assert config.fp16 is False
