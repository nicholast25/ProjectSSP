from pathlib import Path

import pytest
from transformers import TrainingArguments

from src.train import parse_training_args


def test_training_cli_defaults():
    manifests, config = parse_training_args(
        ["--train_manifest", "train.jsonl", "--validation_manifest", "val.jsonl"]
    )

    assert manifests.train_manifest == [Path("train.jsonl")]
    assert manifests.validation_manifest == Path("val.jsonl")
    assert Path(config.output_dir).parent == Path("output")
    assert config.learning_rate == 5e-6
    assert config.num_train_epochs == 5
    assert config.max_steps == -1
    assert config.per_device_train_batch_size == 5
    assert config.per_device_eval_batch_size == 5
    assert config.gradient_accumulation_steps == 5
    assert config.do_eval
    assert config.save_strategy == "epoch"
    assert config.dataloader_drop_last is False
    assert config.metric_for_best_model is None
    assert config.ignore_data_skip is False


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
            eval_flag,
            "no",
        ]
    )

    assert manifests.train_manifest == [Path("real.jsonl"), Path("synthetic.jsonl")]
    assert config.output_dir == "custom-output"
    assert config.learning_rate == 1e-5
    assert config.max_steps == 1
    assert config.do_eval is False


def test_default_evaluation_requires_a_validation_manifest(capsys):
    with pytest.raises(SystemExit) as error:
        parse_training_args(["--train_manifest", "train.jsonl"])

    assert error.value.code == 2
    assert (
        "--validation_manifest is required when evaluation is enabled"
        in capsys.readouterr().err
    )
