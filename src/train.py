"""Fine-tune a Wav2Vec2 frame classifier for laughter segmentation."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.special import expit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import (
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    Wav2Vec2Config,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
    set_seed,
)

if __package__:
    from .laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset
else:
    from laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset

MODEL_ID = "omine-me/LaughterSegmentation"
MODEL_REVISION = "cb10e3920766372f06bbd9657724f24dc39fa3e4"
BACKBONE_ID = "jonatasgrosman/wav2vec2-large-xlsr-53-english"
BACKBONE_REVISION = "569a6236e92bd5f7652a0420bfe9bb94c5664080"
BCE_POS_WEIGHT = 1.0
MIN_POS_FRAME = 10
WINDOW_DETECTION_THRESHOLD = 0.7


def load_laughter_model(
    checkpoint: str | Path,
    config: Wav2Vec2Config,
    *,
    train_last_n_layers: int | None = None,
) -> Wav2Vec2ForAudioFrameClassification:
    """Restore the published weights and optionally freeze the early layers."""
    if train_last_n_layers is not None and not (
        0 <= train_last_n_layers <= config.num_hidden_layers
    ):
        raise ValueError(
            f"--train_last_n_layers must be between 0 and {config.num_hidden_layers}"
        )

    model = Wav2Vec2ForAudioFrameClassification(config)
    state = {
        name.removeprefix("audio_model."): tensor
        for name, tensor in load_file(checkpoint).items()
    }
    model.load_state_dict(state, strict=True)

    if train_last_n_layers is not None:
        model.requires_grad_(False)
        model.freeze_feature_encoder()
        first_trainable = config.num_hidden_layers - train_last_n_layers
        for layer in model.wav2vec2.encoder.layers[first_trainable:]:
            layer.requires_grad_(True)
        model.classifier.requires_grad_(True)

    return model


class LaughterTrainer(Trainer):
    """Apply the release's binary cross-entropy and Dice loss to real frames."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The custom loss averages valid frames itself. Let Trainer scale accumulation.
        self.model_accepts_loss_kwargs = False
        self._validation_loader: DataLoader | None = None
        self._validation_loader_key: (
            tuple[WindowDataset, LaughterDataCollator, int, bool, bool] | None
        ) = None

    def get_eval_dataloader(self, eval_dataset: str | Dataset | None = None) -> DataLoader:
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        collator = self.data_collator
        if (
            dataset is not self.eval_dataset
            or not isinstance(dataset, WindowDataset)
            or not isinstance(collator, LaughterDataCollator)
            or self.args.remove_unused_columns
        ):
            return super().get_eval_dataloader(eval_dataset)

        batch_size = self.args.eval_batch_size
        drop_last = self.args.dataloader_drop_last
        pin_memory = self.args.dataloader_pin_memory
        key = (dataset, collator, batch_size, drop_last, pin_memory)
        if self._validation_loader is not None and self._validation_loader_key == key:
            return self._validation_loader

        batches: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}

        def collate_indices(indices: list[int]) -> dict[str, torch.Tensor]:
            batch_key = tuple(indices)
            if batch_key not in batches:
                batches[batch_key] = collator([dataset[index] for index in indices])
            return batches[batch_key]

        # Keep the cache in the main process and prepare batches before device transfer.
        self._validation_loader = self.accelerator.prepare(
            DataLoader(
                range(len(dataset)),
                batch_size=batch_size,
                sampler=self._get_eval_sampler(dataset),
                collate_fn=collate_indices,
                drop_last=drop_last,
                pin_memory=pin_memory,
            )
        )
        self._validation_loader_key = key
        return self._validation_loader

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ):
        outputs = model(
            input_values=inputs["input_values"],
            attention_mask=inputs["attention_mask"],
            return_dict=True,
        )
        logits = outputs.logits.squeeze(-1).float()
        labels = inputs["labels"]
        valid = labels != IGNORE_INDEX
        targets = labels.masked_fill(~valid, 0).float()

        bce = binary_cross_entropy_with_logits(logits[valid], targets[valid], pos_weight=logits.new_tensor(BCE_POS_WEIGHT))
        scores = logits.sigmoid().masked_fill(~valid, 0)
        overlap = (scores * targets).sum(dim=-1)
        dice = 2 * overlap / (scores.sum(dim=-1) + targets.sum(dim=-1) + 1e-5)
        loss = bce + (1 - dice.mean())
        return (loss, outputs) if return_outputs else loss


def window_detection_metrics(prediction: EvalPrediction) -> dict[str, float]:
    """Score window detection on the validation predictions."""
    logits = prediction.predictions.squeeze(-1)
    detected = expit(logits) >= WINDOW_DETECTION_THRESHOLD
    return score_window_detections(prediction.label_ids, detected)


def score_window_detections(
    labels: np.ndarray, detected: np.ndarray
) -> dict[str, float]:
    """Score windows with a run of consecutive valid laughter predictions."""
    positive_frames = detected & (labels != IGNORE_INDEX)
    if positive_frames.shape[1] < MIN_POS_FRAME:
        predicted = np.zeros(len(labels), dtype=bool)
    else:
        runs = np.lib.stride_tricks.sliding_window_view(
            positive_frames, window_shape=MIN_POS_FRAME, axis=1
        )
        predicted = runs.all(axis=-1).any(axis=1)
    expected = (labels == 1).any(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


@dataclass
class ManifestArguments:
    train_manifest: list[Path]
    validation_manifest: Path | None = None


def train(config: "LaughterTrainingArguments", manifests: ManifestArguments) -> None:
    train_dataset = ConcatDataset(
        [WindowDataset(path, "train") for path in manifests.train_manifest]
    )
    eval_dataset = (
        WindowDataset(manifests.validation_manifest, "validation")
        if manifests.validation_manifest is not None
        else None
    )

    # The dataset exposes raw audio and intervals for the collator to transform.
    config.remove_unused_columns = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(config.seed)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        BACKBONE_ID, revision=BACKBONE_REVISION
    )
    model_config = Wav2Vec2Config.from_pretrained(
        BACKBONE_ID,
        revision=BACKBONE_REVISION,
        id2label={0: "laughter"},
        label2id={"laughter": 0},
    )
    checkpoint = hf_hub_download(MODEL_ID, "model.safetensors", revision=MODEL_REVISION)
    model = load_laughter_model(
        checkpoint, model_config, train_last_n_layers=config.train_last_n_layers
    )
    trainer = LaughterTrainer(
        model=model,
        args=config,
        data_collator=LaughterDataCollator(feature_extractor, model.config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=window_detection_metrics,
    )
    result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    trainer.save_model()
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    if config.should_save:
        feature_extractor.save_pretrained(config.output_dir)
    if config.do_eval:
        trainer.save_metrics("eval", trainer.evaluate())


@dataclass
class LaughterTrainingArguments(TrainingArguments):
    output_dir: str = field(
        default_factory=lambda: datetime.now().strftime("output/%Y-%m-%d_%H-%M-%S")
    )

    train_last_n_layers: int | None = field(
        default=None,
        metadata={
            "help": "Train this many final encoder blocks and the laughter head. "
            "Use 0 for head-only training. The default trains the full model."
        },
    )

    def __post_init__(self) -> None:
        if self.load_best_model_at_end is None:
            eval_strategy = getattr(
                self, "eval_strategy", getattr(self, "evaluation_strategy", "no")
            )
            saves_each_eval = self.save_strategy == eval_strategy
            if eval_strategy == "steps":
                eval_steps = self.eval_steps or self.logging_steps
                saves_each_eval = saves_each_eval and self.save_steps == eval_steps
            self.load_best_model_at_end = eval_strategy != "no" and (
                self.save_strategy == "best" or saves_each_eval
            )
        if self.fp16 is None:
            self.fp16 = torch.cuda.is_available() and not (
                self.use_cpu or self.bf16 or getattr(self, "no_cuda", False)
            )
        super().__post_init__()
        if self.train_last_n_layers is not None and self.gradient_checkpointing:
            checkpointing_kwargs = self.gradient_checkpointing_kwargs or {}
            if checkpointing_kwargs.get("use_reentrant"):
                raise ValueError("Layer freezing requires non-reentrant gradient checkpointing")
            self.gradient_checkpointing_kwargs = {
                "use_reentrant": False,
                **checkpointing_kwargs,
            }


def parse_training_args(
    args: list[str] | None = None,
) -> tuple[ManifestArguments, LaughterTrainingArguments]:
    parser = HfArgumentParser((ManifestArguments, LaughterTrainingArguments))
    eval_arg = (
        "eval_strategy"
        if hasattr(TrainingArguments, "eval_strategy")
        else "evaluation_strategy"
    )
    parser.set_defaults(
        do_train=True,
        learning_rate=5e-6,
        optim="adamw_torch",
        adam_epsilon=1e-6,
        weight_decay=0.0,
        lr_scheduler_type="linear",
        warmup_steps=0,
        num_train_epochs=5.0,
        max_steps=2500,
        per_device_train_batch_size=5,
        per_device_eval_batch_size=5,
        gradient_accumulation_steps=1,
        dataloader_drop_last=True,
        ignore_data_skip=True,
        fp16=None,
        seed=42,
        log_level="debug",
        disable_tqdm=False,
        logging_steps=100,
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=1,
        load_best_model_at_end=None,
        metric_for_best_model="f1",
        report_to="none",
        **{eval_arg: "steps"},
    )
    manifests, config = parser.parse_args_into_dataclasses(args)
    if config.do_eval and manifests.validation_manifest is None:
        parser.error("--validation_manifest is required when evaluation is enabled")
    return manifests, config


if __name__ == "__main__":
    manifest_args, training_args = parse_training_args()
    train(training_args, manifest_args)
