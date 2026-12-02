"""Fine-tune a Wav2Vec2 frame classifier for laughter segmentation."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import ConcatDataset
from transformers import (
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
    set_seed,
)

from src.laughter_data import IGNORE_INDEX, LaughterDataCollator, WindowDataset

MODEL_ID = "jonatasgrosman/wav2vec2-large-xlsr-53-english"
MODEL_REVISION = "569a6236e92bd5f7652a0420bfe9bb94c5664080"
FRAME_CLASSES = {0: "non_laughter", 1: "laughter"}


class LaughterTrainer(Trainer):
    """Train on binary frame labels and ignore frames that touch padding."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The custom loss averages valid frames itself. Let Trainer scale accumulation.
        self.model_accepts_loss_kwargs = False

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
        logits = outputs.logits
        loss = cross_entropy(
            logits.flatten(0, 1), inputs["labels"].flatten(), ignore_index=IGNORE_INDEX
        )
        return (loss, outputs) if return_outputs else loss


@dataclass
class ManifestArguments:
    train_manifest: list[Path]
    validation_manifest: Path | None = None


def train(config: TrainingArguments, manifests: ManifestArguments) -> None:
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
    set_seed(config.seed)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )
    model = Wav2Vec2ForAudioFrameClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        id2label=FRAME_CLASSES,
        label2id={name: index for index, name in FRAME_CLASSES.items()},
        use_safetensors=True,
    )
    trainer = LaughterTrainer(
        model=model,
        args=config,
        data_collator=LaughterDataCollator(feature_extractor, model.config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    trainer.save_model()
    if config.should_save:
        feature_extractor.save_pretrained(config.output_dir)


if __name__ == "__main__":
    manifest_args, training_args = HfArgumentParser(
        (ManifestArguments, TrainingArguments)
    ).parse_args_into_dataclasses()
    train(training_args, manifest_args)
