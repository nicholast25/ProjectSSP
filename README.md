# ProjectSSP

ProjectSSP fine-tunes a Wav2Vec2 model for laughter segmentation.

The Trainer loads the encoder and the laughter head from the Omine model.
It uses the configuration and the audio feature extractor from
`jonatasgrosman/wav2vec2-large-xlsr-53-english`. [Omine model](https://huggingface.co/omine-me/LaughterSegmentation)

The model uses 16 kHz mono audio. A seven-second window has 349 frames.
The model gives one score for each frame. The sigmoid function gives a
laughter probability from each score.

The Trainer uses binary cross-entropy and Dice loss. It excludes frames
that use padded audio from the loss.

## Set up the project

These commands use Windows x64 and Python 3.10. The GPU needs an NVIDIA
driver that supports CUDA 13.

1. Install Python 3.10.
2. Install FFmpeg.
3. Add FFmpeg to `PATH`.
4. Open PowerShell in the project root.

Create a virtual environment. Install the CUDA builds of PyTorch and
TorchVision. Install the packages in [requirements-train.txt](requirements-train.txt).

```powershell
py -3.10 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 "torch==2.12.0+cu130" "torchvision==0.27.0+cu130"
& $python -m pip install -r requirements-train.txt
```

Use a different virtual environment for the packages in
`notebooks/requirements_experiment.txt`.

## Prepare the manifests

A manifest lists the audio files and their labels.

| Manifest | Audio |
| --- | --- |
| `artifacts/data_preparation/real_window_manifest_train.jsonl` | AMI and AudioSet-Gillick for training |
| `data/NewSynteticLaughter/synthetic_manifest.jsonl` | Synthetic audio for training |
| `artifacts/data_preparation/real_window_manifest_validation.jsonl` | AMI and AudioSet-Gillick for validation |
| `artifacts/data_preparation/real_window_manifest_test.jsonl` | AMI, AudioSet-Gillick, and YouSmile for the final test |

1. If a manifest is missing, run the data preparation notebook. [Data preparation notebook](notebooks/laughter_data_preparation.ipynb)
2. If you move the real audio files, update the `audio_path` values in the real manifests.
3. Keep the synthetic `audio/` directory next to `synthetic_manifest.jsonl`.

The audio loader uses FFmpeg if SoundFile cannot decode a file. Git ignores
the local audio files and the manifests in `artifacts/`.

## Start a run

Use the same real validation manifest, encoder layer count, and step limit
for both runs. Use a different output directory for each run.

### Select the encoder blocks

Wav2Vec2 has 24 Transformer encoder blocks. The option
`--train_last_n_layers` selects how many blocks to train from the end of
the encoder. The Trainer also updates the laughter head.

| Value | Parameters that the Trainer updates |
| --- | --- |
| `4` | Blocks 21 through 24 and the laughter head |
| `8` | Blocks 17 through 24 and the laughter head |
| `0` | The laughter head only |
| Omit the option | The full model |

### Select the training manifests

Set the variables in PowerShell from the project root. The examples use
four encoder blocks.

```powershell
$python = ".\.venv\Scripts\python.exe"
$real = "artifacts/data_preparation/real_window_manifest_train.jsonl"
$synthetic = "data/NewSynteticLaughter/synthetic_manifest.jsonl"
$val = "artifacts/data_preparation/real_window_manifest_validation.jsonl"
$common = @("--validation_manifest", $val, "--seed", "42", "--max_steps", "2500",
            "--train_last_n_layers", "4", "--ignore_data_skip", "false",
            "--save_total_limit", "2")
```

Pass the real training manifest to use real audio.

```powershell
& $python -m src.train --train_manifest $real --output_dir output/real-only-last4 @common
```

Pass both training manifests to use real and synthetic audio.

```powershell
& $python -m src.train --train_manifest $real $synthetic --output_dir output/real-plus-synthetic-last4 @common
```

The Trainer uses the windows from all paths in `--train_manifest`.
The option `--validation_manifest` accepts one manifest.

### Trainer defaults

- The Trainer stops after 2,500 steps.
- The batch size is 5 windows for training and validation.
- The Trainer uses one training batch for each optimizer step. It uses only full batches.
- The initial learning rate is `5e-6`. The rate decreases linearly with 0 warmup steps.
- PyTorch AdamW uses an epsilon of `1e-6` and a weight decay of 0.
- The Trainer uses FP16 by default on CUDA.
- The Trainer validates and saves a checkpoint at intervals of 250 steps. It logs data at intervals of 100 steps.
- The Trainer gives accuracy, precision, recall, and F1 for each validation. It uses F1 to select the best checkpoint.
- The default run directory is `output/<timestamp>`.

The commands keep the last checkpoint and the checkpoint with the best
validation F1. With the default settings, the Trainer saves the model with
the best validation F1 in the run directory. The run directory also contains
the audio feature extractor.

To save the model from the final step, add `--load_best_model_at_end false`.

To resume a run, use the same manifests and layer count.
Add `--resume_from_checkpoint` and the checkpoint path to the command.
The option `--ignore_data_skip false` tells the Trainer to skip the batches
that it processed before the checkpoint.

## Train an Omine LoRA adapter

Set up the project environment first, then install PEFT.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install "peft>=0.20.0" "transformers>=5.20.2"

$train = "artifacts/data_preparation/real_train_oversampled_positive_to_match_negatives.jsonl"
$val = "artifacts/data_preparation/real_window_manifest_validation.jsonl"
$test = "artifacts/data_preparation/real_window_manifest_test.jsonl"

& $python -m src.train --train_manifest $train --validation_manifest $val `
    --output_dir output/omine-lora-r16 --lora_rank 16 --warmup_steps 100 `
    --per_device_train_batch_size 2 --gradient_accumulation_steps 2 `
    --gradient_checkpointing true --save_total_limit 2

& $python -m src.evaluate --model_dir output/omine-lora-r16 --test_manifest $test
```

The training manifest above keeps the real training windows and oversamples
positives. The adapter updates attention projections in the last eight
encoder blocks and trains the Omine laughter head. Rank 16 and a learning
rate of `1e-4` are starting settings. Use `--lora_last_n_layers` and
`--learning_rate` to change them. The pilot uses the default 2,500 optimizer
steps. Add `--max_steps -1 --num_train_epochs 5` for a five-epoch run.

The Trainer selects the checkpoint by overall validation window F1 and
saves its threshold in `eval_results.json`. The evaluator loads the adapter
on the pinned Omine weights and uses that threshold. To calibrate the
existing clean-data fine-tune on the same validation windows and compare,
run the following command.

```powershell
& $python -m src.evaluate --model_dir output/last4balanced_new_clean_data `
    --validation_manifest $val --test_manifest $test --output output/last4balanced_new_clean_data/calibrated_test_results.json
```

Compare `results.overall.window_level.f1` in the two reports. Both evaluations
use the same test windows and the same rule of 10 consecutive positive
frames. YouSmile stays in the test data.

## Compare the results

From the project root, run the evaluator on each saved model.

```powershell
$python = ".\.venv\Scripts\python.exe"
$test = "artifacts/data_preparation/real_window_manifest_test.jsonl"
& $python -m src.evaluate --model_dir output/real-only-last4 --test_manifest $test
& $python -m src.evaluate --model_dir output/real-plus-synthetic-last4 --test_manifest $test
```

The evaluator requires `--test_manifest`. Pass the test manifest for the split
used by the run. For the balanced 80/10/10 split, use
`artifacts/data_preparation/balanced_80_10_10/real_window_manifest_test.jsonl`.
To score the balanced run on all three corpora, pass
`artifacts/data_preparation/balanced_80_10_10/real_window_manifest_test_with_yousmile.jsonl`.
This manifest adds every distinct YouSmile window to the balanced test set.
YouSmile appears only in the test split.

The evaluator saves `test_results.json` in the model directory and gives overall
scores and scores for each corpus in the test manifest.

The default laughter probability threshold is `0.7`. The Trainer saves
validation scores in `eval_results.json`.

Use the same test manifest and threshold for both models. To use a different
threshold, add `--threshold` and its value. If a test report exists, use
`--output` with a new path.

Compare `results.overall.frame_level.f1` for both models. Report
`results.YouSmile.frame_level.f1` separately.

For window-level F1, the model must predict laughter in at least 10
consecutive valid frames. A window with any labeled laughter frame counts as
positive. Frame-level F1 compares each valid frame prediction with its label.

## Run without validation

1. Remove `--validation_manifest` and its value from `$common`.
2. Add `--eval_strategy no` to the command.
