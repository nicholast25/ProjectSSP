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

## Data files

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/) | A data preparation notebook, Python code, and package requirements. |
| `artifacts/data_preparation/` | Manifests for real audio in the training, validation, and test sets. |
| `data/NewSynteticLaughter/` | A synthetic manifest and an `audio/` directory. |
| `data/LJSpeech-1.1/` | Base audio for synthetic data. [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/) |
| `data/Environment_and_Laughter_Data/` | Laughter from Laughterscape and VocalSound. Noise from IRMAS and ESC-50. |

A manifest lists the audio files and labels for a dataset. In this example, the
manifest for real audio contains 6,493 windows. The synthetic manifest
contains 100 windows with laughter. Approximately 1.5% of the windows in the
mixed dataset are synthetic.

## Prepare the 3 devices

### Set up the project

These commands use Windows x64 and Python 3.10. The GPU needs an NVIDIA
driver that supports CUDA 13.

1. Install Python 3.10 on each device.
2. Install FFmpeg on each device.
3. Add FFmpeg to `PATH` on each device.
4. Use the same Git commit on each device.
5. Open PowerShell in the project root on each device.

Create a virtual environment. Then install the CUDA builds of PyTorch and
TorchVision and the packages in [requirements-train.txt](requirements-train.txt).

```powershell
py -3.10 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 "torch==2.12.0+cu130" "torchvision==0.27.0+cu130"
& $python -m pip install -r requirements-train.txt
```

Use a different virtual environment for the packages in
`notebooks/requirements_experiment.txt`.

### Copy the data

1. If the real manifests are missing, run the notebook on one device. [Data preparation notebook](notebooks/laughter_data_preparation.ipynb)
2. Copy the manifests and their audio files to each device.
3. If a device uses different audio paths, change the `audio_path` values in its manifests.
4. Keep the same rows in the same order.
5. Keep the synthetic `audio/` directory next to `synthetic_manifest.jsonl`.

The audio loader uses FFmpeg if SoundFile cannot decode a file. Git ignores
the local audio files and the manifests in `artifacts/`.

## Use the 3 devices

Each run uses one device at a time. Each run starts from the same Omine
checkpoint. Each run uses seed 42, a limit of 2,500 steps, and the same real
validation manifest.

| Device | Task |
| --- | --- |
| 1 | Start the run with real audio. |
| 2 | Start the run with real and synthetic audio. |
| 3 | Continue either run from its last complete checkpoint. |

## Start the runs

Open PowerShell in the project root. Set the variables below on each device.

```powershell
$python = ".\.venv\Scripts\python.exe"
$real = "artifacts/data_preparation/real_window_manifest_train.jsonl"
$synthetic = "data/NewSynteticLaughter/synthetic_manifest.jsonl"
$val = "artifacts/data_preparation/real_window_manifest_validation.jsonl"
$common = @("--validation_manifest", $val, "--seed", "42", "--max_steps", "2500",
            "--ignore_data_skip", "false", "--save_total_limit", "2",
            "--load_best_model_at_end", "true")
```

Run this command for real audio on device 1.

```powershell
& $python -m src.train --train_manifest $real --output_dir output/real-only @common
```

Run this command for real and synthetic audio on device 2.

```powershell
& $python -m src.train --train_manifest $real $synthetic --output_dir output/real-plus-synthetic @common
```

The option `--train_manifest` accepts one or more manifest paths. The Trainer
uses the windows from all the specified manifests. The option
`--validation_manifest` accepts one real validation manifest.

### Trainer defaults

- The Trainer stops after 2,500 steps.
- The batch size is 5 windows on each device for training and validation.
- The Trainer uses one training batch for each optimizer step. It uses only full batches.
- The initial learning rate is `5e-6`. The rate decreases linearly with 0 warmup steps.
- PyTorch AdamW uses an epsilon of `1e-6` and a weight decay of 0.
- The Trainer uses FP16 by default on CUDA.
- The Trainer validates and saves a checkpoint at intervals of 250 steps. It logs data at intervals of 100 steps.
- The Trainer gives accuracy, precision, recall, and F1 for each validation. It uses F1 to select the best checkpoint.
- The default run directory is `output/<timestamp>`.

The commands keep the last checkpoint and the checkpoint with the best
validation F1. At the end of a run, the Trainer saves the model with the
best validation F1 in the run directory. The run directory also contains
the audio feature extractor.

## Continue a run on device 3

The first checkpoint is `checkpoint-250`. Each checkpoint contains
the model weights and the state of the Trainer. It also contains the state
of the optimizer, scheduler, and random-number generator.

1. Wait until the Trainer saves a complete checkpoint.
2. Stop the run on the source device.
3. Copy the full run directory to device 3.
4. Keep the same path from the project root.
5. Use the same command for that run on device 3.
6. Add `--resume_from_checkpoint` and the path of the last complete checkpoint.

The example continues the run with real audio from step 250. The option
`--ignore_data_skip false` tells the Trainer to skip the batches that it
processed before the checkpoint.

```powershell
$checkpoint = "output/real-only/checkpoint-250"
& $python -m src.train --train_manifest $real --output_dir output/real-only @common --resume_from_checkpoint $checkpoint
```

## Compare the results

1. Use `artifacts/data_preparation/real_window_manifest_test.jsonl` as the test manifest for each model.
2. Use the same evaluation settings for each model.
3. Calculate frame-level F1 for each model.
4. Give the YouSmile results in a different part of the test report.

The Trainer gives window-level F1 for validation. This score measures the
detection of laughter in each window. Frame-level F1 compares the
prediction for each frame with its label.

## Run without validation

1. Remove `--validation_manifest` and its value from `$common`.
2. Remove `--load_best_model_at_end` and its value from `$common`.
3. Add `--eval_strategy no` to the command.
