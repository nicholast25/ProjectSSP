- notebooks: .ipynb, .py, packages requirement
- NewSynteticLaughter: New Data Synthetic of Laughter; Pre-Synthesis/Base Audio (LJ-Speech_Datset): https://keithito.com/LJ-Speech-Dataset/
- Environmental_and_Laughter_Data: Raw Laughter (Laughterscape n vs_release_16k) and Environment Noise audio (IRMAS & ESC)

## Fine-tune for laughter segmentation

Use `uv run` to install the project dependencies and run the trainer in the
project environment. For the older package versions in
`notebooks/requirements_experiment.txt`, use a separate environment and run
`python -m src.train` from that environment.

Run the data preparation notebook to generate real-window manifests with paths
that resolve on your machine. Install FFmpeg for audio that SoundFile cannot
decode. Run the trainer from the repository root with the train and validation
manifests.

```sh
uv run python -m src.train --train_manifest artifacts/data_preparation/real_window_manifest_train.jsonl --validation_manifest artifacts/data_preparation/real_window_manifest_validation.jsonl
```

The defaults are five epochs, a learning rate of `5e-6`, and five audio windows
per device per training or validation batch. The trainer combines gradients
over five training batches per optimizer update. It evaluates and saves a
checkpoint at the end of each epoch.
The run writes to `output/<timestamp>`. Use `--output_dir` or other Trainer flags
to override the defaults. Add `--fp16` to enable mixed precision on CUDA.

For a training-only run, pass `--eval_strategy no` on Transformers 5 or
`--evaluation_strategy no` on Transformers 4.36.1. Pass additional training manifest paths after
`--train_manifest` to include synthetic data. For a relocated synthetic export,
keep its `audio/` directory beside `synthetic_manifest.jsonl`. Pull the Git LFS
audio files if you use the export tracked in this repository.

The trainer starts from the released [omine-me/LaughterSegmentation](https://huggingface.co/omine-me/LaughterSegmentation)
weights, including its trained laughter head. It uses the configuration and
audio feature extractor from the release's Wav2Vec2 base model. A seven-second
clip has 349 frames on the release's label grid. The trainer uses binary
cross-entropy plus Dice loss and excludes frames that touch padded audio.

The final output directory contains a Hugging Face model and audio feature
extractor. The model returns one score per frame. Apply sigmoid to convert
that score to a laughter probability.
