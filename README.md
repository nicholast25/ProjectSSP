- notebooks: .ipynb, .py, packages requirement
- NewSynteticLaughter: New Data Synthetic of Laughter; Pre-Synthesis/Base Audio (LJ-Speech_Datset): https://keithito.com/LJ-Speech-Dataset/
- Environmental_and_Laughter_Data: Raw Laughter (Laughterscape n vs_release_16k) and Environment Noise audio (IRMAS & ESC)

## Fine-tune for laughter segmentation

Use a Python environment with PyTorch, Transformers, Accelerate, and the audio
preparation dependencies. If you already installed `notebooks/requirements_experiment.txt`,
you can use that environment. For a training-only environment, install the
dependencies below. Keep your CUDA-enabled PyTorch installation if you have one.

```sh
uv pip install "transformers[torch]" pandas scipy soundfile scikit-learn
```

Run the data preparation notebook to generate real-window manifests with paths
that resolve on your machine. Install FFmpeg for audio that SoundFile cannot
decode. Run the trainer from the repository root with the train and validation
manifests.

```sh
python -m src.train --train_manifest artifacts/data_preparation/real_window_manifest_train.jsonl --validation_manifest artifacts/data_preparation/real_window_manifest_validation.jsonl --output_dir artifacts/laughter-model --eval_strategy epoch --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --learning_rate 1e-5 --report_to none
```

With Transformers 4.36.1 from the notebook requirements, use
`--evaluation_strategy epoch`. Pass additional training manifest paths after
`--train_manifest` to include synthetic data. For a relocated synthetic export,
keep its `audio/` directory beside `synthetic_manifest.jsonl`. Pull the Git LFS
audio files if you use the export tracked in this repository.

The trainer starts from `jonatasgrosman/wav2vec2-large-xlsr-53-english` and learns
two classes per frame. A seven-second clip has 349 frames. Targets come from
laughter timestamps at the model's frame centers. Frames that touch padded
audio are excluded from the loss. The final output directory contains the model
and audio feature extractor.
