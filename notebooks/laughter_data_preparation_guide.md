# Detailed guide to `laughter_data_preparation.py`

## 1. Purpose

The module prepares data for laughter segmentation. It stops before model training.

The module has two data paths:

1. The real-data path prepares AMI, AudioSet-Gillick, and YouSmile.
2. The synthetic-data path combines LJSpeech, laughter clips, IRMAS, and ESC-50.

The real-data path creates train, validation, and test manifests. The synthetic-data path creates audio files, label files, and a synthesis manifest.

The module keeps YouSmile out of training and validation. It uses YouSmile only for final testing.

## 2. Main flow

```text
Project folders
    |
    +-- AMI audio and laughter labels
    +-- AudioSet-Gillick audio and CSV labels
    +-- YouSmile audio and JSON labels
    +-- LJSpeech background audio
    +-- VocalSound and Laughterscape laughter
    +-- IRMAS music
    +-- ESC-50 environmental sounds
    |
    v
Load source records
    |
    v
Measure audio durations
    |
    v
Exclude sources with invalid label times
    |
    v
Assign real-data splits
    |
    +-- AMI: group-based train, validation, and test
    +-- AudioSet-Gillick: stratified 80/10/10 split
    +-- YouSmile: test only
    |
    v
Create 7-second real windows
    |
    v
Build separate synthetic pools
    |
    +-- LJSpeech background pool
    +-- VocalSound and Laughterscape laughter pool
    +-- IRMAS music pool
    +-- ESC-50 sound pool
    |
    v
Write manifests and reports
    |
    v
Generate synthetic WAV and JSON files when requested
```

## 3. Main entry points

Most users need only two entry points.

### `prepare_all(...)`

Use this function to prepare real-data manifests and synthetic source pools.

The function does not create the final synthetic WAV files. It creates the pool that `save_synthetic_dataset(...)` uses.

### `save_synthetic_dataset(...)`

Use this function after `prepare_all(...)`. It creates the synthetic WAV files, frame labels, and synthesis manifest.

## 4. Input datasets

| Dataset | Role | Training | Validation | Test |
|---|---|---:|---:|---:|
| AMI | Real meeting audio | Yes | Yes | Yes |
| AudioSet-Gillick | Real laughter and distractor audio | Yes | Yes | Yes |
| YouSmile | External evaluation data | No | No | Yes |
| LJSpeech | Synthetic background audio | Yes | No | No |
| VocalSound | Synthetic laughter source | Yes | No | No |
| Laughterscape | Synthetic laughter source | Yes | No | No |
| IRMAS | Music augmentation source | Yes | No | No |
| ESC-50 | Environmental sound source | Yes | No | No |

The synthetic datasets never enter the real validation or real test manifests.

## 5. Important constants

| Constant | Value | Meaning |
|---|---:|---|
| `SR` | 16,000 | Target sample rate in Hz |
| `WINDOW_SECONDS` | 7.0 | Duration of one model example |
| `WINDOW_SAMPLES` | 112,000 | Number of samples in one example |
| `MODEL_FRAMES` | 349 | Number of output labels per example |
| `MIN_LAUGHTER_SECONDS` | 0.30 | Minimum accepted laughter duration |
| `NEGATIVE_GUARD_SECONDS` | 0.20 | Extra gap around laughter for negative windows |
| `SEED` | 42 | Random seed for repeatable output |
| `LABEL_DURATION_TOLERANCE_SECONDS` | 0.05 | Allowed label boundary difference |
| `OMINE_PRE_LAUGHTER_MUSIC_PROB` | 0.10 | Probability of IRMAS augmentation before laughter |
| `OMINE_SHORT_MUSIC_PROB` | 0.20 | Conditional probability of a short IRMAS fragment |
| `OMINE_NO_LAUGHTER_SOUND_PROB` | 0.75 | Probability of ESC-50 insertion in an eligible gap |
| `OMINE_MIN_NO_LAUGHTER_SECONDS` | 5.0 | Minimum eligible non-laughter gap |
| `OMINE_SHORT_FRAGMENT_SECONDS` | 3.0 | Maximum short IRMAS fragment duration |

`MODEL_FRAMES` converts a 7-second signal into 349 binary labels. One frame covers approximately 20 milliseconds.

## 6. Data structures

### `Source`

`Source` represents one original audio file.

Its fields are:

| Field | Meaning |
|---|---|
| `source_id` | Unique source identifier |
| `dataset` | Dataset name |
| `audio_path` | Absolute path to the audio file |
| `duration_sec` | Source duration in seconds |
| `intervals` | Laughter start and end times |
| `label_type` | `positive` or `negative` |
| `split` | `train`, `validation`, or `test` |
| `group_id` | Group used to prevent split leakage |
| `duration_source` | Method that supplied the duration |

A positive source contains one or more laughter intervals. A negative source contains no laughter intervals.

### `Window`

`Window` represents one fixed 7-second example.

Its fields are:

| Field | Meaning |
|---|---|
| `window_id` | Unique window identifier |
| `source_id` | Identifier of the source audio |
| `dataset` | Dataset name |
| `audio_path` | Path to the original audio file |
| `split` | Data split |
| `start_sec` | Window start time in the source |
| `duration_sec` | Window duration |
| `label_intervals` | Laughter intervals relative to the window |
| `labels` | List of 349 binary labels |
| `window_type` | `real_positive` or `real_negative` |

The real-data manifests store window descriptions. They do not copy the source audio.

## 7. General utility methods

### `_float(value, default=None)`

This method converts a value to `float`.

It returns `default` for an empty value, `None`, or an invalid number. Dataset readers use it for CSV and JSON fields.

### `_jsonable(value)`

This method converts objects into values that JSON can store.

It supports NumPy numbers, NumPy arrays, `Path` objects, and data classes.

### `write_jsonl(path, rows)`

This method writes one JSON object per line. It also creates the parent directory.

The manifests use JSON Lines because each record can be read without loading the full file.

### `write_json(path, value)`

This method writes one formatted JSON document. Reports, summaries, and label files use it.

## 8. Audio duration methods

### `_ffprobe_path()`

This method finds the `ffprobe` executable. It raises an error if `ffprobe` is not available.

### `_audio_duration_info(path, fallback=None)`

This method measures audio duration and returns two values:

```text
(duration in seconds, measurement method)
```

It tries these methods in order:

1. The WAV header for WAV files.
2. SoundFile metadata.
3. `ffprobe` for compressed audio.
4. The supplied fallback duration.

The duration report records the selected method.

### `audio_duration(path, fallback=None)`

This method returns only the duration value from `_audio_duration_info(...)`.

## 9. Interval and label methods

### `merge_intervals(intervals)`

This method sorts and merges overlapping laughter intervals.

Example:

```text
Input:  [1.0, 2.0], [1.8, 3.0]
Output: [1.0, 3.0]
```

The method removes intervals whose end time is not greater than the start time.

### `intervals_overlap(start, end, interval, guard=0.0)`

This method tests whether an interval overlaps a candidate window.

The optional guard expands the laughter interval on both sides. Negative-window selection uses a 0.2-second guard.

### `relative_intervals(intervals, start_sec, duration_sec=7.0)`

This method converts source-level times into window-level times.

Example:

```text
Window start:      10.0 seconds
Source laughter:   11.0 to 12.0 seconds
Window laughter:    1.0 to  2.0 seconds
```

The method clips each result to the window boundary.

### `intervals_to_labels(intervals)`

This method creates a binary label sequence.

It first creates 112,000 sample-level labels. It assigns `1` to laughter samples and `0` to other samples.

It then selects 349 evenly spaced positions. The result matches the model output length.

## 10. Audio loading methods

The shared audio loader is in [audio_loading.py](../src/audio_loading.py).

### `_resample_mono(audio, source_sr)`

This method converts multichannel audio to mono. It also resamples audio to 16 kHz.

### `_ffmpeg_path()`

This method finds the `ffmpeg` executable. It raises an error if `ffmpeg` is not available.

### `_load_with_ffmpeg(path, start_sec, duration_sec)`

This method decodes a selected audio region with FFmpeg. It returns mono 16 kHz floating-point samples.

### `load_audio(path, start_sec, duration_sec)`

This is the main low-level audio loader.

It first uses SoundFile. If SoundFile fails, it uses FFmpeg.

### `load_window_audio(path, start_sec)`

This method loads one 7-second example.

If the source region is shorter than 7 seconds, the method adds zeros at the end. If the region is longer, the method keeps the first 112,000 samples.

### `load_interval_audio(path, start_sec, end_sec)`

This method loads an interval with explicit start and end times.

The laughter sampler uses it to load a selected laughter source interval.

### `trim_silence(audio, top_db=40.0)`

This method removes low-level samples from the start and end of a clip.

The threshold is 40 dB below the peak amplitude of the clip.

## 11. AMI loading methods

### `_source_from_json(path, audio_path, group_id)`

This method converts one AMI label JSON and one AMI WAV file into a `Source`.

It reads `start_sec` and `end_sec`, merges intervals, and measures the WAV duration.

### `load_ami_sources(root)`

This method loads AMI audio from:

```text
AMIcorpus/amicorpus/
```

It loads AMI labels from:

```text
AMIcorpus/laughter_label/
```

Each WAV file must have one matching JSON file. The method raises an error for a missing label file.

The method uses the first six filename characters as `group_id`. The split logic uses this group to prevent meeting leakage.

## 12. AudioSet-Gillick loading methods

### `_find_csv(root, filename)`

This method searches below a root directory for one named CSV file. It raises an error when the file does not exist.

### `_annotation_intervals(row)`

This method reads up to five laughter intervals from one CSV row.

It supports columns such as:

```text
Start, End
Start.1, End.1
Start.2, End.2
```

It also adds `window_start` when the annotation uses an offset.

### `load_audioset_sources(root)`

This method loads two annotation files:

```text
clean_laughter_annotations.csv
clean_distractor_annotations.csv
```

Laughter rows become positive sources. Distractor rows become negative sources.

The method maps each `FileID` to `yt_<FileID>.mp3`. It skips a row when its MP3 file is absent.

The method raises an error if one identifier exists in both annotation files.

## 13. YouSmile loading

### `load_yousmile_sources(root)`

This method reads:

```text
YouSmile/temporal_combined_existing.json
```

It matches each metadata item to a WAV file. It converts `laughter_events` into intervals.

The method raises an error for a missing WAV file. The later split stage assigns every YouSmile source to `test`.

## 14. Synthetic source loading methods

### `_audio_files(root)`

This method recursively finds supported audio files.

Supported extensions are WAV, FLAC, MP3, M4A, and OGG.

### `_environment_dataset_name(path)`

This method classifies an environment path as:

- `IRMAS`
- `ESC-50`
- `OtherEnvironment`

The classification uses folder names in the path.

### `load_environment_audio_paths(root)`

This method finds all environment audio files. It returns the file paths and a count for each dataset.

### `_is_laughter_file(path, laughter_root)`

This method excludes non-laughter VocalSound classes.

It accepts a file when the path or filename contains a laughter marker. It also accepts Laughterscape files below a `denoised` directory.

### `load_new_synthesis_sources(background_root, laughter_root=None)`

This method builds synthetic source records.

LJSpeech files become negative background sources. Each LJSpeech file represents one 7-second base example.

Laughter files become positive sources. The loader limits each laughter source to its first 10 seconds.

All synthetic sources use the `train` split. They remain separate from the real-data manifests.

## 15. Split assignment

### `assign_splits(sources, fold_id=0, seed=42)`

This method copies the source records before it changes their splits.

AMI uses group-based splitting:

1. One group becomes test data.
2. The next group becomes validation data.
3. All remaining groups become training data.

`fold_id` selects the AMI test group. The next group becomes the validation group.

AudioSet-Gillick uses a stratified split:

- 80 percent training
- 10 percent validation
- 10 percent test

Stratification keeps a similar positive and negative ratio in each split.

YouSmile always uses the test split.

The method shuffles the final source list with the fixed seed.

## 16. Duration validation and exclusion

### `validate_label_durations(sources, tolerance_sec=0.05)`

This method tests whether each label interval fits inside the audio duration.

It measures audio files with 16 worker threads. Parallel work reduces the time needed for MP3 duration probing.

A source is invalid when one of these conditions is true:

- A label starts before zero by more than 0.05 seconds.
- A label ends after the audio by more than 0.05 seconds.
- The measured audio duration is not positive.

The result contains every source row and a separate invalid-source list.

Negative annotation-only sources have no interval boundary to test. The method accepts their declared duration.

### `repair_label_durations(sources, duration_report)`

This method clips intervals to measured audio boundaries. It also updates source durations.

The main pipeline does not call this method. It remains in the module as an optional legacy operation.

### `exclude_invalid_sources(sources, duration_report)`

This is the active invalid-data policy.

The method removes each invalid source from the working source list. It does not delete raw audio or raw labels.

It records the excluded identifiers and counts in `label_duration_report.json`.

## 17. Real-window methods

### `_window_start_for_interval(source, interval)`

This method centers a 7-second window around one laughter interval.

It moves the window when a centered window would cross the start or end of the source.

### `_make_window(source, start, window_type, index)`

This method creates one `Window` record.

It calculates relative laughter intervals and 349 binary labels.

### `_is_clean_window(source, start)`

This method tests whether a candidate negative window contains laughter.

It rejects a window that overlaps laughter or the 0.2-second guard around laughter.

### `build_real_windows(sources)`

This method creates positive and negative windows.

For a positive source, it creates one centered window for each laughter interval.

For negative examples, it creates non-overlapping windows at 7-second steps. It keeps only clean windows.

AMI can provide negative windows from positive source recordings. This is safe because `_is_clean_window(...)` removes windows near laughter.

AudioSet-Gillick positive sources provide positive windows only. AudioSet-Gillick distractor sources provide negative windows.

## 18. Synthetic pool construction

### `build_synthetic_pools(sources, environment_paths=None)`

This method creates a dictionary that the synthetic sampler uses. It reads source records directly. It does not create 349-frame label arrays for every source.

The dictionary contains:

- Clean LJSpeech base windows with paths and start times
- Laughter source paths and intervals
- IRMAS and ESC-50 paths
- Counts for each pool
- Omine environment probabilities
- The random seed

Only synthetic training sources enter this pool.

## 19. Laughter episode extraction

### `split_nonsilent_segments(audio, top_db=40.0, min_silence_seconds=0.27)`

This method finds active audio regions.

It marks samples that are within 40 dB of the clip peak. It merges active regions when the silence between them is shorter than 0.27 seconds.

It removes active regions shorter than 0.3 seconds.

### `extract_first_laughter_episode(audio)`

This method keeps the first accepted active region.

It includes up to 0.1 seconds before the detected start. This lead-in reduces abrupt laughter starts.

The method returns an empty array when it finds no accepted region.

## 20. Laughter effect methods

### `_low_pass_filter(audio, cutoff_hz, rng)`

This method applies a fifth-order low-pass filter.

It returns the original audio if the clip is too short or the filter fails.

### `_pedalboard_effect(audio, effect)`

This method applies one Pedalboard effect.

It returns the original audio when Pedalboard is absent or an effect fails.

### `_change_speed(audio, speed)`

This method changes clip duration with interpolation.

A speed greater than 1 creates a shorter clip. A speed less than 1 creates a longer clip.

### `augment_laughter_clip(audio, rng)`

This method applies random laughter transformations.

The current rules are:

| Transformation | Probability or range |
|---|---|
| Loudness | Always, gain from 0.3 to 1.2 |
| Pitch shift | 50 percent when Pedalboard is available |
| Speed change | 50 percent |
| Reverb | 5 percent |
| Compression | 15 percent when Pedalboard is available |
| Low-pass filter | 5 percent |

The method returns the audio and a list of applied transformations.

## 21. IRMAS and ESC-50 methods

### `_environment_paths(environment_paths, dataset)`

This method filters environment paths by dataset name.

### `_load_environment_clip(path, max_seconds)`

This method loads an environment file from its start. It limits the loaded duration.

### `_change_pitch_and_speed_environment(audio, rng)`

This method applies optional pitch and speed changes to short environment fragments.

Each transformation has a 50 percent probability. Speed is limited to the range 0.75 to 2.0.

### `_insert_sound_fragment(...)`

This is the common overlay method for IRMAS and ESC-50.

It can do these operations:

1. Apply a fade to the fragment.
2. Apply a fragment volume value.
3. Reduce the base volume below the fragment.
4. Add the fragment to the base audio.
5. Clip the fragment when it crosses a base boundary.

The method mixes audio. It does not concatenate one file after another.

### `_add_short_irmas_fragment(base, paths, rng)`

This method selects a short IRMAS fragment.

It uses the `voi` subfolder when that folder is available. It limits the fragment to 3 seconds and applies the short-fragment effects.

The method permits part of the fragment to cross a window boundary. It keeps only the visible part.

### `_add_full_irmas_music(base, paths, rng)`

This method loads up to 20 seconds from an IRMAS file.

If the music is longer than 7 seconds, the method selects a random 7-second part. If it is shorter, the method inserts it at a random valid position.

The music gain is between 0.7 and 1.0.

The project currently has IRMAS training data only. The full-music branch uses this available IRMAS pool as a fallback.

### `_add_short_esc_fragment(...)`

This method selects one ESC-50 sound and places it inside a non-laughter region.

It applies optional pitch and speed changes. It also applies fades and reduces the background below the sound.

### `_add_sound_to_no_laughter_part(base, labels, esc_paths, rng)`

This method searches the sample-level label mask for continuous zero regions.

An eligible region must be longer than 5 seconds. Each eligible region has a 75 percent probability of receiving an ESC-50 fragment.

If no region is long enough, the sample receives no ESC-50 fragment. This behavior follows the reference procedure.

### `_amplify_quiet_sections(audio)`

This method finds quiet regions that last at least 0.27 seconds.

It increases these regions by a factor of up to 5. It uses 0.15-second gain transitions and then normalizes the signal.

### `augment_base_audio(audio, rng, environment_paths, stage, labels=None)`

This method controls base augmentation in two stages.

For `stage="before"`:

1. It selects IRMAS augmentation with probability 0.10.
2. It selects the short IRMAS branch with conditional probability 0.20.
3. Otherwise, it selects the full IRMAS branch.

For `stage="after"`:

1. It can add ESC-50 to a long non-laughter region.
2. It removes the signal mean.
3. It applies quantization with probability 0.02.
4. It applies reverb with probability 0.12.
5. It applies compression with probability 0.15.
6. It applies a low-pass filter with probability 0.08.
7. It amplifies quiet sections.

The method records each applied operation in metadata.

## 22. `SyntheticSampler`

### `SyntheticSampler.__init__(pool, seed=42)`

The constructor stores the pool and creates a NumPy random generator.

The fixed seed makes repeated runs produce the same sequence when the inputs do not change.

### `SyntheticSampler._choose_laughter(apply_augmentation=True)`

This method selects one laughter source and one interval.

It loads the interval, extracts the first accepted episode, and trims silence. It returns an empty clip when the result is shorter than 0.3 seconds.

If `apply_augmentation` is true, it calls `augment_laughter_clip(...)`.

The returned metadata contains the source identifier, interval, and transformation list.

### `SyntheticSampler._make_crowd_laughter()`

This method combines 5 to 30 laughter clips.

It places each clip near the one-second position. It applies compression and a low-pass filter to each component.

It trims silence from the mixed crowd. It limits a long result to a random duration between 3 and 6 seconds.

### `SyntheticSampler.sample(positive=True)`

This method creates one 7-second synthetic example.

The positive flow is:

```text
Select one LJSpeech base window
    |
    v
Apply pre-laughter IRMAS augmentation
    |
    v
Create a sample-level zero label mask
    |
    v
Select 1 to 4 laughter episodes
    |
    v
Use crowd laughter for 5 percent of selections
    |
    v
Place each laughter episode at a random position
    |
    v
Reduce the base volume below each episode
    |
    v
Add the laughter samples
    |
    v
Set the visible laughter labels to 1
    |
    v
Add eligible ESC-50 sounds and post effects
    |
    v
Normalize peaks above 1.0
    |
    v
Convert 112,000 sample labels to 349 frame labels
```

The method requests 1 to 4 episodes for positive output. This is an intentional project rule.

The Omine procedure permits zero laughter episodes. This project requires every positive file to contain laughter.

If all requested clips are unusable, the method retries up to 20 times. It raises an error instead of writing an all-zero positive file.

For a negative sample, the method skips laughter insertion. It still applies the applicable base augmentation.

## 23. Saving synthetic files

### `save_synthetic_dataset(pool, output_dir, num_positive=0, num_negative=0, seed=42)`

This method writes the final synthetic dataset.

It rejects negative requested counts. It also raises an error when a required base or laughter pool is empty.

The output structure is:

```text
NewSynteticLaughter/
    audio/
        synthetic_positive_000000.wav
        synthetic_positive_000001.wav
    labels/
        synthetic_positive_000000.json
        synthetic_positive_000001.json
    synthetic_manifest.jsonl
```

Each WAV file has these properties:

- Mono
- 16 kHz
- 7 seconds
- 112,000 samples
- Floating-point sample storage

Each label JSON contains:

- Audio path
- Sample rate
- Duration
- Number of samples
- Number of frames
- Frame times
- 349 binary labels
- Label type
- Laughter and augmentation metadata

The manifest also stores `positive_frames` and `num_laughter_episodes`.

## 24. Summary method

### `summarize(sources, windows, pools, synthetic_sources, duration_report)`

This method creates summary values for the completed preparation run.

It reports:

- Source counts for each dataset
- Positive and negative source counts
- Laughter interval counts
- Split counts
- Window counts
- Invalid and excluded source counts
- Synthetic pool counts
- Environment source counts
- Dataset roles in the experiment

## 25. Main preparation method

### `prepare_all(...)`

This method runs the complete preparation pipeline.

Its parameters are:

| Parameter | Meaning |
|---|---|
| `root` | Project root directory |
| `output_dir` | Optional artifact directory |
| `fold_id` | AMI test-fold selector |
| `new_synthesis_root` | LJSpeech or another background root |
| `new_synthesis_laughter_root` | Separate laughter source root |
| `environment_root` | IRMAS and ESC-50 root |
| `strict_label_duration` | Stop instead of excluding invalid sources |

The method performs these steps:

1. Resolve project and output paths.
2. Set Python and NumPy random seeds.
3. Load AMI, AudioSet-Gillick, and YouSmile.
4. Measure durations and test label boundaries.
5. Stop on invalid data when strict mode is active.
6. Exclude invalid sources in normal mode.
7. Assign train, validation, and test splits.
8. Create real 7-second windows.
9. Find the synthetic background, laughter, and environment roots.
10. Load LJSpeech and laughter sources.
11. Create synthetic base windows.
12. Build the synthetic pools.
13. Write source and window manifests.
14. Write the synthetic pool manifest.
15. Write the duration report.
16. Write the summary.

The method returns the prepared objects in memory. The notebook uses this return value for inspection and synthetic export.

## 26. Output artifacts

The default artifact directory is:

```text
artifacts/data_preparation/
```

The main files are:

| File | Purpose |
|---|---|
| `source_manifest.jsonl` | All valid real sources |
| `source_manifest_train.jsonl` | Real training sources |
| `source_manifest_validation.jsonl` | Real validation sources |
| `source_manifest_test.jsonl` | Real test sources |
| `real_window_manifest.jsonl` | All real 7-second windows |
| `real_window_manifest_train.jsonl` | Real training windows |
| `real_window_manifest_validation.jsonl` | Real validation windows |
| `real_window_manifest_test.jsonl` | Real test windows |
| `synthetic_source_manifest.jsonl` | LJSpeech and laughter source records |
| `synthetic_base_window_manifest.jsonl` | LJSpeech base windows |
| `synthetic_pool_manifest.json` | Pools and synthesis rules |
| `label_duration_report.json` | Duration measurements and exclusions |
| `summary.json` | Counts and preparation configuration |

## 27. Data leakage controls

The module uses these controls:

- AMI splits use meeting groups.
- AudioSet-Gillick uses source-level splitting.
- YouSmile is test only.
- Synthetic data is training only.
- Invalid sources are removed before split and window creation.
- A source never moves between splits after assignment.

## 28. Label alignment rules

The module keeps audio and labels aligned in three ways.

First, it measures real audio duration before window creation. It excludes labels that exceed the measured boundary.

Second, it converts source intervals to window-relative intervals. It clips intervals at the 7-second window boundaries.

Third, synthetic labels come from exact insertion sample positions. The labels do not depend on a second laughter detector.

## 29. Known differences from the Omine setup

The project follows the Omine synthesis order and probabilities where the available data permits it. These differences remain:

1. LJSpeech replaces the original base-audio datasets.
2. The project uses IRMAS training data for the full-music fallback because IRMAS test data is absent.
3. Positive synthetic files use 1 to 4 laughter episodes. The paper permits 0 to 4 episodes.
4. The project saves synthetic audio before training. The reference implementation creates data dynamically during training.

These differences must appear in the experiment report. They affect reproducibility and comparison claims.

## 30. Example use

```python
from pathlib import Path
import importlib.util
import sys

project_root = Path(r"D:\ANDREW_BACKUP\SSP Project")
sys.path.insert(0, str(project_root))
module_path = project_root / "notebooks" / "laughter_data_preparation.py"

spec = importlib.util.spec_from_file_location("laughter_prep", module_path)
prep = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prep
spec.loader.exec_module(prep)

artifacts = prep.prepare_all(
    project_root,
    new_synthesis_root=project_root / "LJSpeech-1.1",
    new_synthesis_laughter_root=project_root
    / "Environment_and_Laughter_Data"
    / "laughter",
    environment_root=project_root
    / "Environment_and_Laughter_Data"
    / "environment noise",
)

result = prep.save_synthetic_dataset(
    artifacts["pools"],
    project_root / "NewSynteticLaughter",
    num_positive=100,
    num_negative=0,
    seed=42,
)

print(result)
```

## 31. Recommended inspection before training

Before training, make sure that these conditions are true:

1. `label_duration_report.json` contains the expected exclusions.
2. No excluded source appears in a source or window manifest.
3. YouSmile appears only in the test manifests.
4. Every synthetic positive row has `positive_frames > 0`.
5. Every synthetic positive row has `num_laughter_episodes > 0`.
6. Every saved synthetic WAV is 7 seconds and 16 kHz.
7. Training code reads only training manifests.
8. Validation code reads only validation manifests.
9. Final evaluation code reads the three real test datasets.

