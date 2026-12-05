# ProjectSSP training run report

Compiled 2026-12-03. Updated 2026-12-05.

## Summary

The report covers 10 Wav2Vec2 laughter segmentation runs with saved results.

At a test threshold of 0.5, the original five-epoch weighted BCE run has the highest overall frame F1 (0.448569). The balanced data run at 5e-6 has the highest YouSmile frame F1 (0.372129). At 0.6, the balanced data run at 1e-5 leads the new runs on both measures (0.438247 overall and 0.348210 on YouSmile).

The 80/10/10 run scored 0.476947 frame F1 and 0.695255 window F1 at a threshold of 0.8 on the combined test with YouSmile.

This report summarizes the run configurations and results. To use a saved model or resume from a checkpoint, keep the corresponding binary files.

## Runs

| Run directory | Run label / observed setup | Steps | Completed epochs | Best validation F1 and step | Test thresholds saved |
|---|---|---:|---:|---:|---|
| `real-last4` | Real-only baseline label; capped at 2,500 optimizer steps. | 2500 | 1.926040 | 0.702461 at step 500 | 0.5, 0.7 |
| `last4-threshold` | Threshold-focused real-only run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.768831 at step 2250 | 0.5 |
| `last4-threshold-bce-pos_weight` | Positive-weighted BCE variant by run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.749380 at step 2250 | 0.5, 0.8, 0.9 |
| `last4-threshold-bce-pos_weight-5epoch` | Positive-weighted BCE variant by run label; five full epochs. | 6490 | 5.000000 | 0.790576 at step 4250 | 0.5, 0.7 |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 2:1 negative to positive (inferred) | 4440 | 5.000000 | 0.747619 at step 3500 | 0.6 |
| `last4-threshold-bce-pos_weight-balanced_data` | 1:1 negative to positive (inferred) | 2960 | 5.000000 | 0.679487 at step 2750 | 0.5, 0.6 |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 1:1 negative to positive (inferred) | 2960 | 5.000000 | 0.701299 at step 1500 | 0.6 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 1:1 negative to positive (inferred) | 2960 | 5.000000 | 0.672340 at step 250 | 0.6, 0.8 |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 1:1 negative to positive (inferred) | 4736 | 8.000000 | 0.672340 at step 250 | 0.8 |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` | 80/10/10 split | 10280 | 5.000000 | 0.731844 at step 8250 | 0.8 |

The training manifest path is not stored in `training_args.bin`. For the first four runs, saved epochs and steps match the current real training manifest: 6,493 windows, batch size 5, `dataloader_drop_last=true`, 1,298 full batches per epoch, and 2,500 / 1,298 = 1.92604 epochs. The five-epoch run completed 6,490 steps. This strongly indicates these four runs used the real training manifest without the 100-window synthetic manifest; this is inferred from saved run state and current manifest counts, not a saved command line.

## Data manifests

| Role | Path | Windows | Dataset counts |
|---|---|---:|---|
| Training | `artifacts/data_preparation/real_window_manifest_train.jsonl` | 6493 | AMI: 4873, AudioSet-Gillick: 1620 |
| Validation | `artifacts/data_preparation/real_window_manifest_validation.jsonl` | 1334 | AMI: 1129, AudioSet-Gillick: 205 |
| Test | `artifacts/data_preparation/real_window_manifest_test.jsonl` | [See counts](#test-dataset-counts) | [See counts](#test-dataset-counts) |
| Synthetic candidate (not indicated by the saved step counts) | `data/NewSynteticLaughter/synthetic_manifest.jsonl` | 100 | NewSynthesis: 100 |
| Training (2:1 negative to positive) | `artifacts/data_preparation/real_window_manifest_train_2neg_1pos.jsonl` | 4443 | AMI: 2823, AudioSet-Gillick: 1620 |
| Training (1:1 negative to positive) | `artifacts/data_preparation/real_window_manifest_train_1neg_1pos.jsonl` | 2962 | AMI: 1342, AudioSet-Gillick: 1620 |
| Training (80/10/10) | `artifacts/data_preparation/balanced_80_10_10/real_window_manifest_train.jsonl` | 10,280 | AMI: 6,831, AudioSet-Gillick: 3,449 |
| Validation (80/10/10) | `artifacts/data_preparation/balanced_80_10_10/real_window_manifest_validation.jsonl` | 1,285 | AMI: 1,129, AudioSet-Gillick: 156 |
| Test (balanced split plus YouSmile) | `artifacts/data_preparation/balanced_80_10_10/real_window_manifest_test_with_yousmile.jsonl` | [See counts](#balanced-test-with-yousmile) | [See counts](#balanced-test-with-yousmile) |

Test scoring uses all valid frames and does not drop the final partial batch. Training arguments record `dataloader_drop_last=true`; the 1,334-window validation manifest therefore loses its final four windows in each pass.

## Model and training configuration

All run `config.json` files describe `Wav2Vec2ForAudioFrameClassification`: 24 encoder layers, hidden size 1,024, and one `laughter` output label. The feature extractor expects 16 kHz audio. Training code loads the laughter model/head from `omine-me/LaughterSegmentation` at revision `cb10e3920766372f06bbd9657724f24dc39fa3e4` and the XLSR-53 English backbone configuration and feature extractor from `jonatasgrosman/wav2vec2-large-xlsr-53-english` at revision `569a6236e92bd5f7652a0420bfe9bb94c5664080`.

`train_last_n_layers=4` trains encoder blocks 21–24 and the classifier. The feature encoder and earlier Transformer blocks are frozen. The loss combines binary cross-entropy (BCE) with Dice loss. The December 3 source used a positive class weight of 2.0. The December 4 source uses 1.0. Run names identify the loss variants. The training arguments omit the custom weight.

### Saved settings for the original runs

| Setting | Saved value |
|---|---|
| `seed` | `42` |
| `train_last_n_layers` | `4` |
| `per_device_train_batch_size` | `5` |
| `per_device_eval_batch_size` | `5` |
| `gradient_accumulation_steps` | `1` |
| `learning_rate` | `5e-06` |
| `optim` | `OptimizerNames.ADAMW_TORCH` |
| `adam_epsilon` | `1e-06` |
| `weight_decay` | `0.0` |
| `lr_scheduler_type` | `SchedulerType.LINEAR` |
| `warmup_steps` | `0` |
| `fp16 / bf16` | `True / False` |
| `eval_strategy / eval_steps` | `steps / 250` |
| `save_strategy / save_steps / save_total_limit` | `steps / 250 / 1` |
| `logging_steps` | `100` |
| `metric_for_best_model / greater_is_better` | `f1 / True` |
| `load_best_model_at_end` | `False` |
| `ignore_data_skip` | `True` |
| `dataloader_drop_last` | `True` |
| `gradient_checkpointing` | `False` |
| `resume_from_checkpoint` | `None` |

Per-run settings: the first three runs have `max_steps=2500` and `num_train_epochs=5.0` (the step cap stops them at about 1.926 epochs). The original five-epoch run has `max_steps=-1` and `num_train_epochs=5.0`. All four saved `load_best_model_at_end=false`, `save_total_limit=1`, and `resume_from_checkpoint=null`.

Each run records a final model and the checkpoint with the best validation F1. The test reports give the run directory in `model_dir`. The file name `test_results_best_model.json` suggests a checkpoint test. The file gives no checkpoint step.

The saved validation metric is window-level detection F1. The December 3 source used a cutoff of 0.7. The December 4 source uses 0.6. The exact historical source revision and metric cutoff are not embedded in `training_args.bin`.

### Saved settings for the December 4 runs

The new runs use the settings above except for the values in this table. The validation and test summaries use the best model that the Trainer restored at the end.

| Run | Inferred training ratio (negative to positive) | Learning rate | Epochs | Max steps | Load best model at end | Original output directory |
|---|---|---:|---:|---:|---|---|
| `last4-threshold-bce-pos_weight-2neg-1pos` | 2:1 | 5e-06 | 5 | -1 | true | `output/last4-threshold-bce-pos_weight-5epoch` |
| `last4-threshold-bce-pos_weight-balanced_data` | 1:1 | 5e-06 | 5 | -1 | true | `output/last4-threshold-bce-pos_weight-balanced_data` |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 1:1 | 1e-05 | 5 | -1 | true | `output/last4-threshold-bce-pos_weight-balanced_data-lr1e-5` |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 1:1 | 5e-06 | 5 | -1 | true | `output/last4-threshold0.6-balanced_data-bce_pos1.0` |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 1:1 | 5e-06 | 8 | -1 | true | `output/last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` |

The ratios follow the run names and the number of full batches per epoch. The 2:1 run has 888 steps per epoch. The 1:1 runs have 592 steps per epoch.

### Saved settings for the December 5 run

The `last4-threshold0.7-balanced_data811-bce_pos1.0` run uses the same saved training settings as the five-epoch `last4-threshold0.6-balanced_data-bce_pos1.0` run, with its own output directory.
The run completed 10,280 steps in five epochs at a learning rate of 5e-6. The Trainer restored checkpoint 8,250.
The run name and current source indicate a validation cutoff of 0.7 and a BCE positive weight of 1.0. The saved test cutoff is 0.8.

The PowerShell command for this run specifies the 80/10/10 training and validation manifests. The combined test uses the AMI and AudioSet-Gillick test windows from the same split and adds the distinct YouSmile windows. The three manifests share zero source IDs, audio paths, or recording groups.

The original test result is invalid as a held-out score. That test shared 121 source IDs and 1,434 distinct audio windows with training. It also shared 11 source IDs and 15 distinct audio windows with validation. The archived frame F1 was 0.382549. [Invalid result](output/last4-threshold0.7-balanced_data811-bce_pos1.0/test_results_original_invalid.json)

## Training dataset metrics

`train_results.json` gives the loss and runtime for each run.

| Run | Training loss | Training runtime (s) |
|---|---:|---:|
| `real-last4` | 1.045313 | 1032.8183 |
| `last4-threshold` | 1.045317 | 1094.0181 |
| `last4-threshold-bce-pos_weight` | 1.120852 | 1410.0105 |
| `last4-threshold-bce-pos_weight-5epoch` | 1.111917 | 2794.4940 |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 1.145358 | 2138.2789 |
| `last4-threshold-bce-pos_weight-balanced_data` | 1.189245 | 1458.4080 |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 1.175818 | 1423.7639 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 1.050902 | 1489.7201 |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 1.044581 | 1931.2389 |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` | 1.033508 | 5451.4801 |

## Validation dataset metrics

`eval_results.json` gives the final validation metrics for each run.
`trainer_state.json` gives the best validation F1 and its checkpoint step.
Accuracy, precision, recall, and F1 use one decision per window.

| Run | Final validation loss | Final validation accuracy | Final validation precision | Final validation recall | Final validation F1 | Best checkpoint step / validation F1 |
|---|---:|---:|---:|---:|---:|---:|
| `real-last4` | 1.024362 | 0.898496 | 0.582418 | 0.883333 | 0.701987 | 500 / 0.702461 |
| `last4-threshold` | 1.024360 | 0.932331 | 0.720588 | 0.816667 | 0.765625 | 2250 / 0.768831 |
| `last4-threshold-bce-pos_weight` | 1.066939 | 0.924060 | 0.677130 | 0.838889 | 0.749380 | 2250 / 0.749380 |
| `last4-threshold-bce-pos_weight-5epoch` | 1.060068 | 0.937594 | 0.736585 | 0.838889 | 0.784416 | 4250 / 0.790576 |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 1.067241 | 0.920301 | 0.654167 | 0.872222 | 0.747619 | 3500 / 0.747619 |
| `last4-threshold-bce-pos_weight-balanced_data` | 1.084065 | 0.887218 | 0.552083 | 0.883333 | 0.679487 | 2750 / 0.679487 |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 1.083630 | 0.896241 | 0.574468 | 0.900000 | 0.701299 | 1500 / 0.701299 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 1.038672 | 0.884211 | 0.544828 | 0.877778 | 0.672340 | 250 / 0.672340 |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 1.038756 | 0.884211 | 0.544828 | 0.877778 | 0.672340 | 250 / 0.672340 |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` | 1.022176 | 0.925292 | 0.639024 | 0.856209 | 0.731844 | 8250 / 0.731844 |

## Test dataset metrics

The evaluator scores a window positive if any valid frame exceeds the selected laughter probability threshold. Window-level metrics compare that decision with whether the window contains any labeled laughter. Frame-level metrics compare valid frame predictions and labels. Padded or ignored frames are excluded.

The table includes test results with YouSmile. The original and combined manifests contain different windows. Use the same manifest to compare model scores.

| Run | Threshold | Overall test window F1 | Overall test frame F1 | YouSmile test window F1 | YouSmile test frame F1 | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| [Published Omine baseline](#published-omine-baseline) | 0.5 | 0.6103 | 0.4128 | 0.5372 | 0.2842 | — |
| [Published Omine baseline](#published-omine-baseline) | 0.7 | 0.6101 | 0.3986 | 0.5130 | 0.2641 | — |
| [Published Omine baseline](#published-omine-baseline) | 0.8 | 0.6127 | 0.3878 | 0.4981 | 0.2502 | — |
| `real-last4` | 0.5 | 0.620328 | 0.429091 | 0.539855 | 0.296598 | 1.177884 |
| `real-last4` | 0.7 | 0.630356 | 0.395855 | 0.480620 | 0.229322 | 1.359999 |
| `last4-threshold` | 0.5 | 0.620328 | 0.429127 | 0.539855 | 0.296524 | 1.177860 |
| `last4-threshold-bce-pos_weight` | 0.5 | 0.611644 | 0.434931 | 0.545781 | 0.327089 | 1.341865 |
| `last4-threshold-bce-pos_weight` | 0.8 | 0.625095 | 0.383619 | 0.453280 | 0.201275 | 1.179813 |
| `last4-threshold-bce-pos_weight` | 0.9 | 0.551426 | 0.293580 | 0.290749 | 0.101334 | 1.179813 |
| `last4-threshold-bce-pos_weight-5epoch` | 0.5 | 0.642393 | 0.448569 | 0.578947 | 0.333515 | 1.324111 |
| `last4-threshold-bce-pos_weight-5epoch` | 0.7 | 0.644737 | 0.420552 | 0.492308 | 0.250384 | 1.324111 |
| `last4-threshold-bce-pos_weight-5epoch` (`test_results_best_model.json`) | 0.7 | 0.640177 | 0.416515 | 0.487427 | 0.243771 | 1.332630 |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 0.6 | 0.622423 | 0.435904 | 0.556150 | 0.310099 | 1.302898 |
| `last4-threshold-bce-pos_weight-balanced_data` | 0.5 | 0.592000 | 0.429770 | 0.614094 | 0.372129 | 1.283360 |
| `last4-threshold-bce-pos_weight-balanced_data` | 0.6 | 0.603706 | 0.431752 | 0.593482 | 0.339709 | 1.283360 |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 0.6 | 0.610614 | 0.438247 | 0.605442 | 0.348210 | 1.275790 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 0.6 | 0.612694 | 0.409966 | 0.545126 | 0.283662 | 1.172715 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 0.8 | 0.613445 | 0.369477 | 0.491429 | 0.230486 | 1.172715 |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 0.8 | 0.613875 | 0.369032 | 0.492366 | 0.229893 | 1.172207 |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` (balanced test with YouSmile) | 0.8 | 0.695255 | 0.476947 | 0.573529 | 0.265685 | 1.092570 |

### Test dataset counts

The original test manifest is `artifacts/data_preparation/real_window_manifest_test.jsonl`.

| Corpus | Windows | Valid frames | Positive frames |
|---|---:|---:|---:|
| overall | 2,613 | 911,299 | 73,633 |
| AMI | 1,282 | 447,418 | 15,526 |
| AudioSet-Gillick | 215 | 74,397 | 20,126 |
| YouSmile | 1,116 | 389,484 | 37,981 |

### Balanced test with YouSmile

The combined test includes the AMI and AudioSet-Gillick test windows from the 80/10/10 split and one row for each distinct YouSmile window. The original YouSmile rows include 11 exact duplicates. YouSmile appears only in the test set. With YouSmile included, the full dataset uses approximately 73.7/9.2/17.1 by manifest row count.

| Corpus | Windows | Valid frames | Positive frames |
|---|---:|---:|---:|
| overall | 2,390 | 834,085 | 75,095 |
| AMI | 936 | 326,664 | 4,191 |
| AudioSet-Gillick | 349 | 121,776 | 34,069 |
| YouSmile | 1,105 | 385,645 | 36,835 |

### Test metrics by corpus

#### Published Omine baseline

The evaluation used the published `omine-me/LaughterSegmentation` checkpoint on the same test manifest. [Evaluation notebook](notebooks/evaluate_omine_laughter.ipynb)

##### Threshold 0.5

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.7708 | 0.5863 | 0.6364 | 0.6103 | 0.9132 | 0.4550 | 0.3778 | 0.4128 |
| AMI | 0.7488 | 0.4008 | 0.8839 | 0.5515 | 0.9243 | 0.2402 | 0.5466 | 0.3338 |
| AudioSet-Gillick | 0.8977 | 0.9044 | 0.9318 | 0.9179 | 0.8315 | 0.7098 | 0.6377 | 0.6718 |
| YouSmile | 0.7715 | 0.8706 | 0.3885 | 0.5372 | 0.9160 | 0.8401 | 0.1710 | 0.2842 |

##### Threshold 0.7

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.7784 | 0.6056 | 0.6147 | 0.6101 | 0.9161 | 0.4739 | 0.3440 | 0.3986 |
| AMI | 0.7699 | 0.4227 | 0.8661 | 0.5681 | 0.9309 | 0.2526 | 0.5060 | 0.3370 |
| AudioSet-Gillick | 0.8977 | 0.9167 | 0.9167 | 0.9167 | 0.8319 | 0.7461 | 0.5740 | 0.6488 |
| YouSmile | 0.7652 | 0.8790 | 0.3622 | 0.5130 | 0.9153 | 0.8623 | 0.1559 | 0.2641 |

##### Threshold 0.8

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.7857 | 0.6248 | 0.6011 | 0.6127 | 0.9177 | 0.4858 | 0.3227 | 0.3878 |
| AMI | 0.7894 | 0.4465 | 0.8571 | 0.5872 | 0.9350 | 0.2622 | 0.4813 | 0.3395 |
| AudioSet-Gillick | 0.8884 | 0.9154 | 0.9015 | 0.9084 | 0.8292 | 0.7638 | 0.5338 | 0.6284 |
| YouSmile | 0.7616 | 0.8859 | 0.3465 | 0.4981 | 0.9147 | 0.8730 | 0.1460 | 0.2502 |

#### `real-last4` — test_results.json (threshold 0.5)

Test runtime: 139.0167 seconds; samples/second: 18.796; steps/second: 3.762.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.778416 | 0.600254 | 0.641791 | 0.620328 | 0.912233 | 0.452237 | 0.408200 | 0.429091 |
| AMI | 0.762090 | 0.415094 | 0.883929 | 0.564907 | 0.922663 | 0.241825 | 0.575422 | 0.340537 |
| AudioSet-Gillick | 0.906977 | 0.900000 | 0.954545 | 0.926471 | 0.826619 | 0.669465 | 0.709282 | 0.688798 |
| YouSmile | 0.772401 | 0.871345 | 0.391076 | 0.539855 | 0.916605 | 0.835530 | 0.180301 | 0.296598 |

#### `real-last4` — test_results_0.7threshold.json (threshold 0.7)

Test runtime: 80.256 seconds; samples/second: 32.558; steps/second: 6.517.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.805205 | 0.678125 | 0.588874 | 0.630356 | 0.920735 | 0.515229 | 0.321391 | 0.395855 |
| AMI | 0.829953 | 0.508021 | 0.848214 | 0.635452 | 0.940483 | 0.280356 | 0.456396 | 0.347344 |
| AudioSet-Gillick | 0.893023 | 0.916031 | 0.909091 | 0.912548 | 0.838999 | 0.771528 | 0.575176 | 0.659038 |
| YouSmile | 0.759857 | 0.918519 | 0.325459 | 0.480620 | 0.913663 | 0.885173 | 0.131724 | 0.229322 |

#### `last4-threshold` — test_results.json (threshold 0.5)

Test runtime: 135.3261 seconds; samples/second: 19.309; steps/second: 3.865.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.778416 | 0.600254 | 0.641791 | 0.620328 | 0.912243 | 0.452299 | 0.408214 | 0.429127 |
| AMI | 0.762090 | 0.415094 | 0.883929 | 0.564907 | 0.922683 | 0.241856 | 0.575293 | 0.340546 |
| AudioSet-Gillick | 0.906977 | 0.900000 | 0.954545 | 0.926471 | 0.826646 | 0.669448 | 0.709530 | 0.688907 |
| YouSmile | 0.772401 | 0.871345 | 0.391076 | 0.539855 | 0.916600 | 0.835489 | 0.180248 | 0.296524 |

#### `last4-threshold-bce-pos_weight` test_results0.5thres.json (threshold 0.5)

Test runtime: 121.3926 seconds; samples/second: 21.525; steps/second: 4.308.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.767700 | 0.578692 | 0.648575 | 0.611644 | 0.904959 | 0.418523 | 0.452677 | 0.434931 |
| AMI | 0.740250 | 0.392079 | 0.883929 | 0.543210 | 0.909581 | 0.220333 | 0.632487 | 0.326816 |
| AudioSet-Gillick | 0.902326 | 0.882759 | 0.969697 | 0.924188 | 0.810261 | 0.618121 | 0.781328 | 0.690208 |
| YouSmile | 0.773297 | 0.863636 | 0.398950 | 0.545781 | 0.917737 | 0.808367 | 0.205024 | 0.327089 |

#### `last4-threshold-bce-pos_weight` test_resultsthres 0.8.json (threshold 0.8)

Test runtime is 79.8663 seconds. The rate is 32.717 samples and 6.548 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.811328 | 0.711073 | 0.557666 | 0.625095 | 0.921448 | 0.524104 | 0.302527 | 0.383619 |
| AMI | 0.850234 | 0.548485 | 0.808036 | 0.653430 | 0.943212 | 0.287831 | 0.431727 | 0.345391 |
| AudioSet-Gillick | 0.879070 | 0.920635 | 0.878788 | 0.899225 | 0.839120 | 0.783840 | 0.559624 | 0.653022 |
| YouSmile | 0.753584 | 0.934426 | 0.299213 | 0.453280 | 0.912174 | 0.889393 | 0.113478 | 0.201275 |


#### `last4-threshold-bce-pos_weight` test_results.json (threshold 0.9)

Test runtime is 121.1975 seconds. The rate is 21.56 samples and 4.315 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.801378 | 0.759524 | 0.432836 | 0.551426 | 0.923105 | 0.569612 | 0.197751 | 0.293580 |
| AMI | 0.874415 | 0.631799 | 0.674107 | 0.652268 | 0.954526 | 0.326419 | 0.291897 | 0.308194 |
| AudioSet-Gillick | 0.832558 | 0.944444 | 0.772727 | 0.850000 | 0.817936 | 0.850165 | 0.396949 | 0.541205 |
| YouSmile | 0.711470 | 0.904110 | 0.173228 | 0.290749 | 0.907100 | 0.893953 | 0.053711 | 0.101334 |


#### `last4-threshold-bce-pos_weight-5epoch` — test_results.json (threshold 0.5)

Test runtime: 80.6795 seconds; samples/second: 32.387; steps/second: 6.482.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.789514 | 0.616729 | 0.670285 | 0.642393 | 0.909983 | 0.444103 | 0.453126 | 0.448569 |
| AMI | 0.774571 | 0.429806 | 0.888393 | 0.579330 | 0.918381 | 0.238879 | 0.618446 | 0.344639 |
| AudioSet-Gillick | 0.902326 | 0.872483 | 0.984848 | 0.925267 | 0.815100 | 0.626069 | 0.785899 | 0.696938 |
| YouSmile | 0.784946 | 0.873016 | 0.433071 | 0.578947 | 0.918461 | 0.821802 | 0.209210 | 0.333515 |

#### `last4-threshold-bce-pos_weight-5epoch` — test_results0.7threshold.json (threshold 0.7)

Test runtime: 85.2819 seconds; samples/second: 30.64; steps/second: 6.133.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.814007 | 0.698891 | 0.598372 | 0.644737 | 0.920659 | 0.513002 | 0.356335 | 0.420552 |
| AMI | 0.843214 | 0.532213 | 0.848214 | 0.654045 | 0.939428 | 0.284008 | 0.490146 | 0.359632 |
| AudioSet-Gillick | 0.902326 | 0.911111 | 0.931818 | 0.921348 | 0.838864 | 0.725755 | 0.649955 | 0.685767 |
| YouSmile | 0.763441 | 0.920863 | 0.335958 | 0.492308 | 0.914723 | 0.876719 | 0.146047 | 0.250384 |

#### `last4-threshold-bce-pos_weight-5epoch` — test_results_best_model.json (threshold 0.7)

Test runtime: 114.8934 seconds; samples/second: 22.743; steps/second: 4.552.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.812859 | 0.699357 | 0.590231 | 0.640177 | 0.920848 | 0.515024 | 0.349639 | 0.416515 |
| AMI | 0.843994 | 0.533898 | 0.843750 | 0.653979 | 0.940007 | 0.284523 | 0.481193 | 0.357601 |
| AudioSet-Gillick | 0.888372 | 0.909091 | 0.909091 | 0.909091 | 0.839590 | 0.732674 | 0.640863 | 0.683700 |
| YouSmile | 0.762545 | 0.926471 | 0.330709 | 0.487427 | 0.914361 | 0.877571 | 0.141544 | 0.243771 |

#### `last4-threshold-bce-pos_weight-2neg-1pos` test_results.json (threshold 0.6)

Test runtime is 88.0261 seconds. The rate is 29.684 samples and 5.941 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.775737 | 0.592638 | 0.655360 | 0.622423 | 0.912659 | 0.455823 | 0.417652 | 0.435904 |
| AMI | 0.753510 | 0.405738 | 0.883929 | 0.556180 | 0.922705 | 0.242772 | 0.579222 | 0.342141 |
| AudioSet-Gillick | 0.902326 | 0.877551 | 0.977273 | 0.924731 | 0.827103 | 0.666529 | 0.722200 | 0.693249 |
| YouSmile | 0.776882 | 0.866667 | 0.409449 | 0.556150 | 0.917460 | 0.838459 | 0.190227 | 0.310099 |

#### `last4-threshold-bce-pos_weight-balanced_data` test_results0.5.json (threshold 0.5)

Test runtime is 84.768 seconds. The rate is 30.825 samples and 6.17 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.726751 | 0.511352 | 0.702849 | 0.592000 | 0.896294 | 0.386680 | 0.483669 | 0.429770 |
| AMI | 0.639626 | 0.315789 | 0.910714 | 0.468966 | 0.891249 | 0.191351 | 0.661471 | 0.296834 |
| AudioSet-Gillick | 0.897674 | 0.861842 | 0.992424 | 0.922535 | 0.805221 | 0.606453 | 0.797526 | 0.688988 |
| YouSmile | 0.793907 | 0.851163 | 0.480315 | 0.614094 | 0.919486 | 0.776747 | 0.244675 | 0.372129 |

#### `last4-threshold-bce-pos_weight-balanced_data` test_results.json (threshold 0.6)

Test runtime is 83.3673 seconds. The rate is 31.343 samples and 6.273 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.746269 | 0.539530 | 0.685210 | 0.603706 | 0.906308 | 0.423336 | 0.440509 | 0.431752 |
| AMI | 0.683307 | 0.344710 | 0.901786 | 0.498765 | 0.909666 | 0.215850 | 0.608914 | 0.318719 |
| AudioSet-Gillick | 0.906977 | 0.878378 | 0.984848 | 0.928571 | 0.821579 | 0.650210 | 0.736858 | 0.690828 |
| YouSmile | 0.787634 | 0.856436 | 0.454068 | 0.593482 | 0.918636 | 0.814142 | 0.214634 | 0.339709 |

#### `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` test_results.json (threshold 0.6)

Test runtime is 88.4498 seconds. The rate is 29.542 samples and 5.913 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.750096 | 0.544681 | 0.694708 | 0.610614 | 0.907810 | 0.431640 | 0.445059 | 0.438247 |
| AMI | 0.687988 | 0.349315 | 0.910714 | 0.504950 | 0.911910 | 0.221291 | 0.610782 | 0.324877 |
| AudioSet-Gillick | 0.902326 | 0.872483 | 0.984848 | 0.925267 | 0.823151 | 0.652769 | 0.739789 | 0.693560 |
| YouSmile | 0.792115 | 0.859903 | 0.467192 | 0.605442 | 0.919270 | 0.818616 | 0.221137 | 0.348210 |

#### `last4-threshold0.6-balanced_data-bce_pos1.0` test_results-threshold0.6.json (threshold 0.6)

Test runtime is 85.8736 seconds. The rate is 30.428 samples and 6.09 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.771144 | 0.586121 | 0.641791 | 0.612694 | 0.914117 | 0.460754 | 0.369264 | 0.409966 |
| AMI | 0.747270 | 0.399598 | 0.888393 | 0.551247 | 0.925977 | 0.242740 | 0.534587 | 0.333876 |
| AudioSet-Gillick | 0.897674 | 0.904412 | 0.931818 | 0.917910 | 0.832749 | 0.724033 | 0.616864 | 0.666166 |
| YouSmile | 0.774194 | 0.872832 | 0.396325 | 0.545126 | 0.916035 | 0.843978 | 0.170480 | 0.283662 |

#### `last4-threshold0.6-balanced_data-bce_pos1.0` test_results.json (threshold 0.8)

Test runtime is 82.9145 seconds. The rate is 31.514 samples and 6.308 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.788749 | 0.633864 | 0.594301 | 0.613445 | 0.919537 | 0.503598 | 0.291771 | 0.369477 |
| AMI | 0.796412 | 0.455847 | 0.852679 | 0.594090 | 0.940322 | 0.274797 | 0.439134 | 0.338052 |
| AudioSet-Gillick | 0.888372 | 0.921875 | 0.893939 | 0.907692 | 0.825020 | 0.792318 | 0.478635 | 0.596766 |
| YouSmile | 0.760753 | 0.895833 | 0.338583 | 0.491429 | 0.913714 | 0.884223 | 0.132514 | 0.230486 |

#### `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` test_results.json (threshold 0.8)

Test runtime is 85.6096 seconds. The rate is 30.522 samples and 6.109 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.789131 | 0.634783 | 0.594301 | 0.613875 | 0.919574 | 0.504009 | 0.291079 | 0.369032 |
| AMI | 0.796412 | 0.455847 | 0.852679 | 0.594090 | 0.940427 | 0.275010 | 0.438039 | 0.337888 |
| AudioSet-Gillick | 0.888372 | 0.921875 | 0.893939 | 0.907692 | 0.825006 | 0.793169 | 0.477691 | 0.596273 |
| YouSmile | 0.761649 | 0.902098 | 0.338583 | 0.492366 | 0.913683 | 0.884385 | 0.132119 | 0.229893 |

#### `last4-threshold0.7-balanced_data811-bce_pos1.0` balanced test with YouSmile (threshold 0.8)

Test runtime was 78.7522 seconds. [Combined test result](output/last4-threshold0.7-balanced_data811-bce_pos1.0/test_results_with_yousmile.json)

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.860251 | 0.807203 | 0.610577 | 0.695255 | 0.933476 | 0.816381 | 0.336880 | 0.476947 |
| AMI | 0.941239 | 0.473118 | 0.880000 | 0.615385 | 0.988444 | 0.544674 | 0.605106 | 0.573302 |
| AudioSet-Gillick | 0.865330 | 0.882927 | 0.887255 | 0.885086 | 0.836676 | 0.857539 | 0.499134 | 0.630995 |
| YouSmile | 0.790045 | 0.896552 | 0.421622 | 0.573529 | 0.917481 | 0.885420 | 0.156292 | 0.265685 |

At a test threshold of 0.8, the five- and eight-epoch runs have similar overall frame F1 (0.369477 and 0.369032). Both restored their best validation model from step 250.

At threshold 0.7, both final models with paired 0.5/0.7 test results gain a small amount of overall window F1 while losing overall frame recall and frame F1. For the five-epoch run, YouSmile frame F1 changes from 0.333515 at 0.5 to 0.250384 at 0.7. This comparison is descriptive and does not establish which cutoff is best for deployment.

## Loss during each run

The table gives the first and last loss values in each run log.
The training values are averages over the batches in each log interval.

| Run | First training loss | Last training loss | First validation loss | Last validation loss |
|---|---:|---:|---:|---:|
| `real-last4` | 1.044776 (step 100) | 1.042231 (step 2,500) | 1.031416 (step 250) | 1.024362 (step 2,500) |
| `last4-threshold` | 1.044776 (step 100) | 1.042249 (step 2,500) | 1.031416 (step 250) | 1.024360 (step 2,500) |
| `last4-threshold-bce-pos_weight` | 1.146696 (step 100) | 1.116117 (step 2,500) | 1.078524 (step 250) | 1.066939 (step 2,500) |
| `last4-threshold-bce-pos_weight-5epoch` | 1.146601 (step 100) | 1.088297 (step 6,400) | 1.078104 (step 250) | 1.060068 (step 6,490) |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 1.212640 (step 100) | 1.136540 (step 4,400) | 1.082970 (step 250) | 1.067581 (step 4,440) |
| `last4-threshold-bce-pos_weight-balanced_data` | 1.358129 (step 100) | 1.203739 (step 2,900) | 1.087618 (step 250) | 1.084599 (step 2,960) |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 1.312978 (step 100) | 1.190569 (step 2,900) | 1.089637 (step 250) | 1.082920 (step 2,960) |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 1.127388 (step 100) | 1.067797 (step 2,900) | 1.038672 (step 250) | 1.037563 (step 2,960) |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 1.127331 (step 100) | 1.048378 (step 4,700) | 1.038756 (step 250) | 1.038365 (step 4,736) |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` | 1.135058 (step 100) | 1.010773 (step 10,200) | 1.037862 (step 250) | 1.023161 (step 10,280) |
