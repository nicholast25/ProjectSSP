# ProjectSSP training run report

Compiled 2026-12-03. Updated 2026-12-09.

## Summary

The report covers 16 Wav2Vec2 laughter segmentation runs with saved results.

At a test threshold of 0.5, the original five-epoch weighted BCE run has the highest overall frame F1 (0.448569). The balanced data run at 5e-6 has the highest YouSmile frame F1 (0.372129). At 0.6, the balanced data run at 1e-5 leads the new runs on both measures (0.438247 overall and 0.348210 on YouSmile).

The 80/10/10 run scored 0.476947 frame F1 and 0.695255 window F1 at a threshold of 0.8 on the combined test with YouSmile.

On the cleaned test set at 0.7 with the 10-frame rule, the five-epoch LoRA run scored 0.707300 overall window F1. The 2,500-step LoRA run scored 0.669534. The last-four-block and last-one-block runs scored 0.658484 and 0.613428.

The middle-block LoRA run scored 0.730370 overall window F1 at its validation-selected threshold of 0.87 on the cleaned test. Its YouSmile window F1 was 0.663265.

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
| `last4balanced_data_new` | 1:1 via positive oversampling on the original training split | 10020 | 5.000000 | 0.762125 at step 7750 | 0.7, 0.8 |
| `last1balanced_new_clean_data` | Last encoder block and classifier on cleaned data | 10040 | 5.000000 | 0.741627 at step 3000 | 0.7 |
| `last4balanced_new_clean_data` | Last four encoder blocks and classifier on cleaned data | 10040 | 5.000000 | 0.777506 at step 7250 | 0.7 |
| `omine-lora-r16-2500` | Rank-16 LoRA on the last eight encoder blocks, plus classifier on cleaned data | 2500 | 0.996016 | 0.820253 at step 2000 | 0.7 |
| `omine-lora-r16-5epoch` | Rank-16 LoRA on the last eight encoder blocks, plus classifier, on cleaned data | 12550 | 5.000000 | 0.819843 at step 4000 | 0.7 |
| `omine-lora-r16-middle-5epoch` | Rank-16 LoRA on encoder blocks 9-16 plus classifier, cleaned data | 12550 | 5.000000 | 0.838196 at step 11000 | 0.87 |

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
| Training (1:1 via positive oversampling) | `artifacts/data_preparation/real_train_oversampled_positive_to_5012.jsonl` | 10,024 | AMI: 6,189, AudioSet-Gillick: 3,835 |

Test scoring uses all valid frames and does not drop the final partial batch. Training arguments record `dataloader_drop_last=true`; the original runs scored 1,330 of the 1,334 validation windows.

### Original split with positive oversampling

The training command for `last4balanced_data_new` uses the original split and balances the training rows by oversampling positive windows.
The preparation notebook kept 5,012 negative rows and drew 3,531 more positive rows with replacement from 1,481 original positive rows.
The resulting manifest has 5,012 rows per class and 6,450 distinct windows by corpus, source ID, start time, and duration.
The older 1:1 manifest balanced the classes by removing negative rows. The 80/10/10 run used a different split with 10,280 training rows.

This run uses the original validation manifest and the original test manifest. YouSmile appears only in the test manifest.
The three manifests share zero source IDs within each corpus and zero exact window keys across splits.
The test counts appear in the [original test dataset counts](#test-dataset-counts).

### Cleaned split with positive oversampling

The December 9 runs use the cleaned real manifests. Before the split, data preparation merged laughter intervals separated by gaps shorter than 0.2 seconds. It then removed 25 intervals shorter than 0.2 seconds, all from AudioSet-Gillick.
The training manifest keeps 5,020 negative windows and adds 3,566 draws with replacement to the 1,454 original positive rows. It has 10,040 rows, equally split between the classes, and 6,428 distinct window keys.
The cleaned validation manifest has 1,332 windows. The test manifest has 2,598 windows and keeps YouSmile test-only. The three manifests share zero source IDs within each corpus.

| Role | Manifest under artifacts/data_preparation | Rows | Corpus counts |
|---|---|---:|---|
| Training | `real_train_oversampled_positive_to_match_negatives.jsonl` | 10,040 | AMI 6,173, AudioSet-Gillick 3,867 |
| Validation | `real_window_manifest_validation.jsonl` | 1,332 | AMI 1,128, AudioSet-Gillick 204 |
| Test | `real_window_manifest_test.jsonl` | 2,598 | [See cleaned test counts](#cleaned-test-dataset-counts) |

Validation and test reuse the earlier filenames. The saved evaluations and window counts identify which version of the data each run used.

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

### Saved settings for the December 8 run

`last4balanced_data_new` uses the same saved training arguments as the December 5 run apart from its output directory.
It trained the last four encoder blocks and the classifier for five epochs at 5e-6 with batch size 5 and seed 42. The Trainer restored checkpoint 7,750.
The source for this run used a BCE positive weight of 1.0. Validation used a cutoff of 0.7 and required 10 consecutive positive frames.
The validation throughput and runtime imply about 1,334 scored rows.

### Saved settings for the December 9 runs

The last-one-block and last-four-block runs also train the classifier. Both use five epochs, batch size 5, one batch per optimizer step, a learning rate of 5e-6, and no warmup.
The LoRA run uses rank 16, alpha 32, and dropout 0.05. It adapts the query, key, value, and output projections in the last eight encoder blocks and saves the classifier.
Both LoRA runs use batch size 2, two batches per optimizer step, a learning rate of 1e-4, and 100 warmup steps. LoRA uses gradient checkpointing and keeps partial batches. The encoder block runs use full batches, so they scored 1,330 validation windows. LoRA scored all 1,332. All four runs use seed 42 and restore the best validation checkpoint.
The first LoRA run stops after 2,500 steps and restores checkpoint 2,000. Its selected validation threshold is 0.75.

The five-epoch LoRA run starts from the released model and completes 12,550 steps with the same adapter settings. It restores checkpoint 4,000, which has a selected validation threshold of 0.76. Both saved test evaluations use a fixed threshold of 0.7.

### Middle-block LoRA run

`omine-lora-r16-middle-5epoch` uses rank 16, alpha 32, and dropout 0.05 on encoder blocks 9-16 (zero-based indices 8-15). It adapts the query, key, value, and output projections and trains the classifier.
The run uses five epochs, a learning rate of 1e-4, 100 warmup steps, batch size 2, and two batches per optimizer step.
The saved arguments record a resume from checkpoint 1,250. The run reached step 12,550 and restored its best validation checkpoint at step 11,000.
Validation selected a threshold of 0.87. The saved test used this threshold and the 10-consecutive-frame rule.
The Colab notebook uses the cleaned training and validation manifests. The packer copies them into the bundle and updates audio paths.
The saved test path is `/content/projectssp-middle-lora/manifests/real_window_manifest_test.jsonl`. Its per-corpus counts match the cleaned test table.
The copied Colab manifests are absent from the local output folder. Their full contents were unavailable for comparison.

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
| `last4balanced_data_new` | 1.010244 | 4475.6888 |
| `last1balanced_new_clean_data` | 1.038679 | 3511.8445 |
| `last4balanced_new_clean_data` | 1.009868 | 3896.7728 |
| `omine-lora-r16-2500` | 1.002304 | 1841.6561 |
| `omine-lora-r16-5epoch` | 0.948766 | 9308.3393 |
| `omine-lora-r16-middle-5epoch` | 0.892697 | 8643.2289 |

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
| `last4balanced_data_new` | 1.022951 | 0.922556 | 0.652174 | 0.916667 | 0.762125 | 7750 / 0.762125 |
| `last1balanced_new_clean_data` | 1.046283 | 0.918797 | 0.648536 | 0.865922 | 0.741627 | 3000 / 0.741627 |
| `last4balanced_new_clean_data` | 1.028183 | 0.931579 | 0.691304 | 0.888268 | 0.777506 | 7250 / 0.777506 |
| `omine-lora-r16-2500` | 1.023416 | 0.946697 | 0.757009 | 0.895028 | 0.820253 | 2000 / 0.820253 |
| `omine-lora-r16-5epoch` | 1.008947 | 0.948198 | 0.777228 | 0.867403 | 0.819843 | 4000 / 0.819843 |
| `omine-lora-r16-middle-5epoch` | 1.010932 | 0.954204 | 0.806122 | 0.872928 | 0.838196 | 11000 / 0.838196 |

## Test dataset metrics

The original window rule requires at least one valid frame at or above the threshold. The consecutive rule requires a run of 10 such frames. The reference window is positive if it contains any labeled laughter. Compare results with the same test manifest and window rule.

The table gives window F1 for the full test set and for each corpus. The original, combined, and cleaned manifests contain different windows. Use the same manifest to compare model scores.

For each model, test dataset, and detection rule, this report keeps the threshold with the highest overall window F1. Selection from test scores can give an optimistic estimate of performance.

| Run | Threshold | Overall window F1 | AMI window F1 | AudioSet-Gillick window F1 | YouSmile window F1 | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| [Published Omine baseline](#published-omine-baseline) | 0.8 | 0.6127 | 0.5872 | 0.9084 | 0.4981 | — |
| `real-last4` | 0.7 | 0.630356 | 0.635452 | 0.912548 | 0.480620 | 1.359999 |
| `last4-threshold` | 0.5 | 0.620328 | 0.564907 | 0.926471 | 0.539855 | 1.177860 |
| `last4-threshold-bce-pos_weight` | 0.8 | 0.625095 | 0.653430 | 0.899225 | 0.453280 | 1.179813 |
| `last4-threshold-bce-pos_weight-5epoch` | 0.7 | 0.644737 | 0.654045 | 0.921348 | 0.492308 | 1.324111 |
| `last4-threshold-bce-pos_weight-5epoch` (`test_results_best_model.json`) | 0.7 | 0.640177 | 0.653979 | 0.909091 | 0.487427 | 1.332630 |
| `last4-threshold-bce-pos_weight-2neg-1pos` | 0.6 | 0.622423 | 0.556180 | 0.924731 | 0.556150 | 1.302898 |
| `last4-threshold-bce-pos_weight-balanced_data` | 0.6 | 0.603706 | 0.498765 | 0.928571 | 0.593482 | 1.283360 |
| `last4-threshold-bce-pos_weight-balanced_data-lr1e-5` | 0.6 | 0.610614 | 0.504950 | 0.925267 | 0.605442 | 1.275790 |
| `last4-threshold0.6-balanced_data-bce_pos1.0` | 0.8 | 0.613445 | 0.594090 | 0.907692 | 0.491429 | 1.172715 |
| `last4-threshold0.6-balanced_data-bce_pos1.0-epoch8` | 0.8 | 0.613875 | 0.594090 | 0.907692 | 0.492366 | 1.172207 |
| `last4-threshold0.7-balanced_data811-bce_pos1.0` (balanced test with YouSmile) | 0.8 | 0.695255 | 0.615385 | 0.885086 | 0.573529 | 1.092570 |
| `last4balanced_data_new` (any positive frame) | 0.7 | 0.671105 | 0.625194 | 0.921429 | 0.601036 | 1.130739 |
| `last4balanced_data_new` (10 consecutive positive frames) | 0.7 | 0.663774 | 0.657293 | 0.923077 | 0.539741 | 1.130739 |
| `last1balanced_new_clean_data` (cleaned test) | 0.7 | 0.613428 | 0.593750 | 0.892308 | 0.497087 | 1.158380 |
| `last4balanced_new_clean_data` (cleaned test) | 0.7 | 0.658484 | 0.655172 | 0.894737 | 0.545455 | 1.129563 |
| `omine-lora-r16-2500` (cleaned test) | 0.7 | 0.669534 | 0.667797 | 0.917293 | 0.549165 | 1.098670 |
| `omine-lora-r16-5epoch` (cleaned test) | 0.7 | 0.707300 | 0.687500 | 0.927757 | 0.625874 | 1.101081 |
| `omine-lora-r16-middle-5epoch` (cleaned test, validation-selected threshold) | 0.87 | 0.730370 | 0.716832 | 0.910506 | 0.663265 | 1.088713 |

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

### Cleaned test dataset counts

All five December 9 tests use these counts.

| Corpus | Windows | Valid frames | Positive frames |
|---|---:|---:|---:|
| overall | 2,598 | 906,681 | 73,358 |
| AMI | 1,278 | 446,022 | 15,204 |
| AudioSet-Gillick | 211 | 73,618 | 21,620 |
| YouSmile | 1,109 | 387,041 | 36,534 |

### Test metrics by corpus

#### Published Omine baseline

The evaluation used the published `omine-me/LaughterSegmentation` checkpoint on the same test manifest. [Evaluation notebook](notebooks/evaluate_omine_laughter.ipynb)

##### Threshold 0.8

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.7857 | 0.6248 | 0.6011 | 0.6127 | 0.9177 | 0.4858 | 0.3227 | 0.3878 |
| AMI | 0.7894 | 0.4465 | 0.8571 | 0.5872 | 0.9350 | 0.2622 | 0.4813 | 0.3395 |
| AudioSet-Gillick | 0.8884 | 0.9154 | 0.9015 | 0.9084 | 0.8292 | 0.7638 | 0.5338 | 0.6284 |
| YouSmile | 0.7616 | 0.8859 | 0.3465 | 0.4981 | 0.9147 | 0.8730 | 0.1460 | 0.2502 |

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

#### `last4-threshold-bce-pos_weight` test_resultsthres 0.8.json (threshold 0.8)

Test runtime is 79.8663 seconds. The rate is 32.717 samples and 6.548 steps per second.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.811328 | 0.711073 | 0.557666 | 0.625095 | 0.921448 | 0.524104 | 0.302527 | 0.383619 |
| AMI | 0.850234 | 0.548485 | 0.808036 | 0.653430 | 0.943212 | 0.287831 | 0.431727 | 0.345391 |
| AudioSet-Gillick | 0.879070 | 0.920635 | 0.878788 | 0.899225 | 0.839120 | 0.783840 | 0.559624 | 0.653022 |
| YouSmile | 0.753584 | 0.934426 | 0.299213 | 0.453280 | 0.912174 | 0.889393 | 0.113478 | 0.201275 |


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

#### `last4balanced_data_new` test_results.json (threshold 0.7)

The test uses the original manifest and the any positive frame rule. Test runtime was 83.8585 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.810945 | 0.658824 | 0.683853 | 0.671105 | 0.924543 | 0.552435 | 0.348336 | 0.427263 |
| AMI | 0.812012 | 0.479714 | 0.897321 | 0.625194 | 0.944314 | 0.294038 | 0.431663 | 0.349800 |
| AudioSet-Gillick | 0.897674 | 0.871622 | 0.977273 | 0.921429 | 0.841741 | 0.765042 | 0.598927 | 0.671869 |
| YouSmile | 0.793011 | 0.878788 | 0.456693 | 0.601036 | 0.917647 | 0.874746 | 0.181485 | 0.300604 |

#### `last4balanced_data_new` new_testmethod2.json (threshold 0.7)

The test uses the original manifest and the 10 consecutive positive frames rule. Test runtime was 84.8832 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.822044 | 0.710526 | 0.622795 | 0.663774 | 0.924543 | 0.552435 | 0.348336 | 0.427263 |
| AMI | 0.847894 | 0.542029 | 0.834821 | 0.657293 | 0.944314 | 0.294038 | 0.431663 | 0.349800 |
| AudioSet-Gillick | 0.902326 | 0.893617 | 0.954545 | 0.923077 | 0.841741 | 0.765042 | 0.598927 | 0.671869 |
| YouSmile | 0.776882 | 0.912500 | 0.383202 | 0.539741 | 0.917647 | 0.874746 | 0.181485 | 0.300604 |

#### `last1balanced_new_clean_data` test_results.json (threshold 0.7)

The evaluation uses the cleaned test manifest and requires 10 consecutive positive frames. Test runtime was 85.5545 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.789453 | 0.625360 | 0.601942 | 0.613428 | 0.917916 | 0.490156 | 0.361760 | 0.416282 |
| AMI | 0.796557 | 0.452381 | 0.863636 | 0.593750 | 0.932371 | 0.250400 | 0.493554 | 0.332241 |
| AudioSet-Gillick | 0.867299 | 0.872180 | 0.913386 | 0.892308 | 0.826944 | 0.758560 | 0.602498 | 0.671582 |
| YouSmile | 0.766456 | 0.907801 | 0.342246 | 0.497087 | 0.918562 | 0.858041 | 0.164450 | 0.276001 |

#### `last4balanced_new_clean_data` test_results.json (threshold 0.7)

The evaluation uses the cleaned test manifest and requires 10 consecutive positive frames. Test runtime was 130.9785 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.817937 | 0.686747 | 0.632455 | 0.658484 | 0.924740 | 0.553042 | 0.363928 | 0.438983 |
| AMI | 0.843505 | 0.527778 | 0.863636 | 0.655172 | 0.942429 | 0.282408 | 0.447053 | 0.346150 |
| AudioSet-Gillick | 0.867299 | 0.856115 | 0.937008 | 0.894737 | 0.836127 | 0.799937 | 0.589408 | 0.678722 |
| YouSmile | 0.779080 | 0.890909 | 0.393048 | 0.545455 | 0.921210 | 0.864894 | 0.195900 | 0.319445 |

#### `omine-lora-r16-2500` test_results.json (threshold 0.7)

The evaluation uses the cleaned test manifest and requires 10 consecutive positive frames. Test runtime was 88.5893 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.822556 | 0.692878 | 0.647712 | 0.669534 | 0.925231 | 0.558297 | 0.363314 | 0.440180 |
| AMI | 0.846635 | 0.532432 | 0.895455 | 0.667797 | 0.943563 | 0.290782 | 0.455604 | 0.354994 |
| AudioSet-Gillick | 0.895735 | 0.877698 | 0.960630 | 0.917293 | 0.838355 | 0.807478 | 0.590333 | 0.682039 |
| YouSmile | 0.780884 | 0.896970 | 0.395722 | 0.549165 | 0.920629 | 0.858446 | 0.190562 | 0.311890 |

#### `omine-lora-r16-5epoch` test_results.json (threshold 0.7)

The evaluation uses the cleaned test manifest and requires 10 consecutive positive frames. Test runtime was 95.7245 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.841032 | 0.723188 | 0.692094 | 0.707300 | 0.928397 | 0.586884 | 0.388438 | 0.467472 |
| AMI | 0.859155 | 0.556180 | 0.900000 | 0.687500 | 0.946512 | 0.314988 | 0.484478 | 0.381767 |
| AudioSet-Gillick | 0.909953 | 0.897059 | 0.960630 | 0.927757 | 0.839564 | 0.832847 | 0.567623 | 0.675120 |
| YouSmile | 0.807033 | 0.904040 | 0.478610 | 0.625874 | 0.924419 | 0.848941 | 0.242432 | 0.377158 |

#### `omine-lora-r16-middle-5epoch` test_results.json (threshold 0.87)

The evaluation uses the cleaned test counts and the validation-selected threshold. Test runtime was 90.4583 seconds.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.859892 | 0.783784 | 0.683773 | 0.730370 | 0.936030 | 0.667131 | 0.417841 | 0.513847 |
| AMI | 0.888106 | 0.635088 | 0.822727 | 0.716832 | 0.956267 | 0.382690 | 0.461523 | 0.418426 |
| AudioSet-Gillick | 0.890995 | 0.900000 | 0.921260 | 0.910506 | 0.854587 | 0.852529 | 0.610453 | 0.711463 |
| YouSmile | 0.821461 | 0.911215 | 0.521390 | 0.663265 | 0.928201 | 0.860500 | 0.285679 | 0.428950 |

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
| `last4balanced_data_new` | 1.072971 (step 100) | 1.037105 (step 10,000) | 1.038142 (step 250) | 1.025803 (step 10,020) |
| `last1balanced_new_clean_data` | 1.082751 (step 100) | 1.035498 (step 10,000) | 1.049041 (step 250) | 1.044826 (step 10,040) |
| `last4balanced_new_clean_data` | 1.069322 (step 100) | 0.999832 (step 10,000) | 1.052264 (step 250) | 1.029052 (step 10,040) |
| `omine-lora-r16-2500` | 1.058925 (step 100) | 0.974083 (step 2,500) | 1.051578 (step 250) | 1.020753 (step 2,500) |
| `omine-lora-r16-5epoch` | 1.058947 (step 100) | 0.916232 (step 12,500) | 1.052332 (step 250) | 1.011713 (step 12,550) |
| `omine-lora-r16-middle-5epoch` | 1.073308 (step 100) | 0.848361 (step 12,500) | 1.039645 (step 250) | 1.013244 (step 12,550) |
