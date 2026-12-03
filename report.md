# ProjectSSP training run report

Compiled 2026-12-03 from every file found under `output/`.

## Summary

Four Wav2Vec2 laughter-segmentation runs are present. The output tree occupies 11,707,365,493 bytes (10.903 GiB). Each run directory is about 2.73 GiB.

At the standard test cutoff of 0.5, the five-epoch run has the highest overall frame-level F1 in this set (0.448569) and the highest YouSmile frame-level F1 (0.333515). These held-out test scores are from the final root model in that run.

This report summarizes the run configurations and results. To use a saved model or resume from a checkpoint, keep the corresponding binary files.

## Runs

| Run directory | Run label / observed setup | Steps | Completed epochs | Best validation F1 and step | Test thresholds saved |
|---|---|---:|---:|---:|---|
| `real-last4` | Real-only baseline label; capped at 2,500 optimizer steps. | 2500 | 1.926040 | 0.702461 at step 500 | 0.5, 0.7 |
| `last4-threshold` | Threshold-focused real-only run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.768831 at step 2250 | 0.5 |
| `last4-threshold-bce-pos_weight` | Positive-weighted BCE variant by run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.749380 at step 2250 | 0.5 |
| `last4-threshold-bce-pos_weight-5epoch` | Positive-weighted BCE variant by run label; five full epochs. | 6490 | 5.000000 | 0.790576 at step 4250 | 0.5, 0.7 |

The training manifest path is not stored in `training_args.bin`. Saved epochs and steps match the current real training manifest: 6,493 windows, batch size 5, `dataloader_drop_last=true`, 1,298 full batches per epoch, and 2,500 / 1,298 = 1.92604 epochs. The five-epoch run completed 6,490 steps. This strongly indicates the runs used the real training manifest without the 100-window synthetic manifest; this is inferred from saved run state and current manifest counts, not a saved command line.

## Data manifests

| Role | Path | Windows | Dataset counts |
|---|---|---:|---|
| Training | `artifacts/data_preparation/real_window_manifest_train.jsonl` | 6493 | AMI: 4873, AudioSet-Gillick: 1620 |
| Validation | `artifacts/data_preparation/real_window_manifest_validation.jsonl` | 1334 | AMI: 1129, AudioSet-Gillick: 205 |
| Test | `artifacts/data_preparation/real_window_manifest_test.jsonl` | [See counts](#test-dataset-counts) | [See counts](#test-dataset-counts) |
| Synthetic candidate (not indicated by these run step counts) | `data/NewSynteticLaughter/synthetic_manifest.jsonl` | 100 | NewSynthesis: 100 |

Test scoring uses all valid frames and does not drop the final partial batch. Training arguments record `dataloader_drop_last=true`; the 1,334-window validation manifest therefore loses its final four windows in each pass.

## Model and training configuration

All run `config.json` files describe `Wav2Vec2ForAudioFrameClassification`: 24 encoder layers, hidden size 1,024, and one `laughter` output label. The feature extractor expects 16 kHz audio. Training code loads the laughter model/head from `omine-me/LaughterSegmentation` at revision `cb10e3920766372f06bbd9657724f24dc39fa3e4` and the XLSR-53 English backbone configuration and feature extractor from `jonatasgrosman/wav2vec2-large-xlsr-53-english` at revision `569a6236e92bd5f7652a0420bfe9bb94c5664080`.

`train_last_n_layers=4` trains encoder blocks 21–24 and the classifier. The feature encoder and earlier Transformer blocks are frozen. Current `src/train.py` defines binary cross-entropy plus Dice loss and `BCE_POS_WEIGHT=2.0`. The two directory names containing `bce-pos_weight` identify those runs as the weighted variant, but the run artifacts do not freeze the source revision or serialize the custom loss coefficient. Treat 2.0 as the value in the source snapshot read for this report, not a separately verified per-run field.

### Shared saved TrainingArguments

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

Per-run settings: the first three runs have `max_steps=2500` and `num_train_epochs=5.0` (the step cap stops them at about 1.926 epochs). The five-epoch run has `max_steps=-1` and `num_train_epochs=5.0`. All four saved `load_best_model_at_end=false`, `save_total_limit=1`, and `resume_from_checkpoint=null`.

Each run records a final model and the checkpoint with the best validation F1. The test reports give the run directory in `model_dir`. The file name `test_results_best_model.json` suggests a checkpoint test. The file gives no checkpoint step.

The saved validation metric is window-level detection F1. Current `src/train.py` computes it with a probability cutoff of 0.7. The exact historical source revision and metric cutoff are not embedded in `training_args.bin`.

## Training dataset metrics

`train_results.json` gives the loss and runtime for each run.

| Run | Training loss | Training runtime (s) |
|---|---:|---:|
| `real-last4` | 1.045313 | 1032.8183 |
| `last4-threshold` | 1.045317 | 1094.0181 |
| `last4-threshold-bce-pos_weight` | 1.120852 | 1410.0105 |
| `last4-threshold-bce-pos_weight-5epoch` | 1.111917 | 2794.4940 |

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

## Test dataset metrics

The evaluator scores a window positive if any valid frame exceeds the selected laughter probability threshold. Window-level metrics compare that decision with whether the window contains any labeled laughter. Frame-level metrics compare valid frame predictions and labels. Padded or ignored frames are excluded.

| Run | Threshold | Overall test window F1 | Overall test frame F1 | YouSmile test window F1 | YouSmile test frame F1 | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| `real-last4` | 0.5 | 0.620328 | 0.429091 | 0.539855 | 0.296598 | 1.177884 |
| `real-last4` | 0.7 | 0.630356 | 0.395855 | 0.480620 | 0.229322 | 1.359999 |
| `last4-threshold` | 0.5 | 0.620328 | 0.429127 | 0.539855 | 0.296524 | 1.177860 |
| `last4-threshold-bce-pos_weight` | 0.5 | 0.611644 | 0.434931 | 0.545781 | 0.327089 | 1.341865 |
| `last4-threshold-bce-pos_weight-5epoch` | 0.5 | 0.642393 | 0.448569 | 0.578947 | 0.333515 | 1.324111 |
| `last4-threshold-bce-pos_weight-5epoch` | 0.7 | 0.644737 | 0.420552 | 0.492308 | 0.250384 | 1.324111 |
| `last4-threshold-bce-pos_weight-5epoch` (`test_results_best_model.json`) | 0.7 | 0.640177 | 0.416515 | 0.487427 | 0.243771 | 1.332630 |

### Test dataset counts

All test runs use the same manifest, `artifacts/data_preparation/real_window_manifest_test.jsonl`.

| Corpus | Windows | Valid frames | Positive frames |
|---|---:|---:|---:|
| overall | 2,613 | 911,299 | 73,633 |
| AMI | 1,282 | 447,418 | 15,526 |
| AudioSet-Gillick | 215 | 74,397 | 20,126 |
| YouSmile | 1,116 | 389,484 | 37,981 |

### Test metrics by corpus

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

#### `last4-threshold-bce-pos_weight` — test_results.json (threshold 0.5)

Test runtime: 121.3926 seconds; samples/second: 21.525; steps/second: 4.308.

| Corpus | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 0.767700 | 0.578692 | 0.648575 | 0.611644 | 0.904959 | 0.418523 | 0.452677 | 0.434931 |
| AMI | 0.740250 | 0.392079 | 0.883929 | 0.543210 | 0.909581 | 0.220333 | 0.632487 | 0.326816 |
| AudioSet-Gillick | 0.902326 | 0.882759 | 0.969697 | 0.924188 | 0.810261 | 0.618121 | 0.781328 | 0.690208 |
| YouSmile | 0.773297 | 0.863636 | 0.398950 | 0.545781 | 0.917737 | 0.808367 | 0.205024 | 0.327089 |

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

