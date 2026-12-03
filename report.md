# ProjectSSP training run report

Compiled 2026-12-03 from every file found under `output/`.

## Summary

Four Wav2Vec2 laughter-segmentation runs are present. The output tree occupies 11,707,365,493 bytes (10.903 GiB). Each run directory is about 2.73 GiB.

At the standard test cutoff of 0.5, the five-epoch run has the highest overall frame-level F1 in this set (0.448569) and the highest YouSmile frame-level F1 (0.333515). These held-out test scores are from the final root model in that run.

**Model retention:** this report preserves text metadata, metrics, training histories, configuration JSON, and a binary-file inventory. It does not contain model weights, optimizer state, RNG state, or other binary checkpoint contents. Deleting the run directories removes the saved models and the ability to resume from those checkpoints.

## Runs

| Run directory | Run label / observed setup | Steps | Completed epochs | Best validation F1 and step | Test thresholds saved |
|---|---|---:|---:|---:|---|
| `real-last4` | Real-only baseline label; capped at 2,500 optimizer steps. | 2500 | 1.926040 | 0.702461 at step 500 | 0.5, 0.7 |
| `last4-threshold` | Threshold-focused real-only run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.768831 at step 2250 | 0.5 |
| `last4-threshold-bce-pos_weight` | Positive-weighted BCE variant by run label; capped at 2,500 steps. | 2500 | 1.926040 | 0.749380 at step 2250 | 0.5 |
| `last4-threshold-bce-pos_weight-5epoch` | Positive-weighted BCE variant by run label; five full epochs. | 6490 | 5.000000 | 0.790576 at step 4250 | 0.5, 0.7 |

The training manifest path is not stored in `training_args.bin`. Saved epochs and steps match the current real training manifest: 6,493 windows, batch size 5, `dataloader_drop_last=true`, 1,298 full batches per epoch, and 2,500 / 1,298 = 1.92604 epochs. The five-epoch run completed 6,490 steps. This strongly indicates the runs used the real training manifest without the 100-window synthetic manifest; this is inferred from saved run state and current manifest counts, not a saved command line.

## Data manifests

| Role | Path | Windows | Dataset counts | SHA-256 of current file |
|---|---|---:|---|---|
| Training | `artifacts/data_preparation/real_window_manifest_train.jsonl` | 6493 | AMI: 4873, AudioSet-Gillick: 1620 | `c63d58e22187d5863e85683dd1c91393c9132b1fbf9c1db369ac2931c3b5dad9` |
| Validation | `artifacts/data_preparation/real_window_manifest_validation.jsonl` | 1334 | AMI: 1129, AudioSet-Gillick: 205 | `bc4083a418ea48a2a3d7dafbdb014c4ec2a409c23e673c072086c423c035d9b5` |
| Test | `artifacts/data_preparation/real_window_manifest_test.jsonl` | 2613 | AMI: 1282, AudioSet-Gillick: 215, YouSmile: 1116 | `311582997e9b0d123170fd6c9954a33606b6c2d9e28cc58a522432b8983ea55e` |
| Synthetic candidate (not indicated by these run step counts) | `data/NewSynteticLaughter/synthetic_manifest.jsonl` | 100 | NewSynthesis: 100 | `c1b486a89db5da1e07535a3f7af9bbdc09b8ba3a768699f8a02f924e5987d2a8` |

The held-out test set contains 2,613 windows: AMI 1,282, AudioSet-Gillick 215, and YouSmile 1,116. Test scoring uses all valid frames and does not drop the final partial batch. Training arguments record `dataloader_drop_last=true`; the 1,334-window validation manifest therefore loses its final four windows in each pass.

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

### Test metrics by corpus

#### `real-last4` — test_results.json (threshold 0.5)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 139.0167 seconds; samples/second: 18.796; steps/second: 3.762.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.778416 | 0.600254 | 0.641791 | 0.620328 | 0.912233 | 0.452237 | 0.408200 | 0.429091 |
| AMI | 1282 | 447418 | 15526 | 0.762090 | 0.415094 | 0.883929 | 0.564907 | 0.922663 | 0.241825 | 0.575422 | 0.340537 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.906977 | 0.900000 | 0.954545 | 0.926471 | 0.826619 | 0.669465 | 0.709282 | 0.688798 |
| YouSmile | 1116 | 389484 | 37981 | 0.772401 | 0.871345 | 0.391076 | 0.539855 | 0.916605 | 0.835530 | 0.180301 | 0.296598 |

#### `real-last4` — test_results_0.7threshold.json (threshold 0.7)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 80.256 seconds; samples/second: 32.558; steps/second: 6.517.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.805205 | 0.678125 | 0.588874 | 0.630356 | 0.920735 | 0.515229 | 0.321391 | 0.395855 |
| AMI | 1282 | 447418 | 15526 | 0.829953 | 0.508021 | 0.848214 | 0.635452 | 0.940483 | 0.280356 | 0.456396 | 0.347344 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.893023 | 0.916031 | 0.909091 | 0.912548 | 0.838999 | 0.771528 | 0.575176 | 0.659038 |
| YouSmile | 1116 | 389484 | 37981 | 0.759857 | 0.918519 | 0.325459 | 0.480620 | 0.913663 | 0.885173 | 0.131724 | 0.229322 |

#### `last4-threshold` — test_results.json (threshold 0.5)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 135.3261 seconds; samples/second: 19.309; steps/second: 3.865.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.778416 | 0.600254 | 0.641791 | 0.620328 | 0.912243 | 0.452299 | 0.408214 | 0.429127 |
| AMI | 1282 | 447418 | 15526 | 0.762090 | 0.415094 | 0.883929 | 0.564907 | 0.922683 | 0.241856 | 0.575293 | 0.340546 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.906977 | 0.900000 | 0.954545 | 0.926471 | 0.826646 | 0.669448 | 0.709530 | 0.688907 |
| YouSmile | 1116 | 389484 | 37981 | 0.772401 | 0.871345 | 0.391076 | 0.539855 | 0.916600 | 0.835489 | 0.180248 | 0.296524 |

#### `last4-threshold-bce-pos_weight` — test_results.json (threshold 0.5)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 121.3926 seconds; samples/second: 21.525; steps/second: 4.308.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.767700 | 0.578692 | 0.648575 | 0.611644 | 0.904959 | 0.418523 | 0.452677 | 0.434931 |
| AMI | 1282 | 447418 | 15526 | 0.740250 | 0.392079 | 0.883929 | 0.543210 | 0.909581 | 0.220333 | 0.632487 | 0.326816 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.902326 | 0.882759 | 0.969697 | 0.924188 | 0.810261 | 0.618121 | 0.781328 | 0.690208 |
| YouSmile | 1116 | 389484 | 37981 | 0.773297 | 0.863636 | 0.398950 | 0.545781 | 0.917737 | 0.808367 | 0.205024 | 0.327089 |

#### `last4-threshold-bce-pos_weight-5epoch` — test_results.json (threshold 0.5)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 80.6795 seconds; samples/second: 32.387; steps/second: 6.482.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.789514 | 0.616729 | 0.670285 | 0.642393 | 0.909983 | 0.444103 | 0.453126 | 0.448569 |
| AMI | 1282 | 447418 | 15526 | 0.774571 | 0.429806 | 0.888393 | 0.579330 | 0.918381 | 0.238879 | 0.618446 | 0.344639 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.902326 | 0.872483 | 0.984848 | 0.925267 | 0.815100 | 0.626069 | 0.785899 | 0.696938 |
| YouSmile | 1116 | 389484 | 37981 | 0.784946 | 0.873016 | 0.433071 | 0.578947 | 0.918461 | 0.821802 | 0.209210 | 0.333515 |

#### `last4-threshold-bce-pos_weight-5epoch` — test_results0.7threshold.json (threshold 0.7)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 85.2819 seconds; samples/second: 30.64; steps/second: 6.133.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.814007 | 0.698891 | 0.598372 | 0.644737 | 0.920659 | 0.513002 | 0.356335 | 0.420552 |
| AMI | 1282 | 447418 | 15526 | 0.843214 | 0.532213 | 0.848214 | 0.654045 | 0.939428 | 0.284008 | 0.490146 | 0.359632 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.902326 | 0.911111 | 0.931818 | 0.921348 | 0.838864 | 0.725755 | 0.649955 | 0.685767 |
| YouSmile | 1116 | 389484 | 37981 | 0.763441 | 0.920863 | 0.335958 | 0.492308 | 0.914723 | 0.876719 | 0.146047 | 0.250384 |

#### `last4-threshold-bce-pos_weight-5epoch` — test_results_best_model.json (threshold 0.7)

Manifest: `artifacts/data_preparation/real_window_manifest_test.jsonl`. Test runtime: 114.8934 seconds; samples/second: 22.743; steps/second: 4.552.

| Corpus | Windows | Valid frames | Positive frames | Window accuracy | Window precision | Window recall | Window F1 | Frame accuracy | Frame precision | Frame recall | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 2613 | 911299 | 73633 | 0.812859 | 0.699357 | 0.590231 | 0.640177 | 0.920848 | 0.515024 | 0.349639 | 0.416515 |
| AMI | 1282 | 447418 | 15526 | 0.843994 | 0.533898 | 0.843750 | 0.653979 | 0.940007 | 0.284523 | 0.481193 | 0.357601 |
| AudioSet-Gillick | 215 | 74397 | 20126 | 0.888372 | 0.909091 | 0.909091 | 0.909091 | 0.839590 | 0.732674 | 0.640863 | 0.683700 |
| YouSmile | 1116 | 389484 | 37981 | 0.762545 | 0.926471 | 0.330709 | 0.487427 | 0.914361 | 0.877571 | 0.141544 | 0.243771 |

At threshold 0.7, both final models with paired 0.5/0.7 test results gain a small amount of overall window F1 while losing overall frame recall and frame F1. For the five-epoch run, YouSmile frame F1 changes from 0.333515 at 0.5 to 0.250384 at 0.7. This comparison is descriptive and does not establish which cutoff is best for deployment.

## Loss plots

`output/real-last4/loss.png` contains visible training- and validation-loss curves. The three `loss_plot.png` files in the other run folders were opened and appear blank white, so they do not provide readable curves. The raw `trainer_state.json` logs below retain the recorded training and evaluation loss points.

## Complete output inventory

File sizes are the observed sizes at report creation. Binary files are listed for storage accounting; their contents are not copied into this Markdown.

### `output/real-last4/` — 2,926,868,450 bytes (2.726 GiB)

| File | Bytes |
|---|---:|
| `output/real-last4/all_results.json` | 528 |
| `output/real-last4/checkpoint-500/config.json` | 2,489 |
| `output/real-last4/checkpoint-500/model.safetensors` | 1,261,811,572 |
| `output/real-last4/checkpoint-500/optimizer.pt` | 403,143,371 |
| `output/real-last4/checkpoint-500/rng_state.pth` | 14,709 |
| `output/real-last4/checkpoint-500/scaler.pt` | 1,383 |
| `output/real-last4/checkpoint-500/scheduler.pt` | 1,465 |
| `output/real-last4/checkpoint-500/trainer_state.json` | 2,555 |
| `output/real-last4/checkpoint-500/training_args.bin` | 5,201 |
| `output/real-last4/config.json` | 2,489 |
| `output/real-last4/eval_results.json` | 341 |
| `output/real-last4/loss.png` | 50,719 |
| `output/real-last4/model.safetensors` | 1,261,811,572 |
| `output/real-last4/preprocessor_config.json` | 223 |
| `output/real-last4/test_results.json` | 2,373 |
| `output/real-last4/test_results_0.7threshold.json` | 2,374 |
| `output/real-last4/train_results.json` | 223 |
| `output/real-last4/trainer_state.json` | 9,662 |
| `output/real-last4/training_args.bin` | 5,201 |

### `output/last4-threshold/` — 2,926,823,698 bytes (2.726 GiB)

| File | Bytes |
|---|---:|
| `output/last4-threshold/all_results.json` | 519 |
| `output/last4-threshold/checkpoint-2250/config.json` | 2,489 |
| `output/last4-threshold/checkpoint-2250/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold/checkpoint-2250/optimizer.pt` | 403,143,371 |
| `output/last4-threshold/checkpoint-2250/rng_state.pth` | 14,645 |
| `output/last4-threshold/checkpoint-2250/scaler.pt` | 1,383 |
| `output/last4-threshold/checkpoint-2250/scheduler.pt` | 1,465 |
| `output/last4-threshold/checkpoint-2250/trainer_state.json` | 8,522 |
| `output/last4-threshold/checkpoint-2250/training_args.bin` | 5,201 |
| `output/last4-threshold/config.json` | 2,489 |
| `output/last4-threshold/eval_results.json` | 332 |
| `output/last4-threshold/loss_plot.png` | 2,398 |
| `output/last4-threshold/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold/preprocessor_config.json` | 223 |
| `output/last4-threshold/test_results.json` | 2,378 |
| `output/last4-threshold/train_results.json` | 223 |
| `output/last4-threshold/trainer_state.json` | 9,715 |
| `output/last4-threshold/training_args.bin` | 5,201 |

### `output/last4-threshold-bce-pos_weight/` — 2,926,823,772 bytes (2.726 GiB)

| File | Bytes |
|---|---:|
| `output/last4-threshold-bce-pos_weight/all_results.json` | 527 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/config.json` | 2,489 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/optimizer.pt` | 403,143,371 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/rng_state.pth` | 14,645 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/scaler.pt` | 1,383 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/scheduler.pt` | 1,465 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/trainer_state.json` | 8,534 |
| `output/last4-threshold-bce-pos_weight/checkpoint-2250/training_args.bin` | 5,201 |
| `output/last4-threshold-bce-pos_weight/config.json` | 2,489 |
| `output/last4-threshold-bce-pos_weight/eval_results.json` | 341 |
| `output/last4-threshold-bce-pos_weight/loss_plot.png` | 2,398 |
| `output/last4-threshold-bce-pos_weight/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold-bce-pos_weight/preprocessor_config.json` | 223 |
| `output/last4-threshold-bce-pos_weight/test_results.json` | 2,404 |
| `output/last4-threshold-bce-pos_weight/train_results.json` | 222 |
| `output/last4-threshold-bce-pos_weight/trainer_state.json` | 9,735 |
| `output/last4-threshold-bce-pos_weight/training_args.bin` | 5,201 |

### `output/last4-threshold-bce-pos_weight-5epoch/` — 2,926,849,573 bytes (2.726 GiB)

| File | Bytes |
|---|---:|
| `output/last4-threshold-bce-pos_weight-5epoch/all_results.json` | 518 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/config.json` | 2,489 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/optimizer.pt` | 403,143,371 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/rng_state.pth` | 14,709 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/scaler.pt` | 1,383 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/scheduler.pt` | 1,465 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/trainer_state.json` | 15,635 |
| `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/training_args.bin` | 5,201 |
| `output/last4-threshold-bce-pos_weight-5epoch/config.json` | 2,489 |
| `output/last4-threshold-bce-pos_weight-5epoch/eval_results.json` | 326 |
| `output/last4-threshold-bce-pos_weight-5epoch/loss_plot.png` | 2,398 |
| `output/last4-threshold-bce-pos_weight-5epoch/model.safetensors` | 1,261,811,572 |
| `output/last4-threshold-bce-pos_weight-5epoch/preprocessor_config.json` | 223 |
| `output/last4-threshold-bce-pos_weight-5epoch/test_results.json` | 2,418 |
| `output/last4-threshold-bce-pos_weight-5epoch/test_results0.7threshold.json` | 2,410 |
| `output/last4-threshold-bce-pos_weight-5epoch/test_results_best_model.json` | 2,401 |
| `output/last4-threshold-bce-pos_weight-5epoch/train_results.json` | 214 |
| `output/last4-threshold-bce-pos_weight-5epoch/trainer_state.json` | 23,578 |
| `output/last4-threshold-bce-pos_weight-5epoch/training_args.bin` | 5,201 |

Total: **11,707,365,493 bytes (10.903 GiB)** across 75 files.

## Appendix: full saved JSON artifacts

The following blocks reproduce every JSON file under the output directory, including root and checkpoint configs, metrics, trainer states, and test reports. The binary training_args.bin files are not JSON; their effective settings are summarized above.

`train_loss` and the `loss` entries in `log_history` use the training dataset.
The `eval_*` fields use the validation dataset.
The `test_*` fields and the per-corpus scores in `test_results*.json` use the test dataset.

### `output/last4-threshold/all_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.9323308270676691,
    "eval_f1": 0.765625,
    "eval_loss": 1.0243600606918335,
    "eval_precision": 0.7205882352941176,
    "eval_recall": 0.8166666666666667,
    "eval_runtime": 40.3841,
    "eval_samples_per_second": 33.033,
    "eval_steps_per_second": 6.612,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.0453168670654296,
    "train_runtime": 1094.0181,
    "train_samples_per_second": 11.426,
    "train_steps_per_second": 2.285
}
```

### `output/last4-threshold/checkpoint-2250/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold/checkpoint-2250/trainer_state.json`

```json
{
  "best_global_step": 2250,
  "best_metric": 0.7688311688311689,
  "best_model_checkpoint": "output/last4-threshold\\checkpoint-2250",
  "epoch": 1.7334360554699537,
  "eval_steps": 250,
  "global_step": 2250,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 1.2726349830627441,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.044776382446289,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.48174113035202026,
      "learning_rate": 4.602e-06,
      "loss": 1.0339328002929689,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9187969924812031,
      "eval_f1": 0.7352941176470589,
      "eval_loss": 1.0314157009124756,
      "eval_precision": 0.6578947368421053,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 47.1252,
      "eval_samples_per_second": 28.308,
      "eval_steps_per_second": 5.666,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2532304525375366,
      "learning_rate": 4.402e-06,
      "loss": 1.0936260986328126,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.3503980040550232,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.0604270172119141,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.3186018466949463,
      "learning_rate": 4.002e-06,
      "loss": 1.0493799591064452,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.7582697201017812,
      "eval_loss": 1.0265605449676514,
      "eval_precision": 0.6995305164319249,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 50.1468,
      "eval_samples_per_second": 26.602,
      "eval_steps_per_second": 5.324,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 2.4791452884674072,
      "learning_rate": 3.802e-06,
      "loss": 1.0510005950927734,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.369703084230423,
      "learning_rate": 3.6020000000000004e-06,
      "loss": 1.0491207885742186,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9308270676691729,
      "eval_f1": 0.764102564102564,
      "eval_loss": 1.026402473449707,
      "eval_precision": 0.7095238095238096,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 41.7943,
      "eval_samples_per_second": 31.918,
      "eval_steps_per_second": 6.388,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 0.572993278503418,
      "learning_rate": 3.404e-06,
      "loss": 1.0576481628417969,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.12155318260192871,
      "learning_rate": 3.2040000000000006e-06,
      "loss": 1.0540684509277343,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.43807482719421387,
      "learning_rate": 3.0040000000000004e-06,
      "loss": 1.0438546752929687,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7621483375959079,
      "eval_loss": 1.026595115661621,
      "eval_precision": 0.7061611374407583,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 40.4069,
      "eval_samples_per_second": 33.014,
      "eval_steps_per_second": 6.608,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.2399736642837524,
      "learning_rate": 2.804e-06,
      "loss": 1.0309109497070312,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.42766958475112915,
      "learning_rate": 2.6040000000000004e-06,
      "loss": 1.0548622131347656,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7609254498714653,
      "eval_loss": 1.0257450342178345,
      "eval_precision": 0.7081339712918661,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 42.5706,
      "eval_samples_per_second": 31.336,
      "eval_steps_per_second": 6.272,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.8756765127182007,
      "learning_rate": 2.4060000000000003e-06,
      "loss": 1.0535675811767578,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.15491925179958344,
      "learning_rate": 2.206e-06,
      "loss": 1.035362548828125,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 0.9916305541992188,
      "learning_rate": 2.0060000000000004e-06,
      "loss": 1.0249982452392579,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.9263157894736842,
      "eval_f1": 0.755,
      "eval_loss": 1.0268876552581787,
      "eval_precision": 0.6863636363636364,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 45.5473,
      "eval_samples_per_second": 29.288,
      "eval_steps_per_second": 5.862,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.552219569683075,
      "learning_rate": 1.8060000000000002e-06,
      "loss": 1.0416698455810547,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.4512782692909241,
      "learning_rate": 1.606e-06,
      "loss": 1.0510819244384766,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.759493670886076,
      "eval_loss": 1.0263655185699463,
      "eval_precision": 0.6976744186046512,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 44.1809,
      "eval_samples_per_second": 30.194,
      "eval_steps_per_second": 6.043,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.3925023674964905,
      "learning_rate": 1.4060000000000002e-06,
      "loss": 1.0420036315917969,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 0.7039409279823303,
      "learning_rate": 1.2060000000000002e-06,
      "loss": 1.0242678833007812,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.519882321357727,
      "learning_rate": 1.006e-06,
      "loss": 1.0327339935302735,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9308270676691729,
      "eval_f1": 0.7628865979381443,
      "eval_loss": 1.0248810052871704,
      "eval_precision": 0.7115384615384616,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 43.7288,
      "eval_samples_per_second": 30.506,
      "eval_steps_per_second": 6.106,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.4329576790332794,
      "learning_rate": 8.060000000000001e-07,
      "loss": 1.0417181396484374,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.21874479949474335,
      "learning_rate": 6.060000000000001e-07,
      "loss": 1.035989761352539,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9330827067669173,
      "eval_f1": 0.7688311688311689,
      "eval_loss": 1.0245256423950195,
      "eval_precision": 0.7219512195121951,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 46.0838,
      "eval_samples_per_second": 28.947,
      "eval_steps_per_second": 5.794,
      "step": 2250
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": false
      },
      "attributes": {}
    }
  },
  "total_flos": 2.3847244722e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/last4-threshold/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold/eval_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.9323308270676691,
    "eval_f1": 0.765625,
    "eval_loss": 1.0243600606918335,
    "eval_precision": 0.7205882352941176,
    "eval_recall": 0.8166666666666667,
    "eval_runtime": 40.3841,
    "eval_samples_per_second": 33.033,
    "eval_steps_per_second": 6.612
}
```

### `output/last4-threshold/preprocessor_config.json`

```json
{
  "do_normalize": true,
  "feature_extractor_type": "Wav2Vec2FeatureExtractor",
  "feature_size": 1,
  "padding_side": "right",
  "padding_value": 0.0,
  "return_attention_mask": true,
  "sampling_rate": 16000
}
```

### `output/last4-threshold/test_results.json`

```json
{
  "model_dir": "output/last4-threshold",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.5,
  "trainer_metrics": {
    "test_loss": 1.1778604984283447,
    "test_model_preparation_time": 0.0102,
    "test_runtime": 135.3261,
    "test_samples_per_second": 19.309,
    "test_steps_per_second": 3.865
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.7784156142365097,
        "precision": 0.600253807106599,
        "recall": 0.6417910447761194,
        "f1": 0.620327868852459
      },
      "frame_level": {
        "accuracy": 0.9122428533335382,
        "precision": 0.45229926567954737,
        "recall": 0.40821370852742656,
        "f1": 0.4291271977100272
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.7620904836193447,
        "precision": 0.41509433962264153,
        "recall": 0.8839285714285714,
        "f1": 0.5649072753209701
      },
      "frame_level": {
        "accuracy": 0.9226830391267227,
        "precision": 0.24185643497332865,
        "recall": 0.5752930568079351,
        "f1": 0.3405455897211049
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.9069767441860465,
        "precision": 0.9,
        "recall": 0.9545454545454546,
        "f1": 0.9264705882352942
      },
      "frame_level": {
        "accuracy": 0.8266462357353119,
        "precision": 0.6694482208991609,
        "recall": 0.7095299612441618,
        "f1": 0.6889065778999928
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7724014336917563,
        "precision": 0.8713450292397661,
        "recall": 0.3910761154855643,
        "f1": 0.5398550724637681
      },
      "frame_level": {
        "accuracy": 0.916599911678015,
        "precision": 0.8354893824749817,
        "recall": 0.1802480187462152,
        "f1": 0.29652409312398487
      }
    }
  }
}
```

### `output/last4-threshold/train_results.json`

```json
{
    "epoch": 1.926040061633282,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.0453168670654296,
    "train_runtime": 1094.0181,
    "train_samples_per_second": 11.426,
    "train_steps_per_second": 2.285
}
```

### `output/last4-threshold/trainer_state.json`

```json
{
  "best_global_step": 2250,
  "best_metric": 0.7688311688311689,
  "best_model_checkpoint": "output/last4-threshold\\checkpoint-2250",
  "epoch": 1.926040061633282,
  "eval_steps": 250,
  "global_step": 2500,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 1.2726349830627441,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.044776382446289,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.48174113035202026,
      "learning_rate": 4.602e-06,
      "loss": 1.0339328002929689,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9187969924812031,
      "eval_f1": 0.7352941176470589,
      "eval_loss": 1.0314157009124756,
      "eval_precision": 0.6578947368421053,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 47.1252,
      "eval_samples_per_second": 28.308,
      "eval_steps_per_second": 5.666,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2532304525375366,
      "learning_rate": 4.402e-06,
      "loss": 1.0936260986328126,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.3503980040550232,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.0604270172119141,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.3186018466949463,
      "learning_rate": 4.002e-06,
      "loss": 1.0493799591064452,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.7582697201017812,
      "eval_loss": 1.0265605449676514,
      "eval_precision": 0.6995305164319249,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 50.1468,
      "eval_samples_per_second": 26.602,
      "eval_steps_per_second": 5.324,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 2.4791452884674072,
      "learning_rate": 3.802e-06,
      "loss": 1.0510005950927734,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.369703084230423,
      "learning_rate": 3.6020000000000004e-06,
      "loss": 1.0491207885742186,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9308270676691729,
      "eval_f1": 0.764102564102564,
      "eval_loss": 1.026402473449707,
      "eval_precision": 0.7095238095238096,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 41.7943,
      "eval_samples_per_second": 31.918,
      "eval_steps_per_second": 6.388,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 0.572993278503418,
      "learning_rate": 3.404e-06,
      "loss": 1.0576481628417969,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.12155318260192871,
      "learning_rate": 3.2040000000000006e-06,
      "loss": 1.0540684509277343,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.43807482719421387,
      "learning_rate": 3.0040000000000004e-06,
      "loss": 1.0438546752929687,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7621483375959079,
      "eval_loss": 1.026595115661621,
      "eval_precision": 0.7061611374407583,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 40.4069,
      "eval_samples_per_second": 33.014,
      "eval_steps_per_second": 6.608,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.2399736642837524,
      "learning_rate": 2.804e-06,
      "loss": 1.0309109497070312,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.42766958475112915,
      "learning_rate": 2.6040000000000004e-06,
      "loss": 1.0548622131347656,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7609254498714653,
      "eval_loss": 1.0257450342178345,
      "eval_precision": 0.7081339712918661,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 42.5706,
      "eval_samples_per_second": 31.336,
      "eval_steps_per_second": 6.272,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.8756765127182007,
      "learning_rate": 2.4060000000000003e-06,
      "loss": 1.0535675811767578,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.15491925179958344,
      "learning_rate": 2.206e-06,
      "loss": 1.035362548828125,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 0.9916305541992188,
      "learning_rate": 2.0060000000000004e-06,
      "loss": 1.0249982452392579,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.9263157894736842,
      "eval_f1": 0.755,
      "eval_loss": 1.0268876552581787,
      "eval_precision": 0.6863636363636364,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 45.5473,
      "eval_samples_per_second": 29.288,
      "eval_steps_per_second": 5.862,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.552219569683075,
      "learning_rate": 1.8060000000000002e-06,
      "loss": 1.0416698455810547,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.4512782692909241,
      "learning_rate": 1.606e-06,
      "loss": 1.0510819244384766,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.759493670886076,
      "eval_loss": 1.0263655185699463,
      "eval_precision": 0.6976744186046512,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 44.1809,
      "eval_samples_per_second": 30.194,
      "eval_steps_per_second": 6.043,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.3925023674964905,
      "learning_rate": 1.4060000000000002e-06,
      "loss": 1.0420036315917969,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 0.7039409279823303,
      "learning_rate": 1.2060000000000002e-06,
      "loss": 1.0242678833007812,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.519882321357727,
      "learning_rate": 1.006e-06,
      "loss": 1.0327339935302735,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9308270676691729,
      "eval_f1": 0.7628865979381443,
      "eval_loss": 1.0248810052871704,
      "eval_precision": 0.7115384615384616,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 43.7288,
      "eval_samples_per_second": 30.506,
      "eval_steps_per_second": 6.106,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.4329576790332794,
      "learning_rate": 8.060000000000001e-07,
      "loss": 1.0417181396484374,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.21874479949474335,
      "learning_rate": 6.060000000000001e-07,
      "loss": 1.035989761352539,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9330827067669173,
      "eval_f1": 0.7688311688311689,
      "eval_loss": 1.0245256423950195,
      "eval_precision": 0.7219512195121951,
      "eval_recall": 0.8222222222222222,
      "eval_runtime": 46.0838,
      "eval_samples_per_second": 28.947,
      "eval_steps_per_second": 5.794,
      "step": 2250
    },
    {
      "epoch": 1.7719568567026194,
      "grad_norm": 0.3815596103668213,
      "learning_rate": 4.06e-07,
      "loss": 1.048518524169922,
      "step": 2300
    },
    {
      "epoch": 1.8489984591679507,
      "grad_norm": 0.7419751882553101,
      "learning_rate": 2.0600000000000002e-07,
      "loss": 1.035152359008789,
      "step": 2400
    },
    {
      "epoch": 1.926040061633282,
      "grad_norm": 0.6233906149864197,
      "learning_rate": 6e-09,
      "loss": 1.0422491455078124,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "eval_accuracy": 0.9323308270676691,
      "eval_f1": 0.765625,
      "eval_loss": 1.0243600606918335,
      "eval_precision": 0.7205882352941176,
      "eval_recall": 0.8166666666666667,
      "eval_runtime": 41.2874,
      "eval_samples_per_second": 32.31,
      "eval_steps_per_second": 6.467,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "step": 2500,
      "total_flos": 2.649693858e+18,
      "train_loss": 1.0453168670654296,
      "train_runtime": 1094.0181,
      "train_samples_per_second": 11.426,
      "train_steps_per_second": 2.285
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": true
      },
      "attributes": {}
    }
  },
  "total_flos": 2.649693858e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/last4-threshold-bce-pos_weight/all_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.9240601503759398,
    "eval_f1": 0.749379652605459,
    "eval_loss": 1.0669386386871338,
    "eval_precision": 0.6771300448430493,
    "eval_recall": 0.8388888888888889,
    "eval_runtime": 59.6261,
    "eval_samples_per_second": 22.373,
    "eval_steps_per_second": 4.478,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.1208517059326173,
    "train_runtime": 1410.0105,
    "train_samples_per_second": 8.865,
    "train_steps_per_second": 1.773
}
```

### `output/last4-threshold-bce-pos_weight/checkpoint-2250/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold-bce-pos_weight/checkpoint-2250/trainer_state.json`

```json
{
  "best_global_step": 2250,
  "best_metric": 0.749379652605459,
  "best_model_checkpoint": "output/last4-threshold-bce-pos_weight\\checkpoint-2250",
  "epoch": 1.7334360554699537,
  "eval_steps": 250,
  "global_step": 2250,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 2.43097186088562,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.1466961669921876,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.5433843731880188,
      "learning_rate": 4.602e-06,
      "loss": 1.1055838012695312,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9135338345864662,
      "eval_f1": 0.7242206235011991,
      "eval_loss": 1.0785236358642578,
      "eval_precision": 0.6371308016877637,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 59.6619,
      "eval_samples_per_second": 22.359,
      "eval_steps_per_second": 4.475,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2976630926132202,
      "learning_rate": 4.402e-06,
      "loss": 1.2042943572998046,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.46663832664489746,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.1429506683349608,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.46214383840560913,
      "learning_rate": 4.004e-06,
      "loss": 1.1088208770751953,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9165413533834587,
      "eval_f1": 0.7312348668280871,
      "eval_loss": 1.070388913154602,
      "eval_precision": 0.648068669527897,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 58.3425,
      "eval_samples_per_second": 22.865,
      "eval_steps_per_second": 4.576,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 4.790950298309326,
      "learning_rate": 3.8040000000000003e-06,
      "loss": 1.1331805419921874,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.5370804667472839,
      "learning_rate": 3.604e-06,
      "loss": 1.1234330749511718,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9180451127819549,
      "eval_f1": 0.7347931873479319,
      "eval_loss": 1.069632887840271,
      "eval_precision": 0.6536796536796536,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 58.0477,
      "eval_samples_per_second": 22.981,
      "eval_steps_per_second": 4.6,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 1.1782433986663818,
      "learning_rate": 3.404e-06,
      "loss": 1.1387161254882812,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.15262490510940552,
      "learning_rate": 3.2040000000000006e-06,
      "loss": 1.1219046020507812,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.49820196628570557,
      "learning_rate": 3.0040000000000004e-06,
      "loss": 1.1280057525634766,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0689553022384644,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.4246,
      "eval_samples_per_second": 23.23,
      "eval_steps_per_second": 4.65,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.670012354850769,
      "learning_rate": 2.804e-06,
      "loss": 1.10735107421875,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.5244975686073303,
      "learning_rate": 2.6040000000000004e-06,
      "loss": 1.1310182952880858,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9225563909774436,
      "eval_f1": 0.745679012345679,
      "eval_loss": 1.0683232545852661,
      "eval_precision": 0.6711111111111111,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.1056,
      "eval_samples_per_second": 23.36,
      "eval_steps_per_second": 4.676,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.9102848768234253,
      "learning_rate": 2.4060000000000003e-06,
      "loss": 1.121304473876953,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.1980772763490677,
      "learning_rate": 2.206e-06,
      "loss": 1.1169003295898436,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 1.9011774063110352,
      "learning_rate": 2.0060000000000004e-06,
      "loss": 1.0992802429199218,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.912781954887218,
      "eval_f1": 0.722488038277512,
      "eval_loss": 1.0692981481552124,
      "eval_precision": 0.634453781512605,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.0076,
      "eval_samples_per_second": 23.4,
      "eval_steps_per_second": 4.684,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.6844983696937561,
      "learning_rate": 1.8060000000000002e-06,
      "loss": 1.1188623809814453,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.949830949306488,
      "learning_rate": 1.606e-06,
      "loss": 1.1256754302978516,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9172932330827067,
      "eval_f1": 0.7330097087378641,
      "eval_loss": 1.0688458681106567,
      "eval_precision": 0.6508620689655172,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 62.6103,
      "eval_samples_per_second": 21.306,
      "eval_steps_per_second": 4.264,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.35878559947013855,
      "learning_rate": 1.4060000000000002e-06,
      "loss": 1.1217671966552734,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 0.9344009757041931,
      "learning_rate": 1.2060000000000002e-06,
      "loss": 1.0888870239257813,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.7647625207901001,
      "learning_rate": 1.006e-06,
      "loss": 1.0965414428710938,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0673515796661377,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 63.7568,
      "eval_samples_per_second": 20.923,
      "eval_steps_per_second": 4.188,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.5392561554908752,
      "learning_rate": 8.060000000000001e-07,
      "loss": 1.1046837615966796,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.2996928095817566,
      "learning_rate": 6.060000000000001e-07,
      "loss": 1.0997732543945313,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9240601503759398,
      "eval_f1": 0.749379652605459,
      "eval_loss": 1.0671061277389526,
      "eval_precision": 0.6771300448430493,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 60.3825,
      "eval_samples_per_second": 22.092,
      "eval_steps_per_second": 4.422,
      "step": 2250
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": false
      },
      "attributes": {}
    }
  },
  "total_flos": 2.3847244722e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/last4-threshold-bce-pos_weight/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold-bce-pos_weight/eval_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.9240601503759398,
    "eval_f1": 0.749379652605459,
    "eval_loss": 1.0669386386871338,
    "eval_precision": 0.6771300448430493,
    "eval_recall": 0.8388888888888889,
    "eval_runtime": 59.6261,
    "eval_samples_per_second": 22.373,
    "eval_steps_per_second": 4.478
}
```

### `output/last4-threshold-bce-pos_weight/preprocessor_config.json`

```json
{
  "do_normalize": true,
  "feature_extractor_type": "Wav2Vec2FeatureExtractor",
  "feature_size": 1,
  "padding_side": "right",
  "padding_value": 0.0,
  "return_attention_mask": true,
  "sampling_rate": 16000
}
```

### `output/last4-threshold-bce-pos_weight/test_results.json`

```json
{
  "model_dir": "output/last4-threshold-bce-pos_weight",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.5,
  "trainer_metrics": {
    "test_loss": 1.3418645858764648,
    "test_model_preparation_time": 0.0075,
    "test_runtime": 121.3926,
    "test_samples_per_second": 21.525,
    "test_steps_per_second": 4.308
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.7676999617298125,
        "precision": 0.5786924939467313,
        "recall": 0.6485753052917232,
        "f1": 0.6116442738323736
      },
      "frame_level": {
        "accuracy": 0.9049587457025631,
        "precision": 0.4185228899324477,
        "recall": 0.4526774679831054,
        "f1": 0.4349306801500571
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.7402496099843994,
        "precision": 0.3920792079207921,
        "recall": 0.8839285714285714,
        "f1": 0.5432098765432098
      },
      "frame_level": {
        "accuracy": 0.9095811970014617,
        "precision": 0.22033251811797439,
        "recall": 0.632487440422517,
        "f1": 0.3268158748647974
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.9023255813953488,
        "precision": 0.8827586206896552,
        "recall": 0.9696969696969697,
        "f1": 0.924187725631769
      },
      "frame_level": {
        "accuracy": 0.8102611664448836,
        "precision": 0.61812106918239,
        "recall": 0.7813276358938687,
        "f1": 0.6902076109379801
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7732974910394266,
        "precision": 0.8636363636363636,
        "recall": 0.3989501312335958,
        "f1": 0.5457809694793537
      },
      "frame_level": {
        "accuracy": 0.9177373139846566,
        "precision": 0.8083670715249662,
        "recall": 0.20502356441378583,
        "f1": 0.3270886713991683
      }
    }
  }
}
```

### `output/last4-threshold-bce-pos_weight/train_results.json`

```json
{
    "epoch": 1.926040061633282,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.1208517059326173,
    "train_runtime": 1410.0105,
    "train_samples_per_second": 8.865,
    "train_steps_per_second": 1.773
}
```

### `output/last4-threshold-bce-pos_weight/trainer_state.json`

```json
{
  "best_global_step": 2250,
  "best_metric": 0.749379652605459,
  "best_model_checkpoint": "output/last4-threshold-bce-pos_weight\\checkpoint-2250",
  "epoch": 1.926040061633282,
  "eval_steps": 250,
  "global_step": 2500,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 2.43097186088562,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.1466961669921876,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.5433843731880188,
      "learning_rate": 4.602e-06,
      "loss": 1.1055838012695312,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9135338345864662,
      "eval_f1": 0.7242206235011991,
      "eval_loss": 1.0785236358642578,
      "eval_precision": 0.6371308016877637,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 59.6619,
      "eval_samples_per_second": 22.359,
      "eval_steps_per_second": 4.475,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2976630926132202,
      "learning_rate": 4.402e-06,
      "loss": 1.2042943572998046,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.46663832664489746,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.1429506683349608,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.46214383840560913,
      "learning_rate": 4.004e-06,
      "loss": 1.1088208770751953,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9165413533834587,
      "eval_f1": 0.7312348668280871,
      "eval_loss": 1.070388913154602,
      "eval_precision": 0.648068669527897,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 58.3425,
      "eval_samples_per_second": 22.865,
      "eval_steps_per_second": 4.576,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 4.790950298309326,
      "learning_rate": 3.8040000000000003e-06,
      "loss": 1.1331805419921874,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.5370804667472839,
      "learning_rate": 3.604e-06,
      "loss": 1.1234330749511718,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9180451127819549,
      "eval_f1": 0.7347931873479319,
      "eval_loss": 1.069632887840271,
      "eval_precision": 0.6536796536796536,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 58.0477,
      "eval_samples_per_second": 22.981,
      "eval_steps_per_second": 4.6,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 1.1782433986663818,
      "learning_rate": 3.404e-06,
      "loss": 1.1387161254882812,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.15262490510940552,
      "learning_rate": 3.2040000000000006e-06,
      "loss": 1.1219046020507812,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.49820196628570557,
      "learning_rate": 3.0040000000000004e-06,
      "loss": 1.1280057525634766,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0689553022384644,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.4246,
      "eval_samples_per_second": 23.23,
      "eval_steps_per_second": 4.65,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.670012354850769,
      "learning_rate": 2.804e-06,
      "loss": 1.10735107421875,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.5244975686073303,
      "learning_rate": 2.6040000000000004e-06,
      "loss": 1.1310182952880858,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9225563909774436,
      "eval_f1": 0.745679012345679,
      "eval_loss": 1.0683232545852661,
      "eval_precision": 0.6711111111111111,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.1056,
      "eval_samples_per_second": 23.36,
      "eval_steps_per_second": 4.676,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.9102848768234253,
      "learning_rate": 2.4060000000000003e-06,
      "loss": 1.121304473876953,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.1980772763490677,
      "learning_rate": 2.206e-06,
      "loss": 1.1169003295898436,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 1.9011774063110352,
      "learning_rate": 2.0060000000000004e-06,
      "loss": 1.0992802429199218,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.912781954887218,
      "eval_f1": 0.722488038277512,
      "eval_loss": 1.0692981481552124,
      "eval_precision": 0.634453781512605,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 57.0076,
      "eval_samples_per_second": 23.4,
      "eval_steps_per_second": 4.684,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.6844983696937561,
      "learning_rate": 1.8060000000000002e-06,
      "loss": 1.1188623809814453,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.949830949306488,
      "learning_rate": 1.606e-06,
      "loss": 1.1256754302978516,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9172932330827067,
      "eval_f1": 0.7330097087378641,
      "eval_loss": 1.0688458681106567,
      "eval_precision": 0.6508620689655172,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 62.6103,
      "eval_samples_per_second": 21.306,
      "eval_steps_per_second": 4.264,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.35878559947013855,
      "learning_rate": 1.4060000000000002e-06,
      "loss": 1.1217671966552734,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 0.9344009757041931,
      "learning_rate": 1.2060000000000002e-06,
      "loss": 1.0888870239257813,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.7647625207901001,
      "learning_rate": 1.006e-06,
      "loss": 1.0965414428710938,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0673515796661377,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 63.7568,
      "eval_samples_per_second": 20.923,
      "eval_steps_per_second": 4.188,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.5392561554908752,
      "learning_rate": 8.060000000000001e-07,
      "loss": 1.1046837615966796,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.2996928095817566,
      "learning_rate": 6.060000000000001e-07,
      "loss": 1.0997732543945313,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9240601503759398,
      "eval_f1": 0.749379652605459,
      "eval_loss": 1.0671061277389526,
      "eval_precision": 0.6771300448430493,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 60.3825,
      "eval_samples_per_second": 22.092,
      "eval_steps_per_second": 4.422,
      "step": 2250
    },
    {
      "epoch": 1.7719568567026194,
      "grad_norm": 0.4366380274295807,
      "learning_rate": 4.06e-07,
      "loss": 1.1230814361572266,
      "step": 2300
    },
    {
      "epoch": 1.8489984591679507,
      "grad_norm": 0.86673504114151,
      "learning_rate": 2.0600000000000002e-07,
      "loss": 1.0964637756347657,
      "step": 2400
    },
    {
      "epoch": 1.926040061633282,
      "grad_norm": 0.8154739737510681,
      "learning_rate": 6e-09,
      "loss": 1.1161165618896485,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "eval_accuracy": 0.9240601503759398,
      "eval_f1": 0.749379652605459,
      "eval_loss": 1.0669386386871338,
      "eval_precision": 0.6771300448430493,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 59.7381,
      "eval_samples_per_second": 22.331,
      "eval_steps_per_second": 4.47,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "step": 2500,
      "total_flos": 2.649693858e+18,
      "train_loss": 1.1208517059326173,
      "train_runtime": 1410.0105,
      "train_samples_per_second": 8.865,
      "train_steps_per_second": 1.773
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": true
      },
      "attributes": {}
    }
  },
  "total_flos": 2.649693858e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/all_results.json`

```json
{
    "epoch": 5.0,
    "eval_accuracy": 0.937593984962406,
    "eval_f1": 0.7844155844155845,
    "eval_loss": 1.0600684881210327,
    "eval_precision": 0.7365853658536585,
    "eval_recall": 0.8388888888888889,
    "eval_runtime": 40.413,
    "eval_samples_per_second": 33.009,
    "eval_steps_per_second": 6.607,
    "total_flos": 6.878605255367997e+18,
    "train_loss": 1.1119172271117224,
    "train_runtime": 2794.494,
    "train_samples_per_second": 11.617,
    "train_steps_per_second": 2.322
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/checkpoint-4250/trainer_state.json`

```json
{
  "best_global_step": 4250,
  "best_metric": 0.7905759162303665,
  "best_model_checkpoint": "output/last4-threshold-bce-pos_weight-5epoch\\checkpoint-4250",
  "epoch": 3.2742681047765796,
  "eval_steps": 250,
  "global_step": 4250,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 2.4338269233703613,
      "learning_rate": 4.923728813559322e-06,
      "loss": 1.146600875854492,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.5440480709075928,
      "learning_rate": 4.846687211093991e-06,
      "loss": 1.105336685180664,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9142857142857143,
      "eval_f1": 0.7259615384615384,
      "eval_loss": 1.0781038999557495,
      "eval_precision": 0.6398305084745762,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.4677,
      "eval_samples_per_second": 29.999,
      "eval_steps_per_second": 6.004,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2986074686050415,
      "learning_rate": 4.76964560862866e-06,
      "loss": 1.203167953491211,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.47519585490226746,
      "learning_rate": 4.692604006163328e-06,
      "loss": 1.141661148071289,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.4574362337589264,
      "learning_rate": 4.615562403697997e-06,
      "loss": 1.1077206420898438,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9172932330827067,
      "eval_f1": 0.7330097087378641,
      "eval_loss": 1.0699336528778076,
      "eval_precision": 0.6508620689655172,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 50.9054,
      "eval_samples_per_second": 26.205,
      "eval_steps_per_second": 5.245,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 4.832921504974365,
      "learning_rate": 4.538520801232666e-06,
      "loss": 1.1323192596435547,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.5353931784629822,
      "learning_rate": 4.4614791987673345e-06,
      "loss": 1.1223321533203126,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0691829919815063,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 51.8904,
      "eval_samples_per_second": 25.708,
      "eval_steps_per_second": 5.145,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 1.1874908208847046,
      "learning_rate": 4.385208012326656e-06,
      "loss": 1.1379230499267579,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.14388060569763184,
      "learning_rate": 4.308166409861326e-06,
      "loss": 1.1216917419433594,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.5149042010307312,
      "learning_rate": 4.231124807395995e-06,
      "loss": 1.127150192260742,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9180451127819549,
      "eval_f1": 0.7347931873479319,
      "eval_loss": 1.0692734718322754,
      "eval_precision": 0.6536796536796536,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 41.8693,
      "eval_samples_per_second": 31.861,
      "eval_steps_per_second": 6.377,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.6614055633544922,
      "learning_rate": 4.154083204930663e-06,
      "loss": 1.1065441131591798,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.5397829413414001,
      "learning_rate": 4.077041602465331e-06,
      "loss": 1.1298625946044922,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9225563909774436,
      "eval_f1": 0.745679012345679,
      "eval_loss": 1.0677918195724487,
      "eval_precision": 0.6711111111111111,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 50.7264,
      "eval_samples_per_second": 26.298,
      "eval_steps_per_second": 5.264,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.8640580177307129,
      "learning_rate": 4.000770416024654e-06,
      "loss": 1.1198784637451171,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.19093066453933716,
      "learning_rate": 3.923728813559322e-06,
      "loss": 1.1166393280029296,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 1.8003649711608887,
      "learning_rate": 3.846687211093991e-06,
      "loss": 1.0969795989990234,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.9135338345864662,
      "eval_f1": 0.7306791569086651,
      "eval_loss": 1.0697916746139526,
      "eval_precision": 0.631578947368421,
      "eval_recall": 0.8666666666666667,
      "eval_runtime": 43.2762,
      "eval_samples_per_second": 30.825,
      "eval_steps_per_second": 6.17,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.7861856818199158,
      "learning_rate": 3.76964560862866e-06,
      "loss": 1.1178981018066407,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.9528835415840149,
      "learning_rate": 3.6926040061633282e-06,
      "loss": 1.1231359100341798,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9203007518796993,
      "eval_f1": 0.7414634146341463,
      "eval_loss": 1.0682185888290405,
      "eval_precision": 0.6608695652173913,
      "eval_recall": 0.8444444444444444,
      "eval_runtime": 50.4042,
      "eval_samples_per_second": 26.466,
      "eval_steps_per_second": 5.297,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.3577258288860321,
      "learning_rate": 3.6155624036979973e-06,
      "loss": 1.1192387390136718,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 1.0921233892440796,
      "learning_rate": 3.538520801232666e-06,
      "loss": 1.087195510864258,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.714766800403595,
      "learning_rate": 3.4614791987673347e-06,
      "loss": 1.0947793579101563,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7740259740259741,
      "eval_loss": 1.064577579498291,
      "eval_precision": 0.7268292682926829,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 50.4303,
      "eval_samples_per_second": 26.452,
      "eval_steps_per_second": 5.294,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.6386408805847168,
      "learning_rate": 3.384437596302003e-06,
      "loss": 1.105514678955078,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.2747904062271118,
      "learning_rate": 3.3073959938366725e-06,
      "loss": 1.09925048828125,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.759493670886076,
      "eval_loss": 1.0654878616333008,
      "eval_precision": 0.6976744186046512,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 49.8434,
      "eval_samples_per_second": 26.764,
      "eval_steps_per_second": 5.357,
      "step": 2250
    },
    {
      "epoch": 1.7719568567026194,
      "grad_norm": 0.4230302572250366,
      "learning_rate": 3.230354391371341e-06,
      "loss": 1.1206832122802735,
      "step": 2300
    },
    {
      "epoch": 1.8489984591679507,
      "grad_norm": 0.8375375866889954,
      "learning_rate": 3.1533127889060095e-06,
      "loss": 1.0932826232910156,
      "step": 2400
    },
    {
      "epoch": 1.926040061633282,
      "grad_norm": 0.7574402689933777,
      "learning_rate": 3.076271186440678e-06,
      "loss": 1.1149388122558594,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "eval_accuracy": 0.9315789473684211,
      "eval_f1": 0.7672634271099744,
      "eval_loss": 1.064065933227539,
      "eval_precision": 0.7109004739336493,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 47.121,
      "eval_samples_per_second": 28.31,
      "eval_steps_per_second": 5.666,
      "step": 2500
    },
    {
      "epoch": 2.0030816640986133,
      "grad_norm": 0.556226909160614,
      "learning_rate": 2.9992295839753473e-06,
      "loss": 1.1216915130615235,
      "step": 2600
    },
    {
      "epoch": 2.0801232665639446,
      "grad_norm": 0.2747175097465515,
      "learning_rate": 2.9221879815100156e-06,
      "loss": 1.0856340789794923,
      "step": 2700
    },
    {
      "epoch": 2.1186440677966103,
      "eval_accuracy": 0.9353383458646617,
      "eval_f1": 0.7760416666666666,
      "eval_loss": 1.0633258819580078,
      "eval_precision": 0.7303921568627451,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 45.1407,
      "eval_samples_per_second": 29.552,
      "eval_steps_per_second": 5.915,
      "step": 2750
    },
    {
      "epoch": 2.157164869029276,
      "grad_norm": 2.382925271987915,
      "learning_rate": 2.8451463790446842e-06,
      "loss": 1.1162930297851563,
      "step": 2800
    },
    {
      "epoch": 2.2342064714946073,
      "grad_norm": 0.5738393664360046,
      "learning_rate": 2.768104776579353e-06,
      "loss": 1.1386200714111328,
      "step": 2900
    },
    {
      "epoch": 2.3112480739599386,
      "grad_norm": 0.5316790342330933,
      "learning_rate": 2.691063174114022e-06,
      "loss": 1.1052466583251954,
      "step": 3000
    },
    {
      "epoch": 2.3112480739599386,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7633587786259542,
      "eval_loss": 1.0638161897659302,
      "eval_precision": 0.704225352112676,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 46.1779,
      "eval_samples_per_second": 28.888,
      "eval_steps_per_second": 5.782,
      "step": 3000
    },
    {
      "epoch": 2.3882896764252695,
      "grad_norm": 4.0902910232543945,
      "learning_rate": 2.6140215716486903e-06,
      "loss": 1.1107292938232423,
      "step": 3100
    },
    {
      "epoch": 2.4653312788906008,
      "grad_norm": 0.44701412320137024,
      "learning_rate": 2.536979969183359e-06,
      "loss": 1.0908001708984374,
      "step": 3200
    },
    {
      "epoch": 2.5038520801232664,
      "eval_accuracy": 0.9315789473684211,
      "eval_f1": 0.769620253164557,
      "eval_loss": 1.0632673501968384,
      "eval_precision": 0.7069767441860465,
      "eval_recall": 0.8444444444444444,
      "eval_runtime": 44.7218,
      "eval_samples_per_second": 29.829,
      "eval_steps_per_second": 5.97,
      "step": 3250
    },
    {
      "epoch": 2.542372881355932,
      "grad_norm": 1.1974661350250244,
      "learning_rate": 2.459938366718028e-06,
      "loss": 1.11303955078125,
      "step": 3300
    },
    {
      "epoch": 2.6194144838212634,
      "grad_norm": 0.7932834625244141,
      "learning_rate": 2.382896764252697e-06,
      "loss": 1.075697021484375,
      "step": 3400
    },
    {
      "epoch": 2.6964560862865947,
      "grad_norm": 0.9171141982078552,
      "learning_rate": 2.3058551617873655e-06,
      "loss": 1.0848707580566406,
      "step": 3500
    },
    {
      "epoch": 2.6964560862865947,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7763496143958869,
      "eval_loss": 1.062409520149231,
      "eval_precision": 0.722488038277512,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.6804,
      "eval_samples_per_second": 29.856,
      "eval_steps_per_second": 5.976,
      "step": 3500
    },
    {
      "epoch": 2.773497688751926,
      "grad_norm": 3.419982433319092,
      "learning_rate": 2.228813559322034e-06,
      "loss": 1.1200616455078125,
      "step": 3600
    },
    {
      "epoch": 2.8505392912172574,
      "grad_norm": 1.2321640253067017,
      "learning_rate": 2.151771956856703e-06,
      "loss": 1.1241634368896485,
      "step": 3700
    },
    {
      "epoch": 2.889060092449923,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7763496143958869,
      "eval_loss": 1.062382459640503,
      "eval_precision": 0.722488038277512,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 42.5912,
      "eval_samples_per_second": 31.321,
      "eval_steps_per_second": 6.269,
      "step": 3750
    },
    {
      "epoch": 2.9275808936825887,
      "grad_norm": 2.73336124420166,
      "learning_rate": 2.0747303543913716e-06,
      "loss": 1.1117569732666015,
      "step": 3800
    },
    {
      "epoch": 3.00462249614792,
      "grad_norm": 0.21364045143127441,
      "learning_rate": 1.9976887519260403e-06,
      "loss": 1.1145266723632812,
      "step": 3900
    },
    {
      "epoch": 3.0816640986132513,
      "grad_norm": 0.3978815972805023,
      "learning_rate": 1.920647149460709e-06,
      "loss": 1.1007058715820313,
      "step": 4000
    },
    {
      "epoch": 3.0816640986132513,
      "eval_accuracy": 0.9390977443609022,
      "eval_f1": 0.7885117493472585,
      "eval_loss": 1.061710238456726,
      "eval_precision": 0.7438423645320197,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.2746,
      "eval_samples_per_second": 30.13,
      "eval_steps_per_second": 6.031,
      "step": 4000
    },
    {
      "epoch": 3.1587057010785826,
      "grad_norm": 0.2656030058860779,
      "learning_rate": 1.8436055469953777e-06,
      "loss": 1.104266128540039,
      "step": 4100
    },
    {
      "epoch": 3.2357473035439135,
      "grad_norm": 0.1911260187625885,
      "learning_rate": 1.7665639445300463e-06,
      "loss": 1.093263168334961,
      "step": 4200
    },
    {
      "epoch": 3.2742681047765796,
      "eval_accuracy": 0.9398496240601504,
      "eval_f1": 0.7905759162303665,
      "eval_loss": 1.0607868432998657,
      "eval_precision": 0.7475247524752475,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.665,
      "eval_samples_per_second": 32.805,
      "eval_steps_per_second": 6.566,
      "step": 4250
    }
  ],
  "logging_steps": 100,
  "max_steps": 6490,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 5,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": false
      },
      "attributes": {}
    }
  },
  "total_flos": 4.5044795586e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/eval_results.json`

```json
{
    "epoch": 5.0,
    "eval_accuracy": 0.937593984962406,
    "eval_f1": 0.7844155844155845,
    "eval_loss": 1.0600684881210327,
    "eval_precision": 0.7365853658536585,
    "eval_recall": 0.8388888888888889,
    "eval_runtime": 40.413,
    "eval_samples_per_second": 33.009,
    "eval_steps_per_second": 6.607
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/preprocessor_config.json`

```json
{
  "do_normalize": true,
  "feature_extractor_type": "Wav2Vec2FeatureExtractor",
  "feature_size": 1,
  "padding_side": "right",
  "padding_value": 0.0,
  "return_attention_mask": true,
  "sampling_rate": 16000
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/test_results.json`

```json
{
  "model_dir": "output/last4-threshold-bce-pos_weight-5epoch",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.5,
  "trainer_metrics": {
    "test_loss": 1.3241111040115356,
    "test_model_preparation_time": 0.0057,
    "test_runtime": 80.6795,
    "test_samples_per_second": 32.387,
    "test_steps_per_second": 6.482
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.7895139686184462, 
        "precision": 0.616729088639201, 
        "recall": 0.6702849389416553, 
        "f1": 0.6423927178153446 
      },
      "frame_level": {
        "accuracy": 0.9099834412196217, 
        "precision": 0.4441028098337526, 
        "recall": 0.45312563660315347, 
        "f1": 0.4485688549495167 
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.7745709828393136,
        "precision": 0.4298056155507559,
        "recall": 0.8883928571428571,
        "f1": 0.5793304221251819
      },
      "frame_level": {
        "accuracy": 0.9183805747645378,
        "precision": 0.23887949049656682,
        "recall": 0.6184464768774958,
        "f1": 0.3446394601773088
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.9023255813953488,
        "precision": 0.87248322147651,
        "recall": 0.9848484848484849,
        "f1": 0.9252669039145908
      },
      "frame_level": {
        "accuracy": 0.8151000712394317,
        "precision": 0.6260687143761875,
        "recall": 0.7858988373248534,
        "f1": 0.6969376514650805
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7849462365591398,
        "precision": 0.873015873015873,
        "recall": 0.4330708661417323,
        "f1": 0.5789473684210527
      },
      "frame_level": {
        "accuracy": 0.9184613488615707,
        "precision": 0.8218016340883235,
        "recall": 0.2092098680919407,
        "f1": 0.3335152151101784
      }
    }
  }
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/test_results0.7threshold.json`

```json
{
  "model_dir": "output/last4-threshold-bce-pos_weight-5epoch",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.7,
  "trainer_metrics": {
    "test_loss": 1.3241111040115356,
    "test_model_preparation_time": 0.0105,
    "test_runtime": 85.2819,
    "test_samples_per_second": 30.64,
    "test_steps_per_second": 6.133
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.8140068886337543,
        "precision": 0.6988906497622821,
        "recall": 0.5983717774762551,
        "f1": 0.6447368421052632
      },
      "frame_level": {
        "accuracy": 0.920659410358181,
        "precision": 0.5130019942908536,
        "recall": 0.3563347955400432,
        "f1": 0.4205515351140817
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.843213728549142,
        "precision": 0.5322128851540616,
        "recall": 0.8482142857142857,
        "f1": 0.6540447504302926
      },
      "frame_level": {
        "accuracy": 0.9394280069197037,
        "precision": 0.2840082104870312,
        "recall": 0.4901455622826227,
        "f1": 0.3596323338295409
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.9023255813953488,
        "precision": 0.9111111111111111,
        "recall": 0.9318181818181818,
        "f1": 0.9213483146067416
      },
      "frame_level": {
        "accuracy": 0.838864470341546,
        "precision": 0.7257545494895694,
        "recall": 0.6499552817251316,
        "f1": 0.6857667103538663
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7634408602150538,
        "precision": 0.920863309352518,
        "recall": 0.3359580052493438,
        "f1": 0.49230769230769234
      },
      "frame_level": {
        "accuracy": 0.9147230694970782,
        "precision": 0.8767188240872451,
        "recall": 0.14604670756430846,
        "f1": 0.25038367789112576
      }
    }
  }
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/test_results_best_model.json`

```json
{
  "model_dir": "output/last4-threshold-bce-pos_weight-5epoch",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.7,
  "trainer_metrics": {
    "test_loss": 1.332629680633545,
    "test_model_preparation_time": 0.0106,
    "test_runtime": 114.8934,
    "test_samples_per_second": 22.743,
    "test_steps_per_second": 4.552
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.8128587830080367,
        "precision": 0.6993569131832797,
        "recall": 0.5902306648575305,
        "f1": 0.6401766004415012
      },
      "frame_level": {
        "accuracy": 0.9208481519237923,
        "precision": 0.5150236056653597,
        "recall": 0.34963942797387043,
        "f1": 0.416514993407269
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.84399375975039,
        "precision": 0.5338983050847458,
        "recall": 0.84375,
        "f1": 0.6539792387543253
      },
      "frame_level": {
        "accuracy": 0.9400068839429795,
        "precision": 0.2845228120953614,
        "recall": 0.48119283782043026,
        "f1": 0.3576009955964005
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.8883720930232558,
        "precision": 0.9090909090909091,
        "recall": 0.9090909090909091,
        "f1": 0.9090909090909091
      },
      "frame_level": {
        "accuracy": 0.8395903060607283,
        "precision": 0.7326743921835946,
        "recall": 0.640862565835238,
        "f1": 0.6836999734958918
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7625448028673835,
        "precision": 0.9264705882352942,
        "recall": 0.33070866141732286,
        "f1": 0.4874274661508704
      },
      "frame_level": {
        "accuracy": 0.9143610520586212,
        "precision": 0.8775710088148874,
        "recall": 0.1415444564387457,
        "f1": 0.24377083002697986
      }
    }
  }
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/train_results.json`

```json
{
    "epoch": 5.0,
    "total_flos": 6.878605255367997e+18,
    "train_loss": 1.1119172271117224,
    "train_runtime": 2794.494,
    "train_samples_per_second": 11.617,
    "train_steps_per_second": 2.322
}
```

### `output/last4-threshold-bce-pos_weight-5epoch/trainer_state.json`

```json
{
  "best_global_step": 4250,
  "best_metric": 0.7905759162303665,
  "best_model_checkpoint": "output/last4-threshold-bce-pos_weight-5epoch\\checkpoint-4250",
  "epoch": 5.0,
  "eval_steps": 250,
  "global_step": 6490,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 2.4338269233703613,
      "learning_rate": 4.923728813559322e-06,
      "loss": 1.146600875854492,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.5440480709075928,
      "learning_rate": 4.846687211093991e-06,
      "loss": 1.105336685180664,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.9142857142857143,
      "eval_f1": 0.7259615384615384,
      "eval_loss": 1.0781038999557495,
      "eval_precision": 0.6398305084745762,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.4677,
      "eval_samples_per_second": 29.999,
      "eval_steps_per_second": 6.004,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.2986074686050415,
      "learning_rate": 4.76964560862866e-06,
      "loss": 1.203167953491211,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.47519585490226746,
      "learning_rate": 4.692604006163328e-06,
      "loss": 1.141661148071289,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.4574362337589264,
      "learning_rate": 4.615562403697997e-06,
      "loss": 1.1077206420898438,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9172932330827067,
      "eval_f1": 0.7330097087378641,
      "eval_loss": 1.0699336528778076,
      "eval_precision": 0.6508620689655172,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 50.9054,
      "eval_samples_per_second": 26.205,
      "eval_steps_per_second": 5.245,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 4.832921504974365,
      "learning_rate": 4.538520801232666e-06,
      "loss": 1.1323192596435547,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.5353931784629822,
      "learning_rate": 4.4614791987673345e-06,
      "loss": 1.1223321533203126,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.9218045112781955,
      "eval_f1": 0.7438423645320197,
      "eval_loss": 1.0691829919815063,
      "eval_precision": 0.668141592920354,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 51.8904,
      "eval_samples_per_second": 25.708,
      "eval_steps_per_second": 5.145,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 1.1874908208847046,
      "learning_rate": 4.385208012326656e-06,
      "loss": 1.1379230499267579,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.14388060569763184,
      "learning_rate": 4.308166409861326e-06,
      "loss": 1.1216917419433594,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.5149042010307312,
      "learning_rate": 4.231124807395995e-06,
      "loss": 1.127150192260742,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.9180451127819549,
      "eval_f1": 0.7347931873479319,
      "eval_loss": 1.0692734718322754,
      "eval_precision": 0.6536796536796536,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 41.8693,
      "eval_samples_per_second": 31.861,
      "eval_steps_per_second": 6.377,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.6614055633544922,
      "learning_rate": 4.154083204930663e-06,
      "loss": 1.1065441131591798,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.5397829413414001,
      "learning_rate": 4.077041602465331e-06,
      "loss": 1.1298625946044922,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.9225563909774436,
      "eval_f1": 0.745679012345679,
      "eval_loss": 1.0677918195724487,
      "eval_precision": 0.6711111111111111,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 50.7264,
      "eval_samples_per_second": 26.298,
      "eval_steps_per_second": 5.264,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.8640580177307129,
      "learning_rate": 4.000770416024654e-06,
      "loss": 1.1198784637451171,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.19093066453933716,
      "learning_rate": 3.923728813559322e-06,
      "loss": 1.1166393280029296,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 1.8003649711608887,
      "learning_rate": 3.846687211093991e-06,
      "loss": 1.0969795989990234,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.9135338345864662,
      "eval_f1": 0.7306791569086651,
      "eval_loss": 1.0697916746139526,
      "eval_precision": 0.631578947368421,
      "eval_recall": 0.8666666666666667,
      "eval_runtime": 43.2762,
      "eval_samples_per_second": 30.825,
      "eval_steps_per_second": 6.17,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.7861856818199158,
      "learning_rate": 3.76964560862866e-06,
      "loss": 1.1178981018066407,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.9528835415840149,
      "learning_rate": 3.6926040061633282e-06,
      "loss": 1.1231359100341798,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.9203007518796993,
      "eval_f1": 0.7414634146341463,
      "eval_loss": 1.0682185888290405,
      "eval_precision": 0.6608695652173913,
      "eval_recall": 0.8444444444444444,
      "eval_runtime": 50.4042,
      "eval_samples_per_second": 26.466,
      "eval_steps_per_second": 5.297,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.3577258288860321,
      "learning_rate": 3.6155624036979973e-06,
      "loss": 1.1192387390136718,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 1.0921233892440796,
      "learning_rate": 3.538520801232666e-06,
      "loss": 1.087195510864258,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.714766800403595,
      "learning_rate": 3.4614791987673347e-06,
      "loss": 1.0947793579101563,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7740259740259741,
      "eval_loss": 1.064577579498291,
      "eval_precision": 0.7268292682926829,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 50.4303,
      "eval_samples_per_second": 26.452,
      "eval_steps_per_second": 5.294,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.6386408805847168,
      "learning_rate": 3.384437596302003e-06,
      "loss": 1.105514678955078,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.2747904062271118,
      "learning_rate": 3.3073959938366725e-06,
      "loss": 1.09925048828125,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.9285714285714286,
      "eval_f1": 0.759493670886076,
      "eval_loss": 1.0654878616333008,
      "eval_precision": 0.6976744186046512,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 49.8434,
      "eval_samples_per_second": 26.764,
      "eval_steps_per_second": 5.357,
      "step": 2250
    },
    {
      "epoch": 1.7719568567026194,
      "grad_norm": 0.4230302572250366,
      "learning_rate": 3.230354391371341e-06,
      "loss": 1.1206832122802735,
      "step": 2300
    },
    {
      "epoch": 1.8489984591679507,
      "grad_norm": 0.8375375866889954,
      "learning_rate": 3.1533127889060095e-06,
      "loss": 1.0932826232910156,
      "step": 2400
    },
    {
      "epoch": 1.926040061633282,
      "grad_norm": 0.7574402689933777,
      "learning_rate": 3.076271186440678e-06,
      "loss": 1.1149388122558594,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "eval_accuracy": 0.9315789473684211,
      "eval_f1": 0.7672634271099744,
      "eval_loss": 1.064065933227539,
      "eval_precision": 0.7109004739336493,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 47.121,
      "eval_samples_per_second": 28.31,
      "eval_steps_per_second": 5.666,
      "step": 2500
    },
    {
      "epoch": 2.0030816640986133,
      "grad_norm": 0.556226909160614,
      "learning_rate": 2.9992295839753473e-06,
      "loss": 1.1216915130615235,
      "step": 2600
    },
    {
      "epoch": 2.0801232665639446,
      "grad_norm": 0.2747175097465515,
      "learning_rate": 2.9221879815100156e-06,
      "loss": 1.0856340789794923,
      "step": 2700
    },
    {
      "epoch": 2.1186440677966103,
      "eval_accuracy": 0.9353383458646617,
      "eval_f1": 0.7760416666666666,
      "eval_loss": 1.0633258819580078,
      "eval_precision": 0.7303921568627451,
      "eval_recall": 0.8277777777777777,
      "eval_runtime": 45.1407,
      "eval_samples_per_second": 29.552,
      "eval_steps_per_second": 5.915,
      "step": 2750
    },
    {
      "epoch": 2.157164869029276,
      "grad_norm": 2.382925271987915,
      "learning_rate": 2.8451463790446842e-06,
      "loss": 1.1162930297851563,
      "step": 2800
    },
    {
      "epoch": 2.2342064714946073,
      "grad_norm": 0.5738393664360046,
      "learning_rate": 2.768104776579353e-06,
      "loss": 1.1386200714111328,
      "step": 2900
    },
    {
      "epoch": 2.3112480739599386,
      "grad_norm": 0.5316790342330933,
      "learning_rate": 2.691063174114022e-06,
      "loss": 1.1052466583251954,
      "step": 3000
    },
    {
      "epoch": 2.3112480739599386,
      "eval_accuracy": 0.9300751879699248,
      "eval_f1": 0.7633587786259542,
      "eval_loss": 1.0638161897659302,
      "eval_precision": 0.704225352112676,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 46.1779,
      "eval_samples_per_second": 28.888,
      "eval_steps_per_second": 5.782,
      "step": 3000
    },
    {
      "epoch": 2.3882896764252695,
      "grad_norm": 4.0902910232543945,
      "learning_rate": 2.6140215716486903e-06,
      "loss": 1.1107292938232423,
      "step": 3100
    },
    {
      "epoch": 2.4653312788906008,
      "grad_norm": 0.44701412320137024,
      "learning_rate": 2.536979969183359e-06,
      "loss": 1.0908001708984374,
      "step": 3200
    },
    {
      "epoch": 2.5038520801232664,
      "eval_accuracy": 0.9315789473684211,
      "eval_f1": 0.769620253164557,
      "eval_loss": 1.0632673501968384,
      "eval_precision": 0.7069767441860465,
      "eval_recall": 0.8444444444444444,
      "eval_runtime": 44.7218,
      "eval_samples_per_second": 29.829,
      "eval_steps_per_second": 5.97,
      "step": 3250
    },
    {
      "epoch": 2.542372881355932,
      "grad_norm": 1.1974661350250244,
      "learning_rate": 2.459938366718028e-06,
      "loss": 1.11303955078125,
      "step": 3300
    },
    {
      "epoch": 2.6194144838212634,
      "grad_norm": 0.7932834625244141,
      "learning_rate": 2.382896764252697e-06,
      "loss": 1.075697021484375,
      "step": 3400
    },
    {
      "epoch": 2.6964560862865947,
      "grad_norm": 0.9171141982078552,
      "learning_rate": 2.3058551617873655e-06,
      "loss": 1.0848707580566406,
      "step": 3500
    },
    {
      "epoch": 2.6964560862865947,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7763496143958869,
      "eval_loss": 1.062409520149231,
      "eval_precision": 0.722488038277512,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.6804,
      "eval_samples_per_second": 29.856,
      "eval_steps_per_second": 5.976,
      "step": 3500
    },
    {
      "epoch": 2.773497688751926,
      "grad_norm": 3.419982433319092,
      "learning_rate": 2.228813559322034e-06,
      "loss": 1.1200616455078125,
      "step": 3600
    },
    {
      "epoch": 2.8505392912172574,
      "grad_norm": 1.2321640253067017,
      "learning_rate": 2.151771956856703e-06,
      "loss": 1.1241634368896485,
      "step": 3700
    },
    {
      "epoch": 2.889060092449923,
      "eval_accuracy": 0.9345864661654135,
      "eval_f1": 0.7763496143958869,
      "eval_loss": 1.062382459640503,
      "eval_precision": 0.722488038277512,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 42.5912,
      "eval_samples_per_second": 31.321,
      "eval_steps_per_second": 6.269,
      "step": 3750
    },
    {
      "epoch": 2.9275808936825887,
      "grad_norm": 2.73336124420166,
      "learning_rate": 2.0747303543913716e-06,
      "loss": 1.1117569732666015,
      "step": 3800
    },
    {
      "epoch": 3.00462249614792,
      "grad_norm": 0.21364045143127441,
      "learning_rate": 1.9976887519260403e-06,
      "loss": 1.1145266723632812,
      "step": 3900
    },
    {
      "epoch": 3.0816640986132513,
      "grad_norm": 0.3978815972805023,
      "learning_rate": 1.920647149460709e-06,
      "loss": 1.1007058715820313,
      "step": 4000
    },
    {
      "epoch": 3.0816640986132513,
      "eval_accuracy": 0.9390977443609022,
      "eval_f1": 0.7885117493472585,
      "eval_loss": 1.061710238456726,
      "eval_precision": 0.7438423645320197,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 44.2746,
      "eval_samples_per_second": 30.13,
      "eval_steps_per_second": 6.031,
      "step": 4000
    },
    {
      "epoch": 3.1587057010785826,
      "grad_norm": 0.2656030058860779,
      "learning_rate": 1.8436055469953777e-06,
      "loss": 1.104266128540039,
      "step": 4100
    },
    {
      "epoch": 3.2357473035439135,
      "grad_norm": 0.1911260187625885,
      "learning_rate": 1.7665639445300463e-06,
      "loss": 1.093263168334961,
      "step": 4200
    },
    {
      "epoch": 3.2742681047765796,
      "eval_accuracy": 0.9398496240601504,
      "eval_f1": 0.7905759162303665,
      "eval_loss": 1.0607868432998657,
      "eval_precision": 0.7475247524752475,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.665,
      "eval_samples_per_second": 32.805,
      "eval_steps_per_second": 6.566,
      "step": 4250
    },
    {
      "epoch": 3.312788906009245,
      "grad_norm": 0.9904240965843201,
      "learning_rate": 1.689522342064715e-06,
      "loss": 1.1636956787109376,
      "step": 4300
    },
    {
      "epoch": 3.389830508474576,
      "grad_norm": 0.18499284982681274,
      "learning_rate": 1.6124807395993837e-06,
      "loss": 1.1147669219970704,
      "step": 4400
    },
    {
      "epoch": 3.4668721109399074,
      "grad_norm": 0.08030527085065842,
      "learning_rate": 1.5354391371340524e-06,
      "loss": 1.0940360260009765,
      "step": 4500
    },
    {
      "epoch": 3.4668721109399074,
      "eval_accuracy": 0.9398496240601504,
      "eval_f1": 0.7894736842105263,
      "eval_loss": 1.0603575706481934,
      "eval_precision": 0.75,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 40.4008,
      "eval_samples_per_second": 33.019,
      "eval_steps_per_second": 6.609,
      "step": 4500
    },
    {
      "epoch": 3.5439137134052388,
      "grad_norm": 0.16673113405704498,
      "learning_rate": 1.4583975346687213e-06,
      "loss": 1.1216481018066407,
      "step": 4600
    },
    {
      "epoch": 3.62095531587057,
      "grad_norm": 0.43695738911628723,
      "learning_rate": 1.3813559322033898e-06,
      "loss": 1.068705062866211,
      "step": 4700
    },
    {
      "epoch": 3.6594761171032357,
      "eval_accuracy": 0.9398496240601504,
      "eval_f1": 0.7894736842105263,
      "eval_loss": 1.0601589679718018,
      "eval_precision": 0.75,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 40.8941,
      "eval_samples_per_second": 32.621,
      "eval_steps_per_second": 6.529,
      "step": 4750
    },
    {
      "epoch": 3.6979969183359014,
      "grad_norm": 0.3127995729446411,
      "learning_rate": 1.3043143297380587e-06,
      "loss": 1.117115478515625,
      "step": 4800
    },
    {
      "epoch": 3.7750385208012327,
      "grad_norm": 1.8860732316970825,
      "learning_rate": 1.2272727272727274e-06,
      "loss": 1.124263153076172,
      "step": 4900
    },
    {
      "epoch": 3.852080123266564,
      "grad_norm": 1.5431947708129883,
      "learning_rate": 1.150231124807396e-06,
      "loss": 1.0904459381103515,
      "step": 5000
    },
    {
      "epoch": 3.852080123266564,
      "eval_accuracy": 0.9390977443609022,
      "eval_f1": 0.7885117493472585,
      "eval_loss": 1.060138463973999,
      "eval_precision": 0.7438423645320197,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.4613,
      "eval_samples_per_second": 32.97,
      "eval_steps_per_second": 6.599,
      "step": 5000
    },
    {
      "epoch": 3.9291217257318953,
      "grad_norm": 0.1347169131040573,
      "learning_rate": 1.0731895223420648e-06,
      "loss": 1.0985494232177735,
      "step": 5100
    },
    {
      "epoch": 4.006163328197227,
      "grad_norm": 3.0984699726104736,
      "learning_rate": 9.961479198767335e-07,
      "loss": 1.110744400024414,
      "step": 5200
    },
    {
      "epoch": 4.044684129429892,
      "eval_accuracy": 0.937593984962406,
      "eval_f1": 0.7844155844155845,
      "eval_loss": 1.0606292486190796,
      "eval_precision": 0.7365853658536585,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.3975,
      "eval_samples_per_second": 33.022,
      "eval_steps_per_second": 6.609,
      "step": 5250
    },
    {
      "epoch": 4.083204930662558,
      "grad_norm": 0.484982967376709,
      "learning_rate": 9.191063174114022e-07,
      "loss": 1.1173947906494142,
      "step": 5300
    },
    {
      "epoch": 4.160246533127889,
      "grad_norm": 2.935312032699585,
      "learning_rate": 8.420647149460709e-07,
      "loss": 1.1217742919921876,
      "step": 5400
    },
    {
      "epoch": 4.237288135593221,
      "grad_norm": 0.7753543853759766,
      "learning_rate": 7.65793528505393e-07,
      "loss": 1.139602508544922,
      "step": 5500
    },
    {
      "epoch": 4.237288135593221,
      "eval_accuracy": 0.9398496240601504,
      "eval_f1": 0.7894736842105263,
      "eval_loss": 1.059831142425537,
      "eval_precision": 0.75,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 40.2755,
      "eval_samples_per_second": 33.122,
      "eval_steps_per_second": 6.629,
      "step": 5500
    },
    {
      "epoch": 4.314329738058552,
      "grad_norm": 2.100094795227051,
      "learning_rate": 6.887519260400618e-07,
      "loss": 1.1030253601074218,
      "step": 5600
    },
    {
      "epoch": 4.391371340523883,
      "grad_norm": 0.5721883773803711,
      "learning_rate": 6.117103235747305e-07,
      "loss": 1.1010347747802733,
      "step": 5700
    },
    {
      "epoch": 4.429892141756548,
      "eval_accuracy": 0.9390977443609022,
      "eval_f1": 0.7874015748031497,
      "eval_loss": 1.0600275993347168,
      "eval_precision": 0.746268656716418,
      "eval_recall": 0.8333333333333334,
      "eval_runtime": 40.4192,
      "eval_samples_per_second": 33.004,
      "eval_steps_per_second": 6.606,
      "step": 5750
    },
    {
      "epoch": 4.4684129429892145,
      "grad_norm": 0.3439512848854065,
      "learning_rate": 5.354391371340524e-07,
      "loss": 1.0963206481933594,
      "step": 5800
    },
    {
      "epoch": 4.545454545454545,
      "grad_norm": 0.5800875425338745,
      "learning_rate": 4.5839753466872116e-07,
      "loss": 1.112634811401367,
      "step": 5900
    },
    {
      "epoch": 4.622496147919877,
      "grad_norm": 5.8196516036987305,
      "learning_rate": 3.813559322033899e-07,
      "loss": 1.0884274291992186,
      "step": 6000
    },
    {
      "epoch": 4.622496147919877,
      "eval_accuracy": 0.9390977443609022,
      "eval_f1": 0.7885117493472585,
      "eval_loss": 1.0599007606506348,
      "eval_precision": 0.7438423645320197,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.2834,
      "eval_samples_per_second": 33.115,
      "eval_steps_per_second": 6.628,
      "step": 6000
    },
    {
      "epoch": 4.699537750385208,
      "grad_norm": 1.0011197328567505,
      "learning_rate": 3.043143297380586e-07,
      "loss": 1.096024932861328,
      "step": 6100
    },
    {
      "epoch": 4.776579352850539,
      "grad_norm": 0.22639235854148865,
      "learning_rate": 2.2727272727272729e-07,
      "loss": 1.1124633026123047,
      "step": 6200
    },
    {
      "epoch": 4.815100154083205,
      "eval_accuracy": 0.937593984962406,
      "eval_f1": 0.7844155844155845,
      "eval_loss": 1.0601091384887695,
      "eval_precision": 0.7365853658536585,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.3714,
      "eval_samples_per_second": 33.043,
      "eval_steps_per_second": 6.614,
      "step": 6250
    },
    {
      "epoch": 4.85362095531587,
      "grad_norm": 0.9104397296905518,
      "learning_rate": 1.50231124807396e-07,
      "loss": 1.0833112335205077,
      "step": 6300
    },
    {
      "epoch": 4.9306625577812015,
      "grad_norm": 0.3136224150657654,
      "learning_rate": 7.318952234206472e-08,
      "loss": 1.088296890258789,
      "step": 6400
    },
    {
      "epoch": 5.0,
      "eval_accuracy": 0.937593984962406,
      "eval_f1": 0.7844155844155845,
      "eval_loss": 1.0600684881210327,
      "eval_precision": 0.7365853658536585,
      "eval_recall": 0.8388888888888889,
      "eval_runtime": 40.2727,
      "eval_samples_per_second": 33.124,
      "eval_steps_per_second": 6.63,
      "step": 6490
    },
    {
      "epoch": 5.0,
      "step": 6490,
      "total_flos": 6.878605255367997e+18,
      "train_loss": 1.1119172271117224,
      "train_runtime": 2794.494,
      "train_samples_per_second": 11.617,
      "train_steps_per_second": 2.322
    }
  ],
  "logging_steps": 100,
  "max_steps": 6490,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 5,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": true
      },
      "attributes": {}
    }
  },
  "total_flos": 6.878605255367997e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/real-last4/all_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.8984962406015038,
    "eval_f1": 0.7019867549668874,
    "eval_loss": 1.0243618488311768,
    "eval_precision": 0.5824175824175825,
    "eval_recall": 0.8833333333333333,
    "eval_runtime": 38.6221,
    "eval_samples_per_second": 34.54,
    "eval_steps_per_second": 6.913,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.0453130279541016,
    "train_runtime": 1032.8183,
    "train_samples_per_second": 12.103,
    "train_steps_per_second": 2.421
}
```

### `output/real-last4/checkpoint-500/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/real-last4/checkpoint-500/trainer_state.json`

```json
{
  "best_global_step": 500,
  "best_metric": 0.7024608501118568,
  "best_model_checkpoint": "output/real-last4\\checkpoint-500",
  "epoch": 0.3852080123266564,
  "eval_steps": 250,
  "global_step": 500,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 1.2726349830627441,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.044776382446289,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.48183512687683105,
      "learning_rate": 4.602e-06,
      "loss": 1.033930892944336,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.8984962406015038,
      "eval_f1": 0.697986577181208,
      "eval_loss": 1.0314157009124756,
      "eval_precision": 0.5842696629213483,
      "eval_recall": 0.8666666666666667,
      "eval_runtime": 45.7143,
      "eval_samples_per_second": 29.181,
      "eval_steps_per_second": 5.841,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.25315308570861816,
      "learning_rate": 4.402e-06,
      "loss": 1.093612518310547,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.3498237729072571,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.060428466796875,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.3218991756439209,
      "learning_rate": 4.002e-06,
      "loss": 1.0493721771240234,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9,
      "eval_f1": 0.7024608501118568,
      "eval_loss": 1.0265477895736694,
      "eval_precision": 0.5880149812734082,
      "eval_recall": 0.8722222222222222,
      "eval_runtime": 44.3446,
      "eval_samples_per_second": 30.083,
      "eval_steps_per_second": 6.021,
      "step": 500
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": false
      },
      "attributes": {}
    }
  },
  "total_flos": 5.299387716e+17,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```

### `output/real-last4/config.json`

```json
{
  "activation_dropout": 0.05,
  "adapter_attn_dim": null,
  "adapter_kernel_size": 3,
  "adapter_stride": 2,
  "add_adapter": false,
  "apply_spec_augment": true,
  "architectures": [
    "Wav2Vec2ForAudioFrameClassification"
  ],
  "attention_dropout": 0.1,
  "bos_token_id": 1,
  "classifier_proj_size": 256,
  "codevector_dim": 256,
  "contrastive_logits_temperature": 0.1,
  "conv_bias": true,
  "conv_dim": [
    512,
    512,
    512,
    512,
    512,
    512,
    512
  ],
  "conv_kernel": [
    10,
    3,
    3,
    3,
    3,
    2,
    2
  ],
  "conv_stride": [
    5,
    2,
    2,
    2,
    2,
    2,
    2
  ],
  "ctc_loss_reduction": "mean",
  "ctc_zero_infinity": true,
  "diversity_loss_weight": 0.1,
  "do_stable_layer_norm": true,
  "dtype": "float32",
  "eos_token_id": 2,
  "feat_extract_activation": "gelu",
  "feat_extract_dropout": 0.0,
  "feat_extract_norm": "layer",
  "feat_proj_dropout": 0.05,
  "feat_quantizer_dropout": 0.0,
  "final_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout": 0.05,
  "hidden_size": 1024,
  "id2label": {
    "0": "laughter"
  },
  "initializer_range": 0.02,
  "intermediate_size": 4096,
  "label2id": {
    "laughter": 0
  },
  "layer_norm_eps": 1e-05,
  "layerdrop": 0.05,
  "mask_channel_length": 10,
  "mask_channel_min_space": 1,
  "mask_channel_other": 0.0,
  "mask_channel_prob": 0.0,
  "mask_channel_selection": "static",
  "mask_feature_length": 10,
  "mask_feature_min_masks": 0,
  "mask_feature_prob": 0.0,
  "mask_time_length": 10,
  "mask_time_min_masks": 2,
  "mask_time_min_space": 1,
  "mask_time_other": 0.0,
  "mask_time_prob": 0.05,
  "mask_time_selection": "static",
  "model_type": "wav2vec2",
  "num_adapter_layers": 3,
  "num_attention_heads": 16,
  "num_codevector_groups": 2,
  "num_codevectors_per_group": 320,
  "num_conv_pos_embedding_groups": 16,
  "num_conv_pos_embeddings": 128,
  "num_feat_extract_layers": 7,
  "num_hidden_layers": 24,
  "num_negatives": 100,
  "output_hidden_size": 1024,
  "pad_token_id": 0,
  "proj_codevector_dim": 256,
  "tdnn_dilation": [
    1,
    2,
    3,
    1,
    1
  ],
  "tdnn_dim": [
    512,
    512,
    512,
    512,
    1500
  ],
  "tdnn_kernel": [
    5,
    3,
    3,
    1,
    1
  ],
  "transformers_version": "5.20.2",
  "use_cache": false,
  "use_weighted_layer_sum": false,
  "vocab_size": 33,
  "xvector_output_dim": 512
}
```

### `output/real-last4/eval_results.json`

```json
{
    "epoch": 1.926040061633282,
    "eval_accuracy": 0.8984962406015038,
    "eval_f1": 0.7019867549668874,
    "eval_loss": 1.0243618488311768,
    "eval_precision": 0.5824175824175825,
    "eval_recall": 0.8833333333333333,
    "eval_runtime": 38.6221,
    "eval_samples_per_second": 34.54,
    "eval_steps_per_second": 6.913
}
```

### `output/real-last4/preprocessor_config.json`

```json
{
  "do_normalize": true,
  "feature_extractor_type": "Wav2Vec2FeatureExtractor",
  "feature_size": 1,
  "padding_side": "right",
  "padding_value": 0.0,
  "return_attention_mask": true,
  "sampling_rate": 16000
}
```

### `output/real-last4/test_results.json`

```json
{
  "model_dir": "output/real-last4",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.5,
  "trainer_metrics": {
    "test_loss": 1.1778841018676758,
    "test_model_preparation_time": 0.0081,
    "test_runtime": 139.0167,
    "test_samples_per_second": 18.796,
    "test_steps_per_second": 3.762
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.7784156142365097,
        "precision": 0.600253807106599,
        "recall": 0.6417910447761194,
        "f1": 0.620327868852459
      },
      "frame_level": {
        "accuracy": 0.9122329773213841,
        "precision": 0.4522365827603328,
        "recall": 0.4082001276601524,
        "f1": 0.42909148012791226
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.7620904836193447,
        "precision": 0.41509433962264153,
        "recall": 0.8839285714285714,
        "f1": 0.5649072753209701
      },
      "frame_level": {
        "accuracy": 0.9226629237089254,
        "precision": 0.24182546556951062,
        "recall": 0.5754218729872472,
        "f1": 0.3405374499714122
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.9069767441860465,
        "precision": 0.9,
        "recall": 0.9545454545454546,
        "f1": 0.9264705882352942
      },
      "frame_level": {
        "accuracy": 0.8266193529308977,
        "precision": 0.6694648970595132,
        "recall": 0.7092815263837822,
        "f1": 0.6887982822263504
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7724014336917563,
        "precision": 0.8713450292397661,
        "recall": 0.3910761154855643,
        "f1": 0.5398550724637681
      },
      "frame_level": {
        "accuracy": 0.916605046677142,
        "precision": 0.8355295265983407,
        "recall": 0.18030067665411653,
        "f1": 0.29659787340017757
      }
    }
  }
}
```

### `output/real-last4/test_results_0.7threshold.json`

```json
{
  "model_dir": "output/real-last4",
  "test_manifest": "artifacts/data_preparation/real_window_manifest_test.jsonl",
  "laughter_probability_threshold": 0.7,
  "trainer_metrics": {
    "test_loss": 1.3599989414215088,
    "test_model_preparation_time": 0.006,
    "test_runtime": 80.256,
    "test_samples_per_second": 32.558,
    "test_steps_per_second": 6.517
  },
  "results": {
    "overall": {
      "windows": 2613,
      "valid_frames": 911299,
      "positive_frames": 73633,
      "window_level": {
        "accuracy": 0.8052047455032529,
        "precision": 0.678125,
        "recall": 0.5888738127544098,
        "f1": 0.6303558460421206
      },
      "frame_level": {
        "accuracy": 0.9207351264513622,
        "precision": 0.5152293657878122,
        "recall": 0.3213912240435674,
        "f1": 0.3958549396139306
      }
    },
    "AMI": {
      "windows": 1282,
      "valid_frames": 447418,
      "positive_frames": 15526,
      "window_level": {
        "accuracy": 0.8299531981279251,
        "precision": 0.5080213903743316,
        "recall": 0.8482142857142857,
        "f1": 0.6354515050167224
      },
      "frame_level": {
        "accuracy": 0.9404829488308473,
        "precision": 0.2803560830860534,
        "recall": 0.45639572330284683,
        "f1": 0.3473444278326512
      }
    },
    "AudioSet-Gillick": {
      "windows": 215,
      "valid_frames": 74397,
      "positive_frames": 20126,
      "window_level": {
        "accuracy": 0.8930232558139535,
        "precision": 0.916030534351145,
        "recall": 0.9090909090909091,
        "f1": 0.9125475285171103
      },
      "frame_level": {
        "accuracy": 0.8389988843636168,
        "precision": 0.7715275926419621,
        "recall": 0.5751763887508695,
        "f1": 0.6590378593794478
      }
    },
    "YouSmile": {
      "windows": 1116,
      "valid_frames": 389484,
      "positive_frames": 37981,
      "window_level": {
        "accuracy": 0.7598566308243727,
        "precision": 0.9185185185185185,
        "recall": 0.32545931758530183,
        "f1": 0.4806201550387597
      },
      "frame_level": {
        "accuracy": 0.9136626921773423,
        "precision": 0.88517338995046,
        "recall": 0.13172375661514968,
        "f1": 0.22932184355877433
      }
    }
  }
}
```

### `output/real-last4/train_results.json`

```json
{
    "epoch": 1.926040061633282,
    "total_flos": 2.649693858e+18,
    "train_loss": 1.0453130279541016,
    "train_runtime": 1032.8183,
    "train_samples_per_second": 12.103,
    "train_steps_per_second": 2.421
}
```

### `output/real-last4/trainer_state.json`

```json
{
  "best_global_step": 500,
  "best_metric": 0.7024608501118568,
  "best_model_checkpoint": "output/real-last4\\checkpoint-500",
  "epoch": 1.926040061633282,
  "eval_steps": 250,
  "global_step": 2500,
  "is_hyper_param_search": false,
  "is_local_process_zero": true,
  "is_world_process_zero": true,
  "log_history": [
    {
      "epoch": 0.07704160246533127,
      "grad_norm": 1.2726349830627441,
      "learning_rate": 4.802000000000001e-06,
      "loss": 1.044776382446289,
      "step": 100
    },
    {
      "epoch": 0.15408320493066255,
      "grad_norm": 0.48183512687683105,
      "learning_rate": 4.602e-06,
      "loss": 1.033930892944336,
      "step": 200
    },
    {
      "epoch": 0.1926040061633282,
      "eval_accuracy": 0.8984962406015038,
      "eval_f1": 0.697986577181208,
      "eval_loss": 1.0314157009124756,
      "eval_precision": 0.5842696629213483,
      "eval_recall": 0.8666666666666667,
      "eval_runtime": 45.7143,
      "eval_samples_per_second": 29.181,
      "eval_steps_per_second": 5.841,
      "step": 250
    },
    {
      "epoch": 0.23112480739599384,
      "grad_norm": 0.25315308570861816,
      "learning_rate": 4.402e-06,
      "loss": 1.093612518310547,
      "step": 300
    },
    {
      "epoch": 0.3081664098613251,
      "grad_norm": 0.3498237729072571,
      "learning_rate": 4.202000000000001e-06,
      "loss": 1.060428466796875,
      "step": 400
    },
    {
      "epoch": 0.3852080123266564,
      "grad_norm": 0.3218991756439209,
      "learning_rate": 4.002e-06,
      "loss": 1.0493721771240234,
      "step": 500
    },
    {
      "epoch": 0.3852080123266564,
      "eval_accuracy": 0.9,
      "eval_f1": 0.7024608501118568,
      "eval_loss": 1.0265477895736694,
      "eval_precision": 0.5880149812734082,
      "eval_recall": 0.8722222222222222,
      "eval_runtime": 44.3446,
      "eval_samples_per_second": 30.083,
      "eval_steps_per_second": 6.021,
      "step": 500
    },
    {
      "epoch": 0.4622496147919877,
      "grad_norm": 2.476980686187744,
      "learning_rate": 3.802e-06,
      "loss": 1.051003189086914,
      "step": 600
    },
    {
      "epoch": 0.539291217257319,
      "grad_norm": 0.369183748960495,
      "learning_rate": 3.6020000000000004e-06,
      "loss": 1.0491671752929688,
      "step": 700
    },
    {
      "epoch": 0.5778120184899846,
      "eval_accuracy": 0.8969924812030076,
      "eval_f1": 0.6975717439293598,
      "eval_loss": 1.0264308452606201,
      "eval_precision": 0.5787545787545788,
      "eval_recall": 0.8777777777777778,
      "eval_runtime": 46.5144,
      "eval_samples_per_second": 28.679,
      "eval_steps_per_second": 5.74,
      "step": 750
    },
    {
      "epoch": 0.6163328197226502,
      "grad_norm": 0.5728334784507751,
      "learning_rate": 3.402e-06,
      "loss": 1.0576675415039063,
      "step": 800
    },
    {
      "epoch": 0.6933744221879815,
      "grad_norm": 0.12237472087144852,
      "learning_rate": 3.202e-06,
      "loss": 1.0540719604492188,
      "step": 900
    },
    {
      "epoch": 0.7704160246533128,
      "grad_norm": 0.43806490302085876,
      "learning_rate": 3.0020000000000006e-06,
      "loss": 1.0437603759765626,
      "step": 1000
    },
    {
      "epoch": 0.7704160246533128,
      "eval_accuracy": 0.8932330827067669,
      "eval_f1": 0.691304347826087,
      "eval_loss": 1.0266270637512207,
      "eval_precision": 0.5678571428571428,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 42.2601,
      "eval_samples_per_second": 31.566,
      "eval_steps_per_second": 6.318,
      "step": 1000
    },
    {
      "epoch": 0.847457627118644,
      "grad_norm": 1.230587124824524,
      "learning_rate": 2.8020000000000004e-06,
      "loss": 1.0309183502197266,
      "step": 1100
    },
    {
      "epoch": 0.9244992295839753,
      "grad_norm": 0.4290037751197815,
      "learning_rate": 2.6020000000000002e-06,
      "loss": 1.0548511505126954,
      "step": 1200
    },
    {
      "epoch": 0.963020030816641,
      "eval_accuracy": 0.8947368421052632,
      "eval_f1": 0.6943231441048034,
      "eval_loss": 1.0257457494735718,
      "eval_precision": 0.5719424460431655,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 47.0654,
      "eval_samples_per_second": 28.344,
      "eval_steps_per_second": 5.673,
      "step": 1250
    },
    {
      "epoch": 1.0015408320493067,
      "grad_norm": 0.8890102505683899,
      "learning_rate": 2.404e-06,
      "loss": 1.053587875366211,
      "step": 1300
    },
    {
      "epoch": 1.078582434514638,
      "grad_norm": 0.15527620911598206,
      "learning_rate": 2.2040000000000004e-06,
      "loss": 1.0353842926025392,
      "step": 1400
    },
    {
      "epoch": 1.1556240369799693,
      "grad_norm": 0.9775288105010986,
      "learning_rate": 2.004e-06,
      "loss": 1.0249709320068359,
      "step": 1500
    },
    {
      "epoch": 1.1556240369799693,
      "eval_accuracy": 0.8879699248120301,
      "eval_f1": 0.6809421841541756,
      "eval_loss": 1.0269273519515991,
      "eval_precision": 0.554006968641115,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 39.6212,
      "eval_samples_per_second": 33.669,
      "eval_steps_per_second": 6.739,
      "step": 1500
    },
    {
      "epoch": 1.2326656394453004,
      "grad_norm": 0.6300090551376343,
      "learning_rate": 1.8040000000000002e-06,
      "loss": 1.0416797637939452,
      "step": 1600
    },
    {
      "epoch": 1.3097072419106317,
      "grad_norm": 0.4471282362937927,
      "learning_rate": 1.604e-06,
      "loss": 1.0510429382324218,
      "step": 1700
    },
    {
      "epoch": 1.3482280431432974,
      "eval_accuracy": 0.8902255639097745,
      "eval_f1": 0.6853448275862069,
      "eval_loss": 1.0263640880584717,
      "eval_precision": 0.5598591549295775,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 39.3334,
      "eval_samples_per_second": 33.915,
      "eval_steps_per_second": 6.788,
      "step": 1750
    },
    {
      "epoch": 1.386748844375963,
      "grad_norm": 0.3977569043636322,
      "learning_rate": 1.404e-06,
      "loss": 1.0419493865966798,
      "step": 1800
    },
    {
      "epoch": 1.4637904468412943,
      "grad_norm": 0.7091307044029236,
      "learning_rate": 1.204e-06,
      "loss": 1.0243113708496094,
      "step": 1900
    },
    {
      "epoch": 1.5408320493066254,
      "grad_norm": 0.5047460198402405,
      "learning_rate": 1.004e-06,
      "loss": 1.0327539825439453,
      "step": 2000
    },
    {
      "epoch": 1.5408320493066254,
      "eval_accuracy": 0.8962406015037594,
      "eval_f1": 0.6973684210526315,
      "eval_loss": 1.024886965751648,
      "eval_precision": 0.5760869565217391,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 39.6567,
      "eval_samples_per_second": 33.639,
      "eval_steps_per_second": 6.733,
      "step": 2000
    },
    {
      "epoch": 1.6178736517719567,
      "grad_norm": 0.4318167269229889,
      "learning_rate": 8.04e-07,
      "loss": 1.041717758178711,
      "step": 2100
    },
    {
      "epoch": 1.694915254237288,
      "grad_norm": 0.2184903621673584,
      "learning_rate": 6.040000000000001e-07,
      "loss": 1.0359815216064454,
      "step": 2200
    },
    {
      "epoch": 1.7334360554699537,
      "eval_accuracy": 0.8977443609022556,
      "eval_f1": 0.7004405286343612,
      "eval_loss": 1.0245174169540405,
      "eval_precision": 0.5802919708029197,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 39.5342,
      "eval_samples_per_second": 33.743,
      "eval_steps_per_second": 6.754,
      "step": 2250
    },
    {
      "epoch": 1.7719568567026194,
      "grad_norm": 0.3815515637397766,
      "learning_rate": 4.04e-07,
      "loss": 1.0485372924804688,
      "step": 2300
    },
    {
      "epoch": 1.8489984591679507,
      "grad_norm": 0.7409959435462952,
      "learning_rate": 2.0400000000000003e-07,
      "loss": 1.0351175689697265,
      "step": 2400
    },
    {
      "epoch": 1.926040061633282,
      "grad_norm": 0.6174776554107666,
      "learning_rate": 4e-09,
      "loss": 1.0422308349609375,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "eval_accuracy": 0.8984962406015038,
      "eval_f1": 0.7019867549668874,
      "eval_loss": 1.0243618488311768,
      "eval_precision": 0.5824175824175825,
      "eval_recall": 0.8833333333333333,
      "eval_runtime": 39.5672,
      "eval_samples_per_second": 33.715,
      "eval_steps_per_second": 6.748,
      "step": 2500
    },
    {
      "epoch": 1.926040061633282,
      "step": 2500,
      "total_flos": 2.649693858e+18,
      "train_loss": 1.0453130279541016,
      "train_runtime": 1032.8183,
      "train_samples_per_second": 12.103,
      "train_steps_per_second": 2.421
    }
  ],
  "logging_steps": 100,
  "max_steps": 2500,
  "num_input_tokens_seen": 0,
  "num_train_epochs": 2,
  "save_steps": 250,
  "stateful_callbacks": {
    "TrainerControl": {
      "args": {
        "should_epoch_stop": false,
        "should_evaluate": false,
        "should_log": false,
        "should_save": true,
        "should_training_stop": true
      },
      "attributes": {}
    }
  },
  "total_flos": 2.649693858e+18,
  "train_batch_size": 5,
  "trial_name": null,
  "trial_params": null
}
```
