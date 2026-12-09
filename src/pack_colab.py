"""Package the current real-data LoRA run for Google Colab."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

MANIFESTS = (
    "real_train_oversampled_positive_to_match_negatives",
    "real_window_manifest_validation",
    "real_window_manifest_test",
)
TRAINING_FILES = ("__init__", "audio_loading", "laughter_data", "train", "evaluate")
CHECKPOINT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
)


def pack_colab(root: Path, destination: Path, checkpoint: Path | None = None) -> None:
    """Write the trainer, portable manifests, and referenced audio to a new ZIP."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data_root = (root / "data").resolve()
    audio_files: set[Path] = set()
    with TemporaryDirectory(dir=destination.parent) as temporary:
        bundle = Path(temporary) / destination.name
        with ZipFile(bundle, "x") as archive:
            if checkpoint is not None:
                state = json.loads(
                    (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
                )
                best = checkpoint.parent / f"checkpoint-{state['best_global_step']}"
                for folder in sorted({best, checkpoint}):
                    for filename in CHECKPOINT_FILES:
                        archive.write(
                            folder / filename, f"resume/{folder.name}/{filename}"
                        )
            for module in TRAINING_FILES:
                source = f"src/{module}.py"
                archive.write(root / source, source)
            for manifest in MANIFESTS:
                filename = f"{manifest}.jsonl"
                rows = []
                with (root / "artifacts/data_preparation" / filename).open(
                    encoding="utf-8-sig"
                ) as records:
                    for line in records:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        path = (Path(records.name).parent / row["audio_path"]).resolve()
                        relative_path = path.relative_to(data_root)
                        row["audio_path"] = f"../data/{relative_path.as_posix()}"
                        audio_files.add(relative_path)
                        rows.append(json.dumps(row, ensure_ascii=False) + "\n")
                archive.writestr(f"manifests/{filename}", "".join(rows), ZIP_DEFLATED)
            for path in sorted(audio_files):
                archive.write(data_root / path, f"data/{path.as_posix()}")

        bundle.rename(destination)


def main() -> None:
    """Create a Colab ZIP from this checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/colab/projectssp.zip")
    )
    parser.add_argument(
        "--resume-checkpoint", type=Path, help="Checkpoint from the five-epoch LoRA run"
    )
    args = parser.parse_args()
    pack_colab(Path(__file__).resolve().parents[1], args.output, args.resume_checkpoint)
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
