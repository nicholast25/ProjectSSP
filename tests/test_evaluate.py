import sys

import numpy as np
import pytest

import evaluate


def test_window_score_requires_consecutive_frames() -> None:
    labels = np.zeros((2, 11), dtype=int)
    labels[:, 0] = 1
    detected = np.ones_like(labels, dtype=bool)
    detected[0, 5] = False

    report = evaluate._score(labels, detected)

    assert report["window_level"]["recall"] == 0.5
    assert report["frame_level"]["recall"] == 1.0


def test_evaluation_requires_explicit_test_manifest(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model_dir", str(tmp_path)])

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Evaluation started without an explicit test manifest")

    monkeypatch.setattr(evaluate, "_evaluate", unexpected_evaluation)
    with pytest.raises(SystemExit) as exc:
        evaluate.main()

    assert exc.value.code == 2
    assert "--test_manifest" in capsys.readouterr().err
