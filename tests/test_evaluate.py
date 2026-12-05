import sys

import pytest

import evaluate


def test_evaluation_requires_explicit_test_manifest(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model_dir", str(tmp_path)])

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Evaluation started without an explicit test manifest")

    monkeypatch.setattr(evaluate, "_evaluate", unexpected_evaluation)
    with pytest.raises(SystemExit) as exc:
        evaluate.main()

    assert exc.value.code == 2
    assert "--test_manifest" in capsys.readouterr().err
