import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


def test_missing_dependency_leaves_no_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = Path(__file__).resolve().parents[1] / "examples/tiny_model.py"
    namespace = runpy.run_path(str(example))
    monkeypatch.setitem(namespace["main"].__globals__, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as exc:
        namespace["main"]()
    message = str(exc.value.code)
    assert len(message.splitlines()) == 1 and 'pip install ".[llm]"' in message
    assert not (tmp_path / "outputs").exists()


def test_existing_example_directory_is_preserved(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = Path(__file__).resolve().parents[1] / "examples/tiny_model.py"
    folder = tmp_path / "outputs/tiny-model"
    folder.mkdir(parents=True)
    marker = folder / "checkpoint"
    marker.write_bytes(b"keep")
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(example), run_name="__main__")
    assert exc.value.code and len(str(exc.value.code).splitlines()) == 1
    assert "outputs/tiny-model already exists" in str(exc.value.code)
    assert not capsys.readouterr().out
    assert marker.read_bytes() == b"keep"


def test_tiny_gpt2_save_restore_in_separate_process(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    example = Path(__file__).resolve().parents[1] / "examples/tiny_model.py"
    fitted = runpy.run_path(str(example))["fit_example"](tmp_path)
    assert fitted.training_stats["shared_steps"] == fitted.training_stats["shifted_steps"] == 1
    expected = fitted.sample(rows_per_env=2, seed=31)
    checkpoint = tmp_path / "checkpoint"
    fitted.save(checkpoint)
    argv = [
        sys.executable, "-B", "-c",
        'import sys, torch; from dmf_dymeg import DyMeG; torch.set_num_threads(1); '
        'print(DyMeG.load(sys.argv[1], offline=True, device="cpu").'
        'sample(rows_per_env=2, seed=31).table.to_json(orient="split"))',
        str(checkpoint),
    ]
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            str(Path(entry).resolve()) for entry in env["PYTHONPATH"].split(os.pathsep)
        )
    result = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-1] == expected.table.to_json(orient="split")
