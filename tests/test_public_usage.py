import inspect
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

import dmf_dymeg
from dmf_dymeg.cli import main
from dmf_dymeg.pipeline.output import output_lock


def test_public_api_is_documented():
    objects = {key: getattr(dmf_dymeg, key) for key in dmf_dymeg.__all__}
    for name, obj in list(objects.items()):
        if inspect.isclass(obj):
            for key, item in inspect.getmembers(obj):
                if not key.startswith("_") and (inspect.isroutine(item) or isinstance(item, property)):
                    objects[f"{name}.{key}"] = item
    assert not [name for name, item in objects.items() if not inspect.getdoc(item)]


def test_documented_custom_protocol(tmp_path, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples/custom"
    subprocess.run([sys.executable, str(examples / "setup_example.py")], cwd=tmp_path, check=True)
    inputs = tmp_path / "outputs/custom"
    base = ["--data-root", str(inputs)]
    args = ["run", str(examples / "dataset.yaml"), *base, "--output", str(tmp_path / "single")]
    assert main(args) == 0 and json.loads(capsys.readouterr().out)["completed"] == 1
    args = ["run", str(examples / "external.yaml"), *base, "--runtimes", str(inputs / "runtimes.local.yaml"),
            "--output", str(tmp_path / "compare")]
    out = tmp_path / "compare"
    with output_lock(out):
        contender = subprocess.run(
            [sys.executable, "-m", "dmf_dymeg.cli", *args],
            capture_output=True, text=True, timeout=30,
        )
        assert contender.returncode == 2 and not contender.stdout
        assert "Another run is writing" in contender.stderr and "--output" in contender.stderr
        assert not list(out.rglob("*.json"))
    assert main(args + ["--method", "noisy"]) == 0
    assert json.loads(capsys.readouterr().out)["completed"] == 1
    assert pd.read_csv(out / "adtm.csv").empty
    coverage = pd.read_csv(out / "adtm-coverage.csv")
    assert not coverage.complete.any() and set(coverage.missing_methods) == {"resample"}
    failures = out / "Sensor_seed11/failures"
    failures.mkdir()
    for name in ("noisy.json", "noisy.log", "unrelated.json"):
        (failures / name).write_text("old failure", encoding="utf8")
    for option, key, expected in [(["--dry-run", "--require-ready"], "ready", True),
                                  ([], "completed", 1), ([], "reused", 2)]:
        assert main([*args, *option]) == 0
        assert json.loads(capsys.readouterr().out)[key] == expected
    assert [p.name for p in failures.iterdir()] == ["unrelated.json"]
    assert pd.read_csv(out / "adtm-coverage.csv").complete.all()
    assert len(pd.read_csv(out / "adtm.csv")) == 6
    scores = pd.read_csv(out / "raw-metrics.csv")
    assert scores.status.eq("ok").all()
    assert len(pd.read_csv(out / "raw-diagnostics.csv")) == 4


def test_unselected_external_script_cannot_contaminate_a_resumed_report(tmp_path, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples/custom"
    subprocess.run([sys.executable, str(examples / "setup_example.py")], cwd=tmp_path, check=True)
    inputs = tmp_path / "outputs/custom"
    script = inputs / "worker.py"
    script.write_bytes((examples / "sample.py").read_bytes())
    config = inputs / "runtimes.local.yaml"
    config.write_text(yaml.safe_dump({"sensor": {"command": [sys.executable, script.name]}}), encoding="utf8")
    out = tmp_path / "out"
    args = ["run", str(examples / "external.yaml"), "--data-root", str(inputs),
            "--runtimes", str(config), "--output", str(out)]
    assert main([*args, "--method", "noisy"]) == 0
    previous = (out / "raw-metrics.csv").read_bytes()
    script.write_text("# changed\n", encoding="utf8")
    for method in ("noisy", "resample"):
        with pytest.raises(SystemExit) as exc:
            main([*args, "--method", method])
        assert exc.value.code == 2 and "command file changed" in capsys.readouterr().err
    assert not list(out.glob("*/resample/metrics.json"))
    assert (out / "raw-metrics.csv").read_bytes() == previous


def test_preflight_exit_codes_and_runtime_hint(tmp_path, capsys):
    protocol = Path(__file__).resolve().parents[1] / "experiments/paper/02_generation_benchmark/cms.yaml"
    args = ["run", str(protocol), "--dry-run", "--method", "great"]
    assert main(args) == 0
    assert not json.loads(capsys.readouterr().out)["ready"]
    assert main(args + ["--require-ready"]) == 1
    assert not json.loads(capsys.readouterr().out)["ready"]
    with pytest.raises(SystemExit):
        main([*args, "--runtimes", str(tmp_path / "missing.yaml")])
    assert "examples/runtimes.example.yaml" in capsys.readouterr().err
