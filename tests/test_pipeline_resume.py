import json
import sys

import pytest
import yaml

from dmf_dymeg.baselines.external import load_runtimes
from dmf_dymeg.pipeline import provenance
from dmf_dymeg.pipeline.cms import run


def test_external_failure_then_resume_preserves_the_completed_output(tmp_path):
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "import csv,json,sys\n"
        "from pathlib import Path\n"
        "job=json.loads(Path(sys.argv[2]).read_text())\n"
        "if not Path(sys.argv[1]).exists(): raise SystemExit(5)\n"
        "with open(job['training'], newline='') as f: rows=list(csv.DictReader(f))\n"
        "labels=sorted({r['E'] for r in rows})\n"
        "with open(job['synthetic'],'w',newline='') as f:\n"
        "    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader()\n"
        "    for label in labels:\n"
        "        w.writerows([row for row in rows if row['E']==label][:job['rows_per_env']])\n",
        encoding="utf-8",
    )
    signal = tmp_path / "ready"
    runtime_path = tmp_path / "runtimes.yaml"
    runtime_path.write_text(yaml.safe_dump(
        {"example": {"command": [sys.executable, adapter.name, str(signal)]}}
    ), encoding="utf-8")
    protocol = {
        "name": "retry-test",
        "dataset": "controlled_scm",
        "case_defaults": {
            "graph_family": "motif", "mechanism_family": "linear", "n_vars": 2,
            "n_envs": 2, "shift_count": 1, "shift_type": "coefficient",
            "shift_target_kind": "non_roots", "samples_per_env": 24, "generation_samples_per_env": 24,
        },
        "cases": [{"case_id": "tiny", "seed": 11}],
        "methods": {"example": {"adapter": "external", "conditioning": "E_as_column"}},
        "evaluation": {
            "practical": {"rf_estimators": 4, "b_perm": 5, "k_fold": 2, "seed": 11},
            "runtime": {
                "default_estimators": 4, "residual_estimators": 4, "utility_estimators": 4, "n_jobs": 1
            },
        },
    }
    runtimes = load_runtimes(runtime_path)
    outputs = tmp_path / "outputs"
    assert run(protocol, runtimes, outputs)["failed"] == 1
    assert (outputs / "tiny/failures/example.json").is_file()
    signal.touch()
    assert run(protocol, runtimes, outputs)["completed"] == 1
    failures = outputs / "tiny/failures"
    assert not list(failures.glob("example.*"))
    (failures / "example.json").write_text("stale", encoding="utf8")
    signal.unlink()
    assert run(protocol, runtimes, outputs)["reused"] == 1
    assert not list(failures.glob("example.*"))
    adapter.write_text("raise SystemExit(4)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="command file changed"):
        run(protocol, runtimes, outputs)


def test_implementation_detects_edit_without_a_version_bump(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "PACKAGE", tmp_path)
    (tmp_path / "data").mkdir()
    registry = tmp_path / "data/datasets.yaml"
    registry.write_bytes(b"test: a\n")
    source = tmp_path / "test.py"
    source.write_bytes(b"n = 1\n")
    original = provenance.implementation()
    source.write_bytes(b"n = 1\r\n")
    assert provenance.implementation() == original
    source.write_bytes(b"n = 2\n")
    changed = provenance.implementation()
    assert changed["source_sha256"] != original["source_sha256"]
    registry.write_bytes(b"test: b\n")
    assert provenance.implementation() != changed


def test_stale_or_unversioned_manifest_rejected_before_new_work(tmp_path):
    from dmf_dymeg.pipeline.experiments import _prepare_output

    current = provenance.implementation()
    spec = {"name": "test"}
    _prepare_output(tmp_path, spec, current)
    path = tmp_path / "protocol.json"
    original = json.loads(path.read_bytes())
    for stale in (None, {**current, "version": "0"}, {**current, "source_sha256": "0" * 64}):
        record = dict(original, implementation=stale)
        if stale is None:
            del record["implementation"]
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="new --output"):
            _prepare_output(tmp_path, spec, current)
        assert json.loads(path.read_bytes()) == record
