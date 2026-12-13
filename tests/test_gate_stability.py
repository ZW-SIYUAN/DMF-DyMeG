"""Small CPU reconstructions using only simulated training splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.audits import categorical
from dmf_dymeg.pipeline import experiments as exp

ROOT = Path(__file__).resolve().parents[1] / "experiments/paper/09_gate_stability"


def small(name):
    protocol = exp.load(ROOT / f"{name}.yaml")
    audit = protocol["audit"]
    source = next(iter(audit["sources"].values()))["protocol"]
    model = source["methods"]["dymeg"]["config"]
    model["context"]["n_estimators"] = 4
    model["forest"]["n_estimators"] = 4
    model["gate"].update(max_samples=16, null_splits=3)
    return protocol, source


@pytest.mark.parametrize(("name", "size"), [("hyperparameters", 11), ("seeds", 13)])
def test_cms_sweeps_resume_and_cover_slots(tmp_path, name, size):
    protocol, source = small(name)
    planned = exp.plan(protocol, {})
    assert planned["units"] == 153 and planned["configurations_per_case"] == size
    assert planned["ready"] and planned["sampling_runs"] == 0
    source["case_defaults"].update(samples_per_env=40, n_vars=4, n_envs=3)
    source["case_subset"] = ["pos_sc2_er_coefficient_roots_s11", "noshift_er_s11"]
    protocol["audit"]["bootstrap_repeats"] = 25
    assert exp.run(protocol, {}, tmp_path)["completed"] == 2
    assert exp.run(protocol, {}, tmp_path)["reused"] == 2
    slots = pd.read_csv(tmp_path / "gate-slots.csv")
    assert len(slots) == 2 * 8 * size and not slots.environment.eq(0).any()
    assert not slots.loc[slots.shift_mode == "no_shift", "truth"].any()
    assert json.loads((tmp_path / "audit.json").read_text())["complete_matrix"]
    summary = pd.read_csv(tmp_path / "aggregate-metrics.csv")
    assert len(summary) == 3 * size
    assert summary.loc[summary.configuration == "default", "jaccard"].eq(1).all()
    if name == "seeds":
        for arm, offsets in [("joint", (11, 11)), ("context_only", (11, 0)), ("mmd_only", (0, 11))]:
            selection = slots[slots.configuration == f"{arm}_seed22"]
            assert set(selection.context_seed) == {101023 + offsets[0]}
            assert set(selection.mmd_seed) == {101046 + offsets[1]}
    file = tmp_path / source["case_subset"][0] / "dymeg/gate-slots.csv"
    file.write_text("altered")
    with pytest.raises(ValueError, match="artifact"):
        exp.run(protocol, {}, tmp_path)


def test_categorical_residual_mappings_and_controls(tmp_path):
    protocol, source = small("categorical")
    assert exp.plan(protocol, {}, data_root=tmp_path)["units"] == 12
    protocol["audit"].update(datasets=["Sensor"], permutations=2)
    source["execution_seeds"] = [11]
    source["cases"] = [dict(case_id="Sensor", dataset_name="Sensor", task="regression", n_envs=2)]
    splits = tmp_path / "splits/rme/Sensor/11"
    splits.mkdir(parents=True)
    rng = np.random.default_rng(42)
    for split in ("train", "valid", "test"):
        pd.DataFrame({
            "E": np.repeat([0, 1], 24), "cat": ["A", "B", "C"] * 16, "bin": ["t1", "t2"] * 24,
            "target": rng.normal(size=48),
        }).to_csv(splits / f"{split}.csv", index=False)
    out = tmp_path / "audit"
    assert exp.run(protocol, {}, out, data_root=tmp_path)["completed"] == 1
    cells = pd.read_csv(out / "gate-slots.csv")
    pairs = cells[cells.arm == categorical.TARGET].groupby("target").size()
    assert pairs.to_dict() == {"cat": 2, "bin": 1}
    assert set(cells.arm) == {
        categorical.SCALAR, categorical.TARGET, categorical.SCHEMA,
        categorical.PROBABILITY, categorical.NOMINAL,
    }
    canonical = cells[cells.arm == categorical.SCALAR]
    assert canonical.baseline.equals(canonical.prediction)
    summary = pd.read_csv(out / "dataset-summary.csv")
    assert len(summary) == 8 and summary.jaccard.between(0, 1).all()
    assert categorical.permutations([2], 20, 100) == [((1, 0),)]
    assert len(set(categorical.permutations([9, 3], 20, 44))) == 20
