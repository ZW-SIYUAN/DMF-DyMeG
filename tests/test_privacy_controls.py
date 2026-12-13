"""Small CPU fixtures for the paper's copying controls, samplers and split membership."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.data.real import _balanced, _stationary, split_directory
from dmf_dymeg.data.table import TableSchema
from dmf_dymeg.pipeline import experiments as exp
from dmf_dymeg.pipeline.metrics import privacy

PAPER = Path(__file__).resolve().parents[1] / "experiments/paper"


def _generate(data, case, options, work):
    tables, _ = exp._generate(data, case, options, 11, [], {}, None, options["adapter"], work)
    return tables[0]


@pytest.mark.parametrize(("regime", "count"), [("cms", 144), ("rme", 15), ("srt", 21)])
def test_paper_train_is_the_entire_table(regime, count, tmp_path):
    protocol = exp.load(PAPER / f"05_privacy/{regime}.yaml")
    plan = exp.plan(protocol, {}, data_root=tmp_path)
    assert plan["units"] == count * 6
    assert set(plan["methods"]) == {"train", "holdout", "great", "paft", "grade", "dymeg"}
    cases = exp._cases(protocol)
    if regime == "cms":
        assert all(c["shift_count"] > 0 for c in cases)
    assert all(exp._method_spec(protocol, c, "train")["adapter"] == "train" for c in cases)
    train = pd.DataFrame({"x": [1., 2., 1., 6., 7., 8., 9., 10.], "E": [0, 1] * 4})
    if regime == "srt":
        train["E"] = 0
    # Preserve repetitions, original order and row count even with a smaller quota.
    data = exp.Data(train, TableSchema.fit(train), None, None, 2, "toy")
    candidate = _generate(data, cases[0], exp._method_spec(protocol, cases[0], "train"), tmp_path)
    pd.testing.assert_frame_equal(candidate, train, check_exact=True)
    if regime == "srt":
        train, candidate = (frame.drop(columns="E") for frame in (train, candidate))
    scores = privacy(train, candidate, regime=regime, case_id="fixture", target=None, task="regression")
    assert {k: v.value for k, v in scores.items()} == {"Authenticity": 0, "DCR Score": 0}


@pytest.mark.parametrize("regime", ["cms", "rme"])
def test_privacy_uses_the_main_table_holdout(regime):
    protocol = exp.load(PAPER / f"05_privacy/{regime}.yaml")
    table = exp.load(PAPER / f"02_generation_benchmark/{regime}_table.yaml")
    originals = {c["case_id"]: c for c in exp._cases(table)}
    for case in exp._cases(protocol):
        source = originals[case["case_id"]]
        options = exp._method_spec(protocol, case, "holdout")
        assert options["paper_reference"] is True
        assert options == exp._method_spec(table, source, "holdout")
        if regime == "cms":
            assert options["sample_offset"] == 1_000_031
            assert exp._formal_case_index(case) == exp._formal_case_index(source)


def test_srt_requires_a_separate_equal_size_control(tmp_path):
    protocol = exp.load(PAPER / "05_privacy/srt.yaml")
    case = exp._cases(protocol)[0]
    folder = split_directory(tmp_path, "srt", case["dataset_name"], 11)
    folder.mkdir(parents=True)
    for i, name in enumerate(("train", "valid", "test")):
        pd.DataFrame({"x": np.arange(4) + 4 * i, "target": ["a", "b"] * 2}).to_csv(folder / f"{name}.csv", index=False)

    def plan(method):
        return exp.plan(protocol, {}, selected=[case["case_id"]], only=method, data_root=tmp_path)

    assert plan("train")["ready"]
    assert "holdout.csv" in plan("holdout")["missing_data"][case["case_id"]]
    holdout = pd.DataFrame({"x": np.arange(12, 16), "target": ["a", "b"] * 2})
    holdout.iloc[:2].to_csv(folder / "holdout.csv", index=False)
    with pytest.raises(ValueError, match="per training row"):
        exp._load_case(protocol, case, tmp_path, False, include_holdout=True)
    holdout.to_csv(folder / "holdout.csv", index=False)
    assert plan("holdout")["ready"]
    data = exp._load_case(protocol, case, tmp_path, False, include_holdout=True)
    options = exp._method_spec(protocol, case, "holdout")
    pd.testing.assert_frame_equal(_generate(data, case, options, tmp_path), holdout.assign(E=0))


def test_resample_has_independent_environment_seeds(tmp_path):
    train = pd.DataFrame({"row": np.arange(8), "E": [0] * 4 + [1] * 4})
    data = exp.Data(train, TableSchema.fit(train), None, None, 4, "toy")
    options = {"adapter": "train_resample"}
    assert _generate(data, {}, options, tmp_path).row.tolist() == [1, 3, 0, 3, 7, 7, 6, 5]
    options["with_replacement"] = False
    assert sorted(_generate(data, {}, options, tmp_path).row) == list(range(8))


@pytest.mark.parametrize(("regime", "auth", "dcr"), [
    ("cms", 0.375, 0.07747807436491395),
    ("rme", 0.5, 0.06369584517861769),
    ("srt", 0.5, 0.02040180259392299),
])
def test_paper_privacy_gold(regime, auth, dcr):
    # Original Track A indicators and numerical DCR, and the real-track _case_metrics.
    # Row 0's nearest neighbour has a much closer neighbour of its own.
    train = pd.DataFrame({"x": [0., 1., 1.1, 2., 3., 6., 7., 7.2], "z": [1.] * 6 + [0.] * 2})
    sample = train.assign(x=[.34, .95, 1.14, 1.6, 3.1, 5.6, 6.6, 7.25])
    for frame in (train, sample):
        if regime != "cms":
            frame["city"] = list("aaabaabb")
            frame["target"] = [1, 1, 1, 2, 1, 1, 2, 2]
        if regime != "srt":
            frame["E"] = 0
    scores = privacy(train, sample, regime=regime, case_id="fixture",
                     target=None if regime == "cms" else "target", task="classification")
    assert scores["Authenticity"].value == auth
    assert scores["DCR Score"].value == pytest.approx(dcr, rel=1e-12, abs=1e-14)


def _row_hash(*parts):
    payload = "|".join(",".join(map(str, part.row.astype(int))) for part in parts)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def test_real_split_membership_and_order():
    # _split_balanced_env_frame and _split_and_cap, followed by _reconstruct_trackd_case.
    ids = np.arange(48)
    frame = pd.DataFrame({"row": ids, "E": ids % 3, "target": ids % 2})
    rme = _balanced(frame, "classification", (6, 3, 4), 11)
    assert _row_hash(rme.train, rme.valid, rme.test) == (
        "80e554917ca658ad54603dffff33cd40280f8eb248346075841851b5c639bceb"
    )
    ids = np.arange(120)
    frame = pd.DataFrame({"row": ids, "target": ids % 2})
    srt = _stationary(frame, "classification", (32, 8, 10), 11, include_holdout=True)
    parts = (srt.train, srt.valid, srt.test)
    assert _row_hash(*parts) == "c088056e1f973c78f864ff7ef78df0cba306efeacf3d85e3167cdea6b537e086"
    assert _row_hash(srt.holdout) == "dc18268e2ef1b06a644eddc6523db61b80189dd946f1c3593cad7bbafa1ebd17"
    assert set(srt.holdout.row).isdisjoint(pd.concat(parts).row)
    with pytest.raises(ValueError, match="Insufficient unused"):
        _stationary(frame, "classification", (60, 8, 10), 11, include_holdout=True)
