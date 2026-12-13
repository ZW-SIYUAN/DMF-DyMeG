import math
from pathlib import Path

import pandas as pd
import pytest

from dmf_dymeg import TableSchema, adtm
from dmf_dymeg.dmf.evaluate import practical_support_score
from dmf_dymeg.dymeg.context import (
    project_adjacency_to_order,
    topological_order_with_cycle_break,
)
from dmf_dymeg.dymeg.decoding import extract_generated_number
from dmf_dymeg.pipeline.cms import load_protocol, plan


def test_effective_order_is_recomputed_after_projection():
    graph = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
    projection = topological_order_with_cycle_break(graph)
    assert projection == [0, 1, 2]
    assert topological_order_with_cycle_break(project_adjacency_to_order(graph, projection)) == projection
    cyclic = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    order = topological_order_with_cycle_break(cyclic)
    assert order == [0, 2, 1, 3]
    assert topological_order_with_cycle_break(project_adjacency_to_order(cyclic, order)) == [0, 1, 2, 3]


def test_numeric_parser_uses_first_clause_and_rejects_syntax_markers():
    assert extract_generated_number(" -0.2897 } X2") is None
    assert extract_generated_number(" 1.25, X2 is 2") == 1.25
    assert extract_generated_number(" gate 2") is None


def test_scalar_code_uses_lexicographic_labels_and_the_training_mapping():
    reference = pd.DataFrame({"label": ["Z", "001", "A"], "value": [1, 2, 3], "E": [1, 0, 1]})
    schema = TableSchema.fit(reference)
    assert schema.scalar.categorical_values["label"] == ["001", "A", "Z"]
    assert schema.encode(reference)["X0"].tolist() == [2, 0, 1]
    assert schema.decode(schema.encode(reference))["label"].tolist() == reference["label"].tolist()


def test_legacy_pbs_fallback_retains_reason():
    row = {"bps_prac": math.nan, "recall_prac": math.nan, "spec_prac": 1.0,
           "degeneracy_reason": "real_signature_empty"}
    assert practical_support_score(row, "preserve").value is None
    legacy = practical_support_score(row, "legacy_zero_fill")
    assert (legacy.value, legacy.status, legacy.reason) == (0, "imputed", "real_signature_empty")


def test_adtm_uses_declared_pool_without_dropping_undefined_rows():
    frame = pd.DataFrame({"case": ["a"] * 3, "method": ["x", "y", "z"],
                          "metric": ["P-BS"] * 3, "value": [0.4, 0.9, math.nan]})
    scores = adtm(frame, pool=["x", "y", "z"])
    assert scores["adtm"].iloc[:2].tolist() == [0, 1]
    assert pd.isna(scores["adtm"].iloc[2])
    with pytest.raises(ValueError, match="Incomplete comparison pool"):
        adtm(frame.iloc[:2], pool=["x", "y", "z"])


def test_cms_bootstrap_protocol_expands_paper_cases():
    root = Path(__file__).resolve().parents[1]
    protocol = load_protocol(root / "experiments/paper/02_generation_benchmark/cms.yaml")
    preview = plan(protocol, {})
    assert len(preview["cases"]) == 153
    assert preview["units"] == 612
    assert preview["method_seeds"]["dymeg"] == 101023
    assert preview["methods"]["great"]
