"""Public input checks are independent of the paper's P-BS fallback."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg import TableSchema, evaluate_dmf
from dmf_dymeg.cli import main
from dmf_dymeg.pipeline.metrics import score


@pytest.fixture
def reference():
    return pd.DataFrame({"E": [0] * 4, "city": ["A", "B", "A", "nan"], "age": [10, 20, 30, 40]})


def test_strict_reports_all_affected_columns_without_printing_values(reference):
    synthetic = reference.assign(city=["private-label", "B", "private-label", None],
                                 age=["", "bad", np.inf, "42"])
    holdout = reference.assign(city=["A", "B", " ", "new"])
    before = synthetic.copy(deep=True)
    with pytest.raises(ValueError) as exc:
        evaluate_dmf(reference, synthetic, reference_holdout=holdout, missing_policy="legacy_zero_fill")
    message = str(exc.value)
    assert "synthetic['city']: unseen category (count=2)" in message
    assert "synthetic['city']: missing or blank (count=1)" in message
    assert "synthetic['age']: missing or blank (count=1)" in message
    assert "synthetic['age']: invalid or non-finite numeric value (count=2)" in message
    assert "holdout['city']: missing or blank (count=1)" in message
    assert "holdout['city']: unseen category (count=1)" in message
    assert "private-label" not in message
    pd.testing.assert_frame_equal(synthetic, before)


@pytest.mark.parametrize("column", ["E", "city", "age"])
def test_strict_checks_training_nulls_before_fitting(reference, column):
    train = reference.copy()
    train[column] = pd.NA
    with pytest.raises(ValueError) as exc:
        evaluate_dmf(train, reference)
    assert f"reference['{column}']: missing or blank (count=4)" in str(exc.value)


def test_strict_checks_against_both_reference_and_supplied_schema(reference):
    train = reference.rename(columns={"E": "site"})
    schema = TableSchema.fit(train, environment="site")
    # A null must not match the literal training label "nan" during string conversion.
    candidate = train.assign(city=pd.Series(["nan", "A", pd.NA, "B"], dtype="string"))
    with pytest.raises(ValueError, match="missing or blank"):
        evaluate_dmf(train, candidate, schema=schema)
    with pytest.raises(ValueError, match="unseen category"):
        evaluate_dmf(train.iloc[:2], train, schema=schema)
    with pytest.raises(ValueError, match="unseen category"):
        evaluate_dmf(train, train, schema=TableSchema.fit(train.iloc[:2], environment="site"))
    evaluate_dmf(train, train[["city", "age", "site"]], schema=schema)


@pytest.mark.parametrize("mode", ["strict", "legacy"])
def test_both_policies_require_matching_environments_and_columns(reference, mode):
    with pytest.raises(ValueError, match="environment"):
        evaluate_dmf(reference, reference.assign(E=9), input_policy=mode)
    with pytest.raises(ValueError, match="columns"):
        evaluate_dmf(reference, reference.drop(columns="age"), input_policy=mode)


def test_legacy_keeps_original_scalar_codes_and_numeric_median(reference, monkeypatch):
    train = reference.assign(E=[0, 0, 1, 1])
    synthetic = train.assign(city=["new", "B", "A", "nan"], age=["bad", 20, None, 40])
    with pytest.raises(ValueError, match="Unknown input policy"):
        evaluate_dmf(train, synthetic, input_policy="typo")

    def check_encoded(real, generated, cfg, **kwargs):
        assert generated["X0"].tolist() == [0, 1, 0, 2]
        assert generated["X1"].tolist() == [25, 20, 25, 40]
        assert kwargs["missing_policy"] == "preserve"
        return {}, None

    monkeypatch.setattr("dmf_dymeg.dmf.evaluate.practical_signatures", check_encoded)
    evaluate_dmf(train, synthetic, input_policy="legacy")


def test_legacy_accepts_fractional_median_in_nullable_integer_columns(reference):
    train = reference.assign(age=pd.Series([1, 2, 3, 4], dtype="Int64"))
    sample = train.copy()
    sample.loc[0, "age"] = pd.NA
    with pytest.raises(ValueError, match="missing or blank"):
        evaluate_dmf(train, sample)
    evaluate_dmf(train, sample, input_policy="legacy")
    assert TableSchema.fit(train).encode(sample)["X1"].tolist() == [2.5, 2, 3, 4]
    assert pd.isna(sample.loc[0, "age"])


def test_paper_cms_keeps_compatible_input_handling(reference):
    synthetic = reference.assign(city=["other"] * 4)
    with pytest.raises(ValueError, match="unseen category"):
        evaluate_dmf(reference, synthetic)
    paper = score("cms", reference, synthetic, oracle=None, real=None, config={"missing_policy": "legacy_zero_fill"},
                  case_id="example", method_seed=11, signature_index=0)
    assert paper == evaluate_dmf(reference, synthetic, input_policy="legacy", missing_policy="legacy_zero_fill")


@pytest.mark.parametrize("external", [False, True])
def test_cli_holdout_advice_does_not_change_json(reference, tmp_path, capsys, external):
    train = tmp_path / "train.csv"
    reference.to_csv(train, index=False)
    args = ["evaluate", "--reference", str(train), "--synthetic", str(train)]
    holdout = None
    if external:
        holdout = reference.assign(age=[12, 22, 32, 42])
        holdout.to_csv(tmp_path / "test.csv", index=False)
        args += ["--holdout", str(tmp_path / "test.csv")]
    expected = evaluate_dmf(reference, reference, reference_holdout=holdout)
    assert main(args) == 0
    captured = capsys.readouterr()
    scores = {name: asdict(score) for name, score in expected.items()}
    assert captured.out == json.dumps(scores, indent=2, allow_nan=False) + "\n"
    if external:
        assert captured.err == ""
    else:
        assert len(captured.err.splitlines()) == 1
        assert "--holdout" in captured.err and "inflate P-EF" in captured.err


@pytest.mark.parametrize("policy", ["strict", "legacy"])
@pytest.mark.parametrize("role", ["reference", "synthetic", "holdout"])
def test_cli_reports_invalid_encoding_by_table(tmp_path, capsys, policy, role):
    args = ["evaluate", "--input-policy", policy]
    for source in ("reference", "synthetic", "holdout"):
        path = tmp_path / f"{source}.csv"
        path.write_text("E,city\n0,Málaga\n", encoding="latin-1" if source == role else "utf-8")
        args.extend(["--" + source, str(path)])
    with pytest.raises(SystemExit) as exc:
        main(args)
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out
    assert f"{role} CSV" in captured.err and "UTF-8" in captured.err
    assert "Málaga" not in captured.err


@pytest.mark.parametrize("policy", ["strict", "legacy"])
def test_cli_preserves_whitespace_in_column_differences(tmp_path, capsys, policy):
    reference, sample = tmp_path / "train.csv", tmp_path / "sample.csv"
    reference.write_text("E,income\n0,5\n", encoding="utf-8")
    sample.write_text("E,income \n0,6\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--reference", str(reference), "--synthetic", str(sample), "--input-policy", policy])
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out
    assert "synthetic" in captured.err
    assert "Missing ['income']" in captured.err and "Extra ['income ']" in captured.err


def test_cli_default_rejects_bad_cells_and_legacy_is_explicit(reference, tmp_path, capsys):
    train, syn = tmp_path / "train.csv", tmp_path / "synthetic.csv"
    reference.to_csv(train, index=False)
    reference.assign(city=["new"] * 4, age=[10, 20, None, 40]).to_csv(syn, index=False)
    args = ["evaluate", "--reference", str(train), "--synthetic", str(syn)]
    with pytest.raises(SystemExit) as exc:
        main(args)
    error = capsys.readouterr()
    assert exc.value.code == 2 and not error.out
    assert "synthetic['city']: unseen category (count=4)" in error.err
    assert "synthetic['age']: missing or blank (count=1)" in error.err
    assert main([*args, "--input-policy", "legacy"]) == 0
    assert "P-BS" in json.loads(capsys.readouterr().out)


def test_strict_cli_preserves_literal_labels_and_checks_holdout(tmp_path, capsys):
    train, syn, holdout = (tmp_path / name for name in ("train.csv", "syn.csv", "holdout.csv"))
    train.write_text("E,code\n0,NA\n0,001\n0,NULL\n", encoding="utf-8")
    syn.write_text("E,code\n0,001\n", encoding="utf-8")
    args = ["evaluate", "--reference", str(train), "--synthetic", str(syn), "--holdout", str(holdout)]
    holdout.write_text("E,code\n0,NULL\n", encoding="utf-8")
    assert main(args) == 0
    assert "P-EF" in json.loads(capsys.readouterr().out)
    holdout.write_text("E,code\n0,\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "holdout['code']: missing or blank (count=1)" in capsys.readouterr().err


@pytest.mark.parametrize("role", ["reference", "synthetic", "holdout", "both"])
def test_cli_inspects_original_quoted_header_before_pandas(role, tmp_path, capsys):
    args = ["evaluate"]
    for source in ("reference", "synthetic", "holdout"):
        file = tmp_path / f"{source}.csv"
        duplicate = role == source or role == "both" and source != "holdout"
        last = "age" if duplicate else "age.1"
        file.write_text(f'E,"city,region",age,"{last}"\n0,north,30,2\n', encoding="utf-8-sig")
        args.extend(["--" + source, str(file)])
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    name = "reference" if role == "both" else role
    assert f"{name} has duplicate CSV columns ['age']" in capsys.readouterr().err


def test_explicit_csv_labels_preserve_leading_zeroes_across_all_tables(tmp_path, capsys):
    train = tmp_path / "train.csv"
    other = tmp_path / "other.csv"
    train.write_text('E,"city,region",age,age.1,code\n0,north,2,3,001\n', encoding="utf-8-sig")
    other.write_text('E,"city,region",age,age.1,code\n0,north,2,3,1\n', encoding="utf-8")
    args = ["evaluate", "--reference", str(train), "--synthetic", str(train), "--holdout", str(other)]
    assert main(args) == 0
    for options, message in [
        (["--categorical", "code"], "holdout['code']: unseen category"),
        (["--categorical", "code,age", "--categorical", "age"], "distinct feature names"),
        (["--categorical", "bad"], "Unknown --categorical"),
    ]:
        with pytest.raises(SystemExit):
            main(args + options)
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*args[:3], "--synthetic", str(other), "--categorical", "code"])
    assert "synthetic['code']: unseen category" in capsys.readouterr().err


def test_strict_csv_does_not_accept_a_silent_index(tmp_path, capsys):
    table = tmp_path / "rows.csv"
    table.write_text("E,x\n12,0,1\n13,0,2\n", encoding="utf8")
    with pytest.raises(SystemExit):
        main(["evaluate", "--reference", str(table), "--synthetic", str(table)])
    assert "reference CSV line 2 has 3 fields" in capsys.readouterr().err
