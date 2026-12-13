"""Reconstruct gates or rescore verified outputs in CPU-only appendix audits."""

from __future__ import annotations

import hashlib
import json
import math
import traceback
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from dmf_dymeg.audits import categorical, gate, ranking, stability
from dmf_dymeg.audits.energy import IndependentEvaluator
from dmf_dymeg.dymeg.plan import DyMeGConfig, prepare_plan

from . import experiments as exp
from .cms import _identifier, _read_json, _write_json
from .output import clear_failure, output_lock


@dataclass(frozen=True)
class Source:
    name: str
    protocol: dict


def _catalog(audit: dict) -> tuple[list[dict], dict[str, Source]]:
    """Validate the source matrix before any model fitting or downloads."""
    kind = audit["kind"]
    if kind not in {"gate", "evaluator", *stability.KINDS} or not audit.get("sources"):
        raise ValueError("An audit requires a supported kind and source protocols.")
    positive = {
        "gate": ["bootstrap_repeats", "random_repeats"],
        "evaluator": ["bootstrap_repeats", "largest_changes"],
        "categorical_residual": ["permutations"],
    }.get(kind, ["bootstrap_repeats"])
    if any(type(audit[key]) is not int or audit[key] < 1 for key in positive):
        raise ValueError(f"Expected positive integers for {positive}.")
    cases = []
    degree = None
    methods: dict[str, Source] = {}
    for name, entry in audit["sources"].items():
        _identifier(name)
        protocol = entry["protocol"]
        if "audit" in protocol or protocol.get("timing") or protocol.get("format") != "paper":
            raise ValueError(f"{name} must point to a paper generation protocol.")
        expanded = exp._cases(protocol)
        if cases and (expanded != cases or protocol.get("avg_degree") != degree):
            raise ValueError("Audit sources must use the same ordered case definitions.")
        cases = expanded
        degree = protocol.get("avg_degree")
        pool = exp._methods(protocol, None)
        for method in entry.get("methods", pool):
            if method not in pool or method in methods:
                raise ValueError(f"Unknown or duplicate audit method {method!r} in {name}.")
            methods[method] = Source(name, protocol)
    regimes = {case["regime"] for case in cases}
    if kind in stability.KINDS:
        if list(methods) != ["dymeg"] or len(audit["sources"]) != 1:
            raise ValueError("Gate stability requires a single DyMeG source protocol.")
        if kind == "categorical_residual":
            names = audit["datasets"]
            if (regimes != {"rme"} or not names or len(names) != len(set(names))
                    or not set(names) <= {case["dataset_name"] for case in cases}):
                raise ValueError("Select distinct RME datasets from the source protocol.")
            cases = [case for case in cases if case["dataset_name"] in names]
        elif regimes != {"cms"}:
            raise ValueError("Gate sensitivity and seed sweeps require CMS cases.")
        else:
            stability.settings(audit)
    elif kind == "gate":
        if regimes != {"cms"} or list(methods) != ["dymeg"]:
            raise ValueError("Gate localization requires the CMS DyMeG source only.")
    else:
        if regimes not in ({"cms"}, {"rme"}):
            raise ValueError("An evaluator audit uses one of CMS and RME.")
        pools = audit["pools"]
        if (
            not pools
            or any(len(members) < 3 or len(members) != len(set(members)) for members in pools.values())
            or set().union(*pools.values()) != set(methods)
        ):
            raise ValueError(
                "Ranking pools must cover all source methods and contain at least three distinct methods."
            )
    return cases, methods


def plan(
    protocol: dict,
    *,
    only: str | None,
    pool: str | None,
    selected: list[str] | None,
    data_root: Path,
    download: bool,
    sources: dict[str, Path],
) -> dict:
    audit = protocol["audit"]
    all_cases, catalog = _catalog(audit)
    if audit["kind"] in stability.KINDS and sources:
        raise ValueError("Stability audits reconstruct gates directly from the training split.")
    cases = exp._select_cases(all_cases, selected)
    if only is not None and only not in catalog:
        raise ValueError(f"Unknown audit method {only!r}.")
    if pool is not None and (only is not None or pool not in audit.get("pools", {})):
        raise ValueError("Select a single method or one of the declared evaluator pools.")
    if extra := sources.keys() - audit["sources"].keys():
        raise ValueError(f"Unknown audit sources {sorted(extra)}.")
    checks = {}
    for method, source in catalog.items():
        if only is not None and method != only:
            continue
        if pool is not None and method not in audit["pools"][pool]:
            continue
        root = sources.get(source.name)
        checks[method] = None
        if root is None:
            if audit["kind"] == "evaluator":
                checks[method] = f"Pass --source {source.name}=DIR for {source.protocol['name']}."
            continue
        manifest = root / "protocol.json"
        if not manifest.is_file() or _read_json(manifest).get("sha256") != exp._protocol_digest(
            source.protocol
        ):
            checks[method] = f"Expected outputs of {source.protocol['name']} at {root}."
            continue
        missing = [
            case["case_id"]
            for case in cases
            if not all(
                (root / case["case_id"] / method / filename).is_file()
                for filename in ("synthetic.csv", "metrics.json")
            )
        ]
        if missing:
            checks[method] = f"Missing {len(missing)} units under {root}. First missing case: {missing[0]}."
    inputs = exp._missing_data(cases, data_root, download)
    return {
        "protocol": protocol["name"],
        "audit": audit["kind"],
        **({"configurations_per_case": len(stability.settings(audit))}
           if audit["kind"] in stability.SWEEPS else {}),
        "methods": checks,
        "missing_data": inputs,
        "cases": [
            {"case_id": c["case_id"], "regime": c["regime"], "data_seed": exp._data_seed(c)} for c in cases
        ],
        "sources": {method: catalog[method].name for method in checks},
        "units": len(checks) * len(cases),
        "sampling_runs": 0,
        "ready": not inputs and not any(checks.values()),
    }


def _read_unit(
    root: Path,
    source: Source,
    case: dict,
    method: str,
    data: exp.Data,
    seed: int,
    options: dict,
    implementation: dict,
) -> tuple[dict, bytes, str]:
    directory = root / case["case_id"] / method
    raw = (directory / "metrics.json").read_bytes()
    record = json.loads(raw)
    exp.provenance.check_implementation(record["identity"], implementation, directory)
    expected = exp._identity(source.protocol, case, method, seed, options, data, None, implementation)
    if any(record["identity"].get(key) != value for key, value in expected.items() if key != "runtime"):
        raise ValueError(f"Source {directory} has a different recipe, method, seed or data split.")
    content = (directory / "synthetic.csv").read_bytes()
    if hashlib.sha256(content).hexdigest() != record["artifacts"].get("synthetic.csv"):
        raise ValueError(f"The source synthetic.csv has changed in {directory}.")
    return record, content, hashlib.sha256(raw).hexdigest()


def _canonical(record: dict, regime: str) -> dict:
    scores = record["metrics"]["0"]
    required = ("P-EF", "P-BS", "P-PC")
    if regime == "cms":
        required += ("O-EF", "O-BS", "O-PC")
    result = {}
    for name in required:
        if name not in scores:
            raise ValueError(f"Source lacks canonical {name}. Use a scored generation protocol.")
        item = scores[name]
        value = item["value"]
        if item["status"] in {"undefined", "not_applicable"}:
            if value is not None:
                raise ValueError(f"Inconsistent missing {name} score.")
        elif (
            item["status"] not in {"ok", "imputed"}
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid canonical {name} score.")
        result[name] = value
        result[name + "_status"] = item["status"]
        result[name + "_reason"] = item.get("reason")
    return result


def _fit(data: exp.Data, case: dict, config: dict) -> IndependentEvaluator:
    # The paper read materialized references with the standard CSV parser.
    reference = pd.read_csv(StringIO(data.train.to_csv(index=False)))
    key = case["case_id"]
    if case["regime"] == "rme":
        # This historical key determines the evaluator's random stream.
        key = f"trackC_{case['dataset_name']}_seed{exp._data_seed(case)}"
    return IndependentEvaluator(reference, case_id=key, seed=config["seed"], settings=config["settings"])


def _localize(
    data: exp.Data, case: dict, index: int, options: dict, seed: int, audit: dict, record: dict | None
):
    config = DyMeGConfig.from_dict(options.get("config", {}))
    if config.route_policy != "mmd" or not config.use_contexts or config.include_reference_env:
        raise ValueError("Gate localization requires the learned non-reference MMD policy.")
    fitted = prepare_plan(data.schema.encode(data.train), config, seed=seed)
    slots, row = gate.audit_case(
        fitted,
        data.oracle,
        case,
        index=index,
        seed=seed,
        representative_seed=audit["representative_seed"],
        recorded=record["generation"] if record is not None else None,
    )
    return row, {"gate-slots.csv": slots}


def _rescore(
    evaluator: IndependentEvaluator,
    candidate: pd.DataFrame,
    case: dict,
    method: str,
    canonical: dict,
) -> tuple[dict, dict]:
    metrics, slots, utility = evaluator.evaluate(candidate)
    row = {
        "case_id": case["case_id"],
        "method": method,
        "domain": case["regime"],
        "dataset_id": case.get("dataset_name"),
        "seed": exp._data_seed(case),
        "shift_mode": case.get("shift_mode", "real_multi_environment"),
        **canonical,
        **metrics,
    }
    return row, {
        "contexts.csv": evaluator.importance,
        "reference-slots.csv": pd.DataFrame(evaluator.signature.slot_rows),
        "candidate-slots.csv": slots,
        "utility-cells.csv": utility,
    }


def _publish(dest: Path, identity: dict, row: dict, tables: dict) -> None:
    """Publish the scores and every diagnostic together or leave no completed unit."""
    with TemporaryDirectory(prefix=".audit-", dir=dest.parent) as staging:
        stage = Path(staging) / "unit"
        stage.mkdir()
        _write_json(stage / "metrics.json", exp._json_stats(row))
        for name, frame in tables.items():
            frame.to_csv(stage / name, index=False)
        artifacts = {path.name: exp._digest(path) for path in stage.iterdir()}
        _write_json(stage / "status.json", {"identity": identity, "artifacts": artifacts})
        stage.rename(dest)


def _verify(dest: Path, identity: dict | None = None) -> dict:
    record = _read_json(dest / "status.json")
    if identity is not None and record["identity"] != identity:
        raise ValueError(f"Existing audit {dest} used different input data or source metrics.")
    artifacts = record["artifacts"]
    expected = (
        {"metrics.json", "gate-slots.csv"}
        if record["identity"]["kind"] in {"gate", *stability.KINDS}
        else {
            "metrics.json",
            "contexts.csv",
            "candidate-slots.csv",
            "reference-slots.csv",
            "utility-cells.csv",
        }
    )
    if set(artifacts) != expected or any(
        Path(name).name != name or not (dest / name).is_file() or exp._digest(dest / name) != sha
        for name, sha in artifacts.items()
    ):
        raise ValueError(f"An audit artifact has changed in {dest}.")
    return record["identity"]


def _report(
    output: Path, recipe: dict, cases: list[dict], catalog: dict[str, Source], sources: dict[str, Path]
) -> None:
    audit = recipe["audit"]
    recipe_hash = exp._protocol_digest(recipe)
    records, decisions, provenance = [], [], []
    for case in cases:
        inputs = set()
        for method in catalog:
            dest = output / case["case_id"] / method
            if not dest.is_dir():
                continue
            identity = _verify(dest)
            if (
                identity["case_id"] != case["case_id"]
                or identity["method"] != method
                or identity["recipe"] != recipe_hash
            ):
                raise ValueError(f"Mismatched audit identity at {dest}.")
            source = catalog[method].name
            if source in sources:
                # Include earlier method selections in the check before publishing joint ranks.
                unit = sources[source] / case["case_id"] / method
                if (
                    exp._digest(unit / "metrics.json") != identity["source_record_sha256"]
                    or exp._digest(unit / "synthetic.csv") != identity["candidate_sha256"]
                ):
                    raise ValueError(f"Previously audited generation source has changed at {unit}.")
            inputs.add(identity["data"])
            provenance.append(identity)
            records.append(_read_json(dest / "metrics.json"))
            if audit["kind"] != "evaluator":
                decisions.append(pd.read_csv(dest / "gate-slots.csv"))
        if len(inputs) > 1:
            raise ValueError(f"Mixed reference splits for {case['case_id']}.")
    if records:
        frame = pd.DataFrame(records)
        if audit["kind"] != "evaluator":
            report = {"gate": gate.reports, "categorical_residual": categorical.reports}.get(
                audit["kind"], stability.reports
            )
            tables = report(pd.concat(decisions, ignore_index=True), audit)
            tables["reconstruction.csv"] = frame
        else:
            tables = ranking.reports(frame, audit)
        tables["inputs.csv"] = pd.DataFrame(provenance)
        for name, table in tables.items():
            exp._write_table(table, output, name)

    # Write the coverage record last. An intentionally small run must be identifiable.
    expected = len(cases) * len(catalog)
    with TemporaryDirectory(prefix=".coverage-", dir=output) as staging:
        path = Path(staging) / "audit.json"
        _write_json(
            path,
            {
                "protocol": recipe["name"],
                "expected_units": expected,
                "completed_units": len(records),
                "complete_matrix": len(records) == expected,
                "settings": {k: v for k, v in audit.items() if k != "sources"},
                "sources": {
                    key: exp._protocol_digest(value["protocol"]) for key, value in audit["sources"].items()
                },
                "check_generation": recipe["check_generation"],
                **recipe["implementation"],
            },
        )
        path.replace(output / path.name)


def _implementation(kind: str) -> dict:
    """Keep resumed results from different estimators or numerical stacks separate."""
    package = Path(__file__).resolve().parents[1]
    files = ["pipeline/audits.py", "pipeline/experiments.py", "pipeline/cms.py", "data/scm.py", "data/real.py"]
    if kind in stability.KINDS:
        files.extend(["audits/stability.py", "audits/categorical.py"])
    if kind != "evaluator":
        files.extend(
            [
                "audits/gate.py",
                "dymeg/plan.py",
                "dymeg/gates.py",
                "dymeg/context.py",
                "data/table.py",
                "data/schema.py",
            ]
        )
    else:
        files.extend(["audits/energy.py", "audits/ranking.py"])
    return {
        "code": {name: exp._digest(package / name) for name in files},
        "package": exp.provenance.implementation(),
        "versions": {lib.__name__: lib.__version__ for lib in (np, pd, scipy, sklearn)},
    }


def run(
    protocol: dict,
    expansion: dict,
    output: Path,
    *,
    data_root: Path,
    download: bool,
    sources: dict[str, Path],
) -> dict:
    for folder in sources.values():
        if output.is_relative_to(folder.resolve()) or folder.resolve().is_relative_to(output):
            raise ValueError("Use separate, non-overlapping audit and generation directories.")
    with output_lock(output):
        return _run_audit(protocol, expansion, output, data_root, download, sources)


def _run_audit(
    protocol: dict, expansion: dict, output: Path, data_root: Path, download: bool, sources: dict[str, Path],
) -> dict:
    audit = protocol["audit"]
    is_gate = audit["kind"] == "gate"
    cases, catalog = _catalog(audit)
    recipe = {**protocol, "implementation": _implementation(audit["kind"]), "check_generation": bool(sources)}
    recipe_hash = exp._protocol_digest(recipe)
    exp._prepare_output(output, recipe)
    selected = {case["case_id"] for case in expansion["cases"]}
    progress = {"completed": 0, "reused": 0, "failed": 0}
    base = next(iter(catalog.values())).protocol
    for index, case in enumerate(cases):
        case_id = case["case_id"]
        if case_id not in selected:
            continue
        parent = output / case_id
        parent.mkdir(exist_ok=True)
        data = exp._load_case(base, case, data_root, download)
        evaluator = None
        for method in expansion["methods"]:
            source = catalog[method]
            options = exp._method_spec(source.protocol, case, method)
            seed = exp._seed(source.protocol, case, method, options)
            record, content, checksum = None, None, None
            if source.name in sources:
                record, content, checksum = _read_unit(
                    sources[source.name],
                    source,
                    case,
                    method,
                    data,
                    seed,
                    options,
                    recipe["implementation"]["package"],
                )
            identity = {
                "kind": audit["kind"],
                "recipe": recipe_hash,
                "case_id": case_id,
                "method": method,
                "data": data.digest,
                "seed": seed,
                "source": source.name,
                "source_record_sha256": checksum,
                "candidate_sha256": record["artifacts"]["synthetic.csv"] if record else None,
            }
            dest = parent / method
            if dest.exists():
                _verify(dest, identity)
                clear_failure(dest)
                progress["reused"] += 1
                continue
            try:
                with threadpool_limits(limits=1):
                    if audit["kind"] in stability.KINDS:
                        config = DyMeGConfig.from_dict(options["config"])
                        if audit["kind"] == "categorical_residual":
                            row, slots = categorical.run_case(data.train, case, config, seed, audit)
                        else:
                            row, slots = stability.run_case(
                                data.schema.encode(data.train), data.oracle, case, config, seed, audit
                            )
                        tables = {"gate-slots.csv": slots}
                    elif is_gate:
                        row, tables = _localize(data, case, index, options, seed, audit, record)
                    else:
                        canonical = _canonical(record, case["regime"])
                        # The eight procedural diagnostics were originally evaluated in memory.
                        precision = "round_trip" if options.get("adapter") == "scm_regime" else None
                        candidate = pd.read_csv(BytesIO(content), float_precision=precision)
                        if evaluator is None:
                            evaluator = _fit(data, case, audit)
                        row, tables = _rescore(evaluator, candidate, case, method, canonical)
                _publish(dest, identity, row, tables)
            except Exception as exc:
                exp._write_failure(parent, method, str(exc), detail=traceback.format_exc())
                progress["failed"] += 1
            else:
                progress["completed"] += 1
                clear_failure(dest)
    _report(output, recipe, cases, catalog, sources)
    return progress
