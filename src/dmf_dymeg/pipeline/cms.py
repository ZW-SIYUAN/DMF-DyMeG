"""Controlled-case experiment loading and execution."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from dmf_dymeg.baselines.external import Runtime, generate_external
from dmf_dymeg.data.scm import make_scm_case, sample_from_case
from dmf_dymeg.dmf.evaluate import evaluate_dmf
from dmf_dymeg.dmf.signature import DShiftConfig
from dmf_dymeg.dymeg.model import DyMeG
from dmf_dymeg.dymeg.plan import DyMeGConfig
from dmf_dymeg.pipeline import provenance
from dmf_dymeg.pipeline.output import clear_failure, output_lock


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _identifier(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) is None:
        raise ValueError(f"Unsafe or invalid case or method identifier: {value!r}")
    return value


def load_protocol(path: str | Path) -> dict:
    from .experiments import load

    protocol = load(Path(path))
    if not isinstance(protocol, dict) or protocol.get("dataset") != "controlled_scm":
        raise ValueError("This runner expects a controlled_scm protocol.")
    _identifier(protocol["name"])
    cases = protocol["cases"]
    methods = protocol["methods"]
    if not isinstance(cases, list) or not cases or not isinstance(methods, dict) or not methods:
        raise ValueError("Each protocol needs at least one case and one method.")
    identifiers = [_identifier(case["case_id"]) for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Case IDs must be unique.")
    for name in methods:
        _identifier(name)
    return protocol


def _method_state(name: str, options: dict, runtimes: dict[str, Runtime]) -> str | None:
    if options.get("adapter", name) == "dymeg":
        needed = [module for module in ("torch", "transformers", "peft") if importlib.util.find_spec(module) is None]
        return f"Install the llm extra for {', '.join(needed)}." if needed else None
    key = options.get("runtime", name)
    runtime = runtimes.get(key)
    return (
        f"Configure an independently installed runtime named {key!r}."
        if runtime is None
        else runtime.check(options.get("revision"))
    )


def plan(protocol: dict, runtimes: dict[str, Runtime], *, only: str | None = None) -> dict:
    if protocol.get("format") == "paper":
        from .experiments import plan as plan_experiment

        return plan_experiment(protocol, runtimes, only=only)
    methods = protocol["methods"]
    if only is not None:
        if only not in methods:
            raise ValueError(f"Unknown selected method: {only!r}")
        methods = {only: methods[only]}
    cases = [
        {"case_id": case["case_id"], "seed": case.get("seed", protocol.get("case_defaults", {}).get("seed"))}
        for case in protocol["cases"]
    ]
    checks = {name: _method_state(name, spec, runtimes) for name, spec in methods.items()}
    return {
        "protocol": protocol["name"],
        "cases": cases,
        "method_seeds": {
            name: spec.get("seed", protocol.get("seed", 11))
            for name, spec in methods.items()
        },
        "methods": checks,
        "units": len(cases) * len(methods),
        "ready": all(message is None for message in checks.values()),
    }


def _case(data: dict, *, degree: float):
    return make_scm_case(
        graph_family=data["graph_family"],
        mechanism_family=data["mechanism_family"],
        n_vars=data["n_vars"],
        n_envs=data["n_envs"],
        shift_count=data["shift_count"],
        shift_type=data["shift_type"],
        seed=data["seed"],
        avg_degree=degree,
        shift_target_kind=data["shift_target_kind"],
    )


def _check_output(reference: pd.DataFrame, synthetic: pd.DataFrame, quota: int) -> None:
    if set(synthetic.columns) != set(reference.columns) or len(synthetic.columns) != len(reference.columns):
        raise ValueError("Generated columns differ from the requested schema.")
    counts = synthetic.groupby("E").size().to_dict()
    if counts != {env: quota for env in reference["E"].unique()}:
        raise ValueError("Generated rows differ from the per-environment quotas.")
    if not np.isfinite(synthetic.to_numpy(dtype=float)).all():
        raise ValueError("A CMS generator returned non-finite values.")


def _collect_metrics(output: Path, cases: list[dict], methods: dict) -> None:
    aggregate = []
    for case in cases:
        for method in methods:
            report = output / case["case_id"] / method / "metrics.json"
            if report.is_file():
                aggregate.extend(
                    {"case": case["case_id"], "method": method, "metric": metric, **score}
                    for metric, score in _read_json(report)["metrics"].items()
                )
    with TemporaryDirectory(prefix=".report-", dir=output) as temporary:
        stage = Path(temporary) / "raw-metrics.csv"
        pd.DataFrame(
            aggregate, columns=["case", "method", "metric", "value", "status", "reason"]
        ).to_csv(stage, index=False)
        stage.replace(output / "raw-metrics.csv")


def _generate_dymeg(train: pd.DataFrame, quota: int, seed: int, options: dict):
    model = DyMeG(
        DyMeGConfig.from_dict(options.get("config", {})),
        offline=options.get("offline", False),
    ).fit(train, seed=seed)
    generated = model.sample(rows_per_env=quota, seed=seed + 101, restart_rng=False)
    metrics = ("parse_failure_rate", "route_shared_fraction", "route_shifted_fraction")
    return generated.table, {name: generated.stats[name] for name in metrics}


def run(protocol: dict, runtimes: dict[str, Runtime], output: Path, *, only: str | None = None) -> dict:
    if protocol.get("format") == "paper":
        from .experiments import run as run_experiment

        return run_experiment(protocol, runtimes, output, only=only)
    expanded = plan(protocol, runtimes, only=only)
    if not expanded["ready"]:
        issues = {name: problem for name, problem in expanded["methods"].items() if problem}
        raise ValueError(f"Experiment is missing runtime dependencies: {issues}")
    output = output.resolve()
    with output_lock(output):
        return _run_cms(protocol, runtimes, output, expanded)


def _run_cms(protocol: dict, runtimes: dict[str, Runtime], output: Path, expanded: dict) -> dict:
    count = {"completed": 0, "reused": 0, "failed": 0}
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    implementation = provenance.implementation()
    provenance.check_existing(output, implementation)

    for raw_case in protocol["cases"]:
        case_cfg = {**protocol.get("case_defaults", {}), **raw_case}
        case_id = case_cfg["case_id"]
        case = _case(case_cfg, degree=protocol.get("avg_degree", 2.0))
        train = sample_from_case(case, samples_per_env=case_cfg["samples_per_env"], seed=case_cfg["seed"] + 31)
        quota = case_cfg["generation_samples_per_env"]
        for method in expanded["methods"]:
            options = protocol["methods"][method]
            seed = expanded["method_seeds"][method]
            destination = output / case_id / method
            destination.parent.mkdir(parents=True, exist_ok=True)
            runtime = runtimes.get(options.get("runtime", method))
            runtime_identity = None if runtime is None else {
                "command": list(runtime.command), "checkout": str(runtime.checkout),
                "command_files": provenance.command_files(runtime.command),
            }
            identity = {"protocol": protocol_hash, "case": case_id, "method": method,
                        "seed": seed, "runtime": runtime_identity, "implementation": implementation}
            previous = destination / "metrics.json"
            if previous.is_file():
                record = _read_json(previous)
                if record["identity"] != identity:
                    raise ValueError(f"Existing outputs for {case_id}/{method} use a different recipe.")
                saved = destination / "synthetic.csv"
                if hashlib.sha256(saved.read_bytes()).hexdigest() != record["synthetic_sha256"]:
                    raise ValueError(f"Existing synthetic output changed for {case_id}/{method}.")
                clear_failure(destination)
                count["reused"] += 1
                continue

            with TemporaryDirectory(prefix=".attempt-", dir=destination.parent) as temporary:
                stage = Path(temporary) / "result"
                stage.mkdir()
                try:
                    if options.get("adapter", method) == "dymeg":
                        synthetic, generation_stats = _generate_dymeg(train, quota, seed, options)
                    else:
                        assert runtime is not None
                        synthetic = generate_external(
                            runtime, train, method=method, mode=options["conditioning"],
                            rows_per_env=quota, seed=seed, options=options.get("config", {}),
                            work=stage, timeout=options.get("timeout"),
                        )
                        generation_stats = {}
                    _check_output(train, synthetic, quota)
                    scoring = protocol.get("evaluation", {})
                    scores = evaluate_dmf(
                        train, synthetic, oracle=case, input_policy="legacy", seed=scoring.get("seed", 11),
                        structural_seed=seed + 41, alpha=scoring.get("alpha", 0.01),
                        practical=DShiftConfig(**scoring["practical"]) if "practical" in scoring else None,
                        missing_policy=scoring.get("missing_policy", "preserve"),
                        runtime=scoring.get("runtime"),
                    )
                    saved = stage / "synthetic.csv"
                    synthetic.to_csv(saved, index=False)
                    _write_json(stage / "metrics.json", {
                        "identity": identity,
                        "synthetic_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
                        "generation": generation_stats,
                        "metrics": {name: asdict(score) for name, score in scores.items()},
                    })
                    # Keep the artifact required for replay and the adapter log.
                    # Training caches remain inside the temporary run directory.
                    published = Path(temporary) / "published"
                    published.mkdir()
                    for name in ("metrics.json", "synthetic.csv", "adapter.log"):
                        if (stage / name).is_file():
                            shutil.move(stage / name, published / name)
                    published.rename(destination)
                    clear_failure(destination)
                    count["completed"] += 1
                except Exception as exc:
                    errors = destination.parent / "failures"
                    errors.mkdir(exist_ok=True)
                    if (stage / "adapter.log").is_file():
                        shutil.copyfile(stage / "adapter.log", errors / f"{method}.log")
                    _write_json(errors / f"{method}.json", {"identity": identity, "error": str(exc)})
                    count["failed"] += 1
    _collect_metrics(output, expanded["cases"], expanded["methods"])
    return count
