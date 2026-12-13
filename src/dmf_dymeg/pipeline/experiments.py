"""Plan and execute generation, ablation, timing and appendix protocols."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import traceback
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from dmf_dymeg.baselines.diffusion import DIFFUSION, resample_by_environment
from dmf_dymeg.baselines.external import (
    PAPER_ADAPTERS,
    Runtime,
    generate_external,
    generate_paper,
)
from dmf_dymeg.data.real import RealData, load_real, split_directory
from dmf_dymeg.data.scm import SCMCase, make_regime_datasets, sample_from_case
from dmf_dymeg.data.table import TableSchema
from dmf_dymeg.dmf.aggregation import adtm
from dmf_dymeg.dymeg.model import DyMeG
from dmf_dymeg.dymeg.plan import DyMeGConfig
from dmf_dymeg.pipeline import provenance
from dmf_dymeg.pipeline.cms import _case, _identifier, _read_json, _write_json
from dmf_dymeg.pipeline.metrics import score
from dmf_dymeg.pipeline.output import clear_failure, output_lock
from dmf_dymeg.pipeline.timing import (
    audit_trainable,
    device_for,
    measure_batch,
    synchronize,
)

REGIMES = {"controlled_scm": "cms", "rme": "rme", "srt": "srt"}
LOCAL_ADAPTERS = {"dymeg", "holdout", "train", "train_resample", "scm_regime"}


def _merge(base: dict, updates: dict) -> dict:
    merged = dict(base)
    for key, value in updates.items():
        previous = merged.get(key)
        merged[key] = _merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return merged


def load(path: Path, ancestors: tuple[Path, ...] = ()) -> dict:
    """Resolve protocol inheritance relative to the referring YAML file."""
    path = path.resolve()
    if path in ancestors:
        raise ValueError(f"Circular protocol inheritance at {path}.")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"Expected a protocol mapping in {path}.")
    bases = spec.pop("extends", [])
    if isinstance(bases, str):
        bases = [bases]
    combined: dict = {}
    for base in bases:
        combined = _merge(combined, load(path.parent / base, (*ancestors, path)))
    combined = _merge(combined, spec)
    if "include_cases" in spec:
        combined["cases"] = [
            case for source in spec["include_cases"]
            for case in _cases(load(path.parent / source, (*ancestors, path)))
        ]
    combined.pop("include_cases", None)
    for source in combined.get("audit", {}).get("sources", {}).values():
        if isinstance(source.get("protocol"), str):
            source["protocol"] = load(path.parent / source["protocol"], (*ancestors, path))
    return combined


def _cases(protocol: dict) -> list[dict]:
    default = protocol.get("dataset")
    cases = []
    for base in protocol["cases"]:
        case = {**(protocol.get("case_defaults") or {}), **base}
        _identifier(case["case_id"])
        case["regime"] = case.get("regime", REGIMES.get(default))
        if protocol.get("positive_cases_only") and case["regime"] == "cms" and case["shift_count"] == 0:
            continue
        if case["regime"] not in REGIMES.values():
            raise ValueError(f"Unknown regime for {case['case_id']!r}.")
        if "dataset_name" in case:
            _identifier(case["dataset_name"])
        repeats = case.get("execution_seeds", protocol.get("execution_seeds"))
        if repeats is None:
            cases.append(case)
            continue
        for seed in repeats:
            cases.append({
                **case, "case_id": f"{case['case_id']}_seed{int(seed)}",
                "base_case": case["case_id"], "execution_seed": int(seed),
            })
    ids = [case["case_id"] for case in cases]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("A protocol needs nonempty and unique expanded case IDs.")
    subset = protocol.get("case_subset")
    if subset is None:
        return cases
    if len(set(subset)) != len(subset) or not subset or not set(subset).issubset(ids):
        raise ValueError("A protocol case subset must contain distinct, defined case IDs.")
    by_id = {case["case_id"]: case for case in cases}
    return [by_id[case_id] for case_id in subset]


def _batches(protocol: dict, seed: int) -> list[int]:
    timed = protocol.get("timing", {})
    batches = timed.get("batches", [])
    order = timed.get("batch_order_by_seed", {}).get(str(seed), batches)
    if sorted(order) != sorted(batches) or any(type(item) is not int or item < 1 for item in batches):
        raise ValueError("Timing requires the same positive batch sizes in every seed's batch order.")
    if len(set(batches)) != len(batches):
        raise ValueError("Timing batch sizes must be unique.")
    return order


def _methods(protocol: dict, only: str | None) -> list[str]:
    pool = protocol.get("method_pool", list(protocol["methods"]))
    if not pool or len(set(pool)) != len(pool):
        raise ValueError("A protocol needs a nonempty and unique method pool.")
    for name in pool:
        _identifier(name)
        if name not in protocol["methods"]:
            raise ValueError(f"Undefined method {name!r}.")
    if only is not None and only not in pool:
        raise ValueError(f"Unknown selected method {only!r}.")
    return [only] if only else pool


def _formal_case_index(case: dict) -> int:
    graph = ("er", "scale_free", "motif").index(case["graph_family"])
    replicate = (11, 22, 33).index(case["seed"])
    if case["shift_count"] == 0:
        return 145 + graph * 3 + replicate
    shift = ("coefficient", "nonlinear", "noise", "mixed").index(case["shift_type"])
    kind = ("roots", "non_roots").index(case["shift_target_kind"])
    return 1 + (2 - case["shift_count"]) * 72 + graph * 24 + shift * 6 + kind * 3 + replicate


def _method_spec(protocol: dict, case: dict, method: str) -> dict:
    base = protocol["methods"][method]
    if "extends_method" in base:
        base = _merge(protocol["methods"][base["extends_method"]], base)
    profile = base.get("profile", method)
    overrides = case.get("method_overrides", {})
    return _merge(
        _merge(_merge(base, protocol.get("regime_profiles", {}).get(case["regime"], {}).get(profile, {})),
               overrides.get(profile, {})),
        overrides.get(method, {}),
    )


def _seed(protocol: dict, case: dict, method: str, options: dict) -> int:
    if options.get("seed_policy") == "official_cms":
        return 11 + 1_000_003 * _formal_case_index(case) + 1009 * options.get("seed_method_index", 1)
    if options.get("seed_policy") == "appendix":
        names = {
            "great_pooled": "great_pooled", "great_sep": "great_sep_strong",
            "tabddpm_env": "tabddpm_env", "radialgan": "radialgan_domain",
        }
        # Keep the original hash prefix. Changing it changes every appendix seed.
        payload = f"exp08-direct-adaptation-v1.0|{case['case_id']}|{names[method]}|formal|final"
        return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**31 - 1)
    if options.get("seed") is not None:
        return int(options["seed"])
    return int(case.get("execution_seed", case.get("seed", protocol.get("seed", 11)))) + int(options.get("seed_offset", 0))


def _data_seed(case: dict) -> int:
    return int(case.get("seed", case.get("execution_seed", 11)))


def _adapter_issue(adapter: str, runtime: Runtime | None, spec: dict, timed: bool) -> str | None:
    if timed and adapter not in {"dymeg", "official_great", "official_paft", "official_grade"}:
        return "This adapter does not support paired timing."
    if adapter == "dymeg":
        required = ("torch", "transformers", "peft")
        absent = [name for name in required if importlib.util.find_spec(name) is None]
        return f"Install the llm extra for {', '.join(absent)}." if absent else None
    if adapter in LOCAL_ADAPTERS:
        return None
    if adapter not in PAPER_ADAPTERS and adapter != "external":
        return f"Unknown adapter {adapter!r}."
    if runtime is None:
        return f"Configure an independently installed runtime named {spec.get('runtime', adapter)!r}."
    return runtime.check(spec.get("revision"), adapter=adapter)


def _select_cases(all_cases: list[dict], selected: list[str] | None) -> list[dict]:
    if selected:
        matches = set(selected) & ({case["case_id"] for case in all_cases} | {case.get("dataset_name") for case in all_cases})
        if set(selected) != matches:
            raise ValueError(f"Unknown selected cases {sorted(set(selected) - matches)}.")
        return [case for case in all_cases if case["case_id"] in matches or case.get("dataset_name") in matches]
    return all_cases


def _srt_holdout(case: dict, spec: dict) -> bool:
    return case["regime"] == "srt" and spec.get("adapter") == "holdout" and bool(spec.get("paper_reference"))


def _missing_data(
    cases: list[dict], data_root: Path, download: bool, *, holdout_cases: set[str] | None = None,
) -> dict:
    inputs = {}
    for case in cases:
        if case["regime"] == "cms":
            continue
        folder = split_directory(data_root.resolve(), case["regime"], case["dataset_name"], _data_seed(case))
        files = [(folder / f"{split}.csv").is_file() for split in ("train", "valid", "test")]
        if not all(files) and (any(files) or not download):
            inputs[case["case_id"]] = f"Supply train.csv, valid.csv and test.csv in {folder} or request data download."
        elif all(files) and holdout_cases and case["case_id"] in holdout_cases and not (folder / "holdout.csv").is_file():
            inputs[case["case_id"]] = f"Supply an independent, equal-size holdout.csv in {folder} for SRT Holdout."
    return inputs


def plan(
    protocol: dict, runtimes: dict[str, Runtime], *, only: str | None = None, selected: list[str] | None = None,
    data_root: Path = Path("data"), download: bool = False, sources: dict[str, Path] | None = None,
    pool: str | None = None,
) -> dict:
    _identifier(protocol["name"])
    if "audit" in protocol:
        from . import audits

        return audits.plan(protocol, only=only, pool=pool, selected=selected, data_root=data_root,
                           download=download, sources=sources or {})
    if sources or pool is not None:
        raise ValueError("Only audit protocols accept generation sources or a selected pool.")
    methods = _methods(protocol, only)
    cases = _select_cases(_cases(protocol), selected)
    checks = {}
    for name in methods:
        checked = set()
        checks[name] = None
        for case in cases:
            spec = _method_spec(protocol, case, name)
            adapter = spec.get("adapter", name)
            runtime_name = spec.get("runtime", adapter)
            key = (adapter, runtime_name, spec.get("revision"))
            if key in checked:
                continue
            checked.add(key)
            checks[name] = _adapter_issue(adapter, runtimes.get(runtime_name), spec, bool(protocol.get("timing")))
            if checks[name]:
                break
    holdout_cases = {
        case["case_id"] for case in cases if case["regime"] == "srt"
        and any(_srt_holdout(case, _method_spec(protocol, case, method)) for method in methods)
    }
    inputs = _missing_data(cases, data_root, download, holdout_cases=holdout_cases)
    tasks = []
    for case in cases:
        seed = _data_seed(case)
        batches = _batches(protocol, int(case.get("execution_seed", seed)))
        case_id, regime = case["case_id"], case["regime"]
        tasks.append({
            "case_id": case_id, "regime": regime, "data_seed": seed, "batches": batches,
            "method_seeds": {name: _seed(protocol, case, name, _method_spec(protocol, case, name)) for name in methods},
        })
    return {
        "protocol": protocol["name"], "methods": checks, "missing_data": inputs, "cases": tasks,
        "method_seeds": {
            name: tasks[0]["method_seeds"][name]
            for name in methods if len({task["method_seeds"][name] for task in tasks}) == 1
        },
        "units": len(tasks) * len(methods),
        "sampling_runs": sum(len(task["batches"]) or 1 for task in tasks) * len(methods),
        "ready": not inputs and all(problem is None for problem in checks.values()),
    }


@dataclass(frozen=True)
class Data:
    train: pd.DataFrame
    schema: TableSchema
    real: RealData | None
    oracle: SCMCase | None
    quota: int
    digest: str


def _load_case(
    protocol: dict, case: dict, data_root: Path, download: bool, *, include_holdout: bool = False,
) -> Data:
    seed = _data_seed(case)
    regime = case["regime"]
    real, oracle = None, None
    if regime == "cms":
        oracle = _case({**case, "seed": seed}, degree=protocol.get("avg_degree", 2.0))
        train = sample_from_case(oracle, samples_per_env=case["samples_per_env"], seed=seed + 31)
        quota = case["generation_samples_per_env"]
    else:
        real = load_real(regime, case["dataset_name"], seed, data_root, case, download=download,
                         include_holdout=include_holdout)
        train = real.train if regime == "rme" else real.train.assign(E=0)
        quota = case.get("generation_samples_per_env", len(train) // train["E"].nunique())
    if type(quota) is not int or quota <= 0:
        raise ValueError("The requested generation quota must be a positive integer.")
    splits = (real.train, real.valid, real.test) if real else (train,)
    digest = hashlib.sha256()
    for frame in splits:
        digest.update(frame.to_csv(index=False).encode())
        digest.update(frame.dtypes.astype(str).to_json().encode())
    return Data(train, TableSchema.fit(train, reference_environment=0), real, oracle, quota, digest.hexdigest())


def _local_dymeg(data: Data, options: dict, seed: int, batches: list[int], timing: dict):
    config = DyMeGConfig.from_dict(options.get("config", {}))
    model = DyMeG(config, offline=options.get("offline", False))
    if not batches:
        model.fit(data.train, schema=data.schema, seed=seed)
        sampled = model.sample(rows_per_env=data.quota, seed=seed + 101, restart_rng=False)
        return {0: sampled.table}, {
            **model.training_stats, **sampled.stats, "order_and_gate_sha256": model.plan.route_digest(),
        }
    device = device_for(timing.get("device", "cuda"))
    model.fit(data.train, schema=data.schema, seed=seed, synchronize=partial(synchronize, device))
    model.warmup(seed=seed + 70_001)
    targets = config.llm.get("peft", {}).get("target_modules", ["c_attn"])
    params = audit_trainable(model.trainable_parameters(), targets)
    outputs, stats = {}, {}
    for batch in batches:
        def sample(observer, batch=batch):
            result = model.sample_encoded(
                rows_per_env=data.quota, seed=seed + 91_003, generation={"batch_size": batch},
                batch_observer=observer,
            )
            return result.table, result.stats

        encoded, stats[str(batch)] = measure_batch(sample, batch=batch, device=device, fit_stats=model.training_stats)
        outputs[batch] = model.decode(encoded)
    plan = model.plan
    return outputs, {
        **model.training_stats, "parameter_audit": params, "batches": stats,
        "order_and_gate_sha256": plan.route_digest(), "context_edges": int(plan.adjacency.sum()),
    }


def _generate(data: Data, case: dict, options: dict, seed: int, batches: list[int], timing: dict,
              runtime: Runtime | None, method: str, work: Path):
    adapter = options.get("adapter", method)
    mode = options.get("conditioning", "E_as_column")
    if adapter == "dymeg":
        return _local_dymeg(data, options, seed, batches, timing)
    if adapter == "train":
        return {0: data.train.copy()}, {}
    if adapter == "train_resample":
        if options.get("with_replacement", True):
            sampled = pd.concat([
                block.sample(n=data.quota, replace=True, random_state=seed + int(env))
                for env, block in data.train.groupby("E", sort=True)
            ], ignore_index=True)
        else:
            sampled = resample_by_environment(data.train, data.quota, seed)
        return {0: sampled}, {}
    if adapter == "holdout":
        if _srt_holdout(case, options):
            if data.real is None or data.real.holdout is None:
                raise ValueError("SRT paper Holdout requires an independent equal-size split.")
            return {0: data.real.holdout.assign(E=0)}, {}
        if options.get("paper_reference"):
            # Independent SCM draw or the original test split, in its recorded row order.
            table = data.real.test.copy() if data.real else sample_from_case(
                data.oracle, samples_per_env=data.quota, seed=_data_seed(case) + options["sample_offset"],
            )
            return {0: table}, {}
        holdout = data.real.test if data.real else sample_from_case(
            data.oracle, samples_per_env=data.quota, seed=_data_seed(case) + 73,
        )
        if case["regime"] == "srt":
            holdout = holdout.assign(E=0)
        return {0: resample_by_environment(holdout, data.quota, seed)}, {}
    if adapter == "scm_regime":
        generated = make_regime_datasets(
            data.oracle, samples_per_env=data.quota, seed=_data_seed(case), regimes=[method],
        )[method]
        return {0: generated}, {}
    if adapter == "external":
        table = generate_external(
            runtime, data.train, method=method, mode=mode, rows_per_env=data.quota, seed=seed,
            options=options.get("config", {}), work=work, timeout=options.get("timeout"),
        )
        return {0: table}, {}
    tables, stats = generate_paper(
        runtime, data.schema.encode(data.train), adapter=adapter, mode=mode, rows_per_env=data.quota,
        seed=seed, options=options.get("config", {}), work=work, batches=batches, regime=case["regime"],
        case_seed=_data_seed(case), timeout=options.get("timeout"),
    )
    expected = data.schema.scalar.x_columns + ["E"]
    result = {}
    for batch, frame in tables.items():
        if (not frame.columns.is_unique or set(frame) != set(expected)
                or not np.isfinite(frame.to_numpy(dtype=float)).all()
                or not frame["E"].isin(range(len(data.schema.labels))).all()):
            raise ValueError("The paper adapter returned invalid encoded columns, values or environments.")
        if case["regime"] == "srt" and adapter not in DIFFUSION and not batches:
            frame = resample_by_environment(frame, data.quota, seed + 17)
        result[batch] = data.schema.decode(frame)
    return result, stats


def _validate(data: Data, table: pd.DataFrame, *, exact_quota: bool) -> None:
    if not table.columns.is_unique or set(table) != set(data.train):
        raise ValueError("Generated columns differ from the requested schema.")
    counts = table.groupby("E").size().to_dict()
    if table["E"].isna().any() or set(counts) != set(data.train["E"]):
        raise ValueError(f"Generated environments differ from the training set. Counts were {counts}.")
    if exact_quota and any(count != data.quota for count in counts.values()):
        raise ValueError(f"Expected {data.quota} generated rows per environment. Counts were {counts}.")
    numeric = list(data.train.select_dtypes(include="number"))
    if not np.isfinite(table[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Generated numerical columns must be finite.")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_stats(value):
    if isinstance(value, dict):
        return {str(key): _json_stats(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_stats(item) for item in value]
    if isinstance(value, np.integer | np.bool_):
        return value.item()
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    return value


def _identity(protocol: dict, case: dict, method: str, seed: int, spec: dict, data: Data, runtime: Runtime | None,
              implementation: dict | None = None):
    adapter = spec.get("adapter", method)
    source = runtime.checkout / PAPER_ADAPTERS[adapter] if runtime and runtime.checkout and adapter in PAPER_ADAPTERS else None
    fd = (runtime.fd_checkout or runtime.checkout) if runtime and adapter in {"official_paft", "official_grade"} else None
    files = provenance.command_files(runtime.command) if runtime else {}
    for path in (source, fd / "fd_extraction/hyfd/hyfd.py" if fd else None):
        if path and path.is_file():
            files[str(path)] = provenance.file_digest(path)
    # Adding a local Holdout must not invalidate previously completed generators.
    control = {}
    if _srt_holdout(case, spec) and data.real is not None and data.real.holdout is not None:
        control["holdout_sha256"] = hashlib.sha256(data.real.holdout.to_csv(index=False).encode()).hexdigest()
    return {
        **control,
        "recipe": hashlib.sha256(json.dumps([protocol["name"], case, spec, protocol.get("timing"),
                                             protocol.get("evaluation"), protocol.get("method_pool")],
                                            sort_keys=True).encode()).hexdigest(),
        "data": data.digest, "method": method, "seed": seed,
        "implementation": implementation or provenance.implementation(),
        "runtime": None if runtime is None else {
            "command": list(runtime.command), "checkout": str(runtime.checkout), "fd_checkout": str(runtime.fd_checkout),
            "command_files": files,
        },
    }


def _signature_index(protocol: dict, case: dict, method: str, all_cases: list[dict]) -> int:
    # Fixed order for RME's per-candidate permutation seed, independent of command selection.
    order = protocol.get("evaluation", {}).get("signature_order", protocol.get("method_pool", list(protocol["methods"])))
    ordered_cases = sorted(item["case_id"] for item in all_cases)
    return ordered_cases.index(case["case_id"]) * len(order) + (order.index(method) if method in order else 0)


def _scoring_setup(protocol: dict, case: dict, options: dict, method: str, data: Data) -> tuple[dict, pd.DataFrame]:
    scoring = _merge(protocol.get("evaluation", {}), case.get("evaluation", {}))
    if options.get("adapter") == "holdout" and options.get("paper_reference") and case["regime"] != "srt":
        # Use the full experiment's order even when --case selects just one split.
        cases = [c["case_id"] for c in _cases({**protocol, "case_subset": None})]
        if case["regime"] == "rme":
            i = sorted(cases).index(case["case_id"])
            return {**scoring, "reference_seed_offset": 10_000 + i, "synthetic_seed_offset": 20_000 + i}, data.train
        # The reference builder numbered only the 144 positive cases. The nine
        # controls sit between the two positive blocks in the public YAML.
        positive = case["shift_count"] > 0
        index = _formal_case_index(case) if positive else cases.index(case["case_id"]) + 1
        names = sorted(key.replace("pos_sc2_", "pos_") for key in cases
                       if not positive or key.startswith("pos_"))
        key = case["case_id"].replace("pos_sc2_", "pos_")
        # Each sorted chunk contained two controls per case, Holdout first.
        position = names.index(key)
        return {
            **scoring, "structural_seed": 11 + 100_003 * index + 1009 * 2 + 41,
            "signature_source": "paper_csv" if positive else "memory",
            "runtime": _merge(scoring.get("runtime", {}), options["reference_runtime"]),
            "synthetic_seed_offset": 20_000 + 2 * (position % options["signature_chunk_size"]),
        }, data.train
    if options.get("adapter") != "scm_regime":
        return scoring, data.train
    case_index = _formal_case_index(case)
    regime_index = scoring["diagnostic_order"].index(method) + 1
    reference = sample_from_case(data.oracle, samples_per_env=data.quota, seed=_data_seed(case) + 101)
    return {
        **scoring, "structural_seed": _data_seed(case) + 100 * regime_index,
        "runtime": _merge(scoring.get("runtime", {}), scoring.get("diagnostic_runtime", {})),
        "reference_seed_offset": 10_000 + case_index,
        "synthetic_seed_offset": 20_000 + 100 * case_index + regime_index,
    }, reference


def _write_table(frame: pd.DataFrame, output: Path, name: str) -> None:
    with TemporaryDirectory(prefix=".report-", dir=output) as temporary:
        stage = Path(temporary) / name
        frame.to_csv(stage, index=False)
        stage.replace(output / name)


def _coverage(output: Path, frame: pd.DataFrame, pool: list[str], cases: list[dict]) -> None:
    """Expose missing methods independently of undefined scores and zero ADTM spans."""
    observed = frame.groupby(["case", "metric"])["method"].agg(set).to_dict()
    metrics = frame.groupby("regime")["metric"].unique().to_dict()
    rows = []
    for case in cases:
        for metric in metrics.get(case["regime"], ["*"]):
            present = observed.get((case["case_id"], metric), set())
            missing = [method for method in pool if method not in present]
            rows.append({
                "case": case["case_id"], "regime": case["regime"], "metric": metric,
                "expected": len(pool), "observed": len(present),
                "complete": not missing, "missing_methods": ",".join(missing),
            })
    _write_table(pd.DataFrame(rows), output, "adtm-coverage.csv")


def _report(output: Path, protocol: dict, all_cases: list[dict], implementation: dict) -> None:
    raw, times, diagnostics = [], [], []
    checked = set()
    pool = _methods(protocol, None)
    for case in all_cases:
        plans = set()
        inputs = set()
        for method in pool:
            path = output / case["case_id"] / method / "metrics.json"
            if not path.is_file():
                continue
            record = _read_json(path)
            identity = record["identity"]
            provenance.check_implementation(identity, implementation, path)
            provenance.check_scripts(identity, path, checked)
            inputs.add(identity["data"])
            if len(inputs) > 1:
                raise ValueError(f"Inconsistent data splits for {case['case_id']}. Use a new --output.")
            if protocol.get("timing", {}).get("require_matching_route_plan"):
                plans.add(record["generation"]["order_and_gate_sha256"])
            for batch, scores in record["metrics"].items():
                raw.extend(
                    {"case": case["case_id"], "regime": case["regime"], "method": method, "batch": int(batch),
                     "metric": name, **value}
                    for name, value in scores.items()
                )
            for batch, scores in record.get("diagnostics", {}).items():
                diagnostics.extend(
                    {"case": case["case_id"], "regime": case["regime"], "method": method, "batch": int(batch),
                     "metric": name, **component}
                    for name, component in scores.items()
                )
            for batch, stats in record["generation"].get("batches", {}).items():
                fields = {key: val for key, val in stats.items() if isinstance(val, int | float | str) or val is None}
                times.append({
                    "case": case["case_id"], "workload": case.get("base_case", case["case_id"]),
                    "execution_seed": case.get("execution_seed", _data_seed(case)),
                    "regime": case["regime"], "method": method, "batch": int(batch), **fields,
                })
        if len(plans) > 1:
            raise RuntimeError(f"Locality variants used different frozen order or gates for {case['case_id']}.")
    frame = pd.DataFrame(raw, columns=["case", "regime", "method", "batch", "metric", "value", "status", "reason"])
    _write_table(frame, output, "raw-metrics.csv")
    if diagnostics:
        _write_table(pd.DataFrame(diagnostics, columns=frame.columns), output, "raw-diagnostics.csv")
    if protocol.get("timing"):
        timing = pd.DataFrame(times)
        _write_table(timing, output, "timings.csv")
        _paired_timing(timing, output, protocol["timing"])
    elif len(pool) > 1:
        _coverage(output, frame, pool, all_cases)
        count = frame.groupby(["case", "metric"])["method"].transform("size")
        complete = frame.loc[count == len(pool)]
        normalized = adtm(complete, pool=pool) if not complete.empty else complete.assign(adtm=np.nan)
        _write_table(normalized[["case", "method", "metric", "value", "adtm"]], output, "adtm.csv")
        if protocol.get("evaluation", {}).get("equal_regime_adtm"):
            normalized = normalized.merge(frame[["case", "regime"]].drop_duplicates(), on="case")
            by_metric = normalized.groupby(["regime", "method", "metric"], as_index=False)["adtm"].mean()
            averages = by_metric.groupby(["regime", "method"], as_index=False)["adtm"].mean()
            _write_table(averages, output, "regime-adtm.csv")
            expected = set(case["regime"] for case in all_cases)
            available = averages.dropna(subset=["adtm"]).groupby("method")["regime"].agg(set)
            equal = averages[averages["method"].isin(available.index[available.map(lambda x: x == expected)])]
            _write_table(equal.groupby("method", as_index=False)["adtm"].mean(), output, "equal-regime-adtm.csv")
        summary = normalized.groupby(["method", "metric"])["adtm"].agg(["mean", "std", "count"]).reset_index()
        _write_table(summary, output, "adtm-summary.csv")


def _paired_timing(timing: pd.DataFrame, output: Path, config: dict) -> None:
    reference = config.get("reference_method", "dymeg")
    rng = np.random.default_rng(config.get("bootstrap_seed", 2027))
    repeats = config.get("bootstrap_repeats", 10_000)
    rows = []
    if not timing.empty:
        metrics = ("generation_sec_per_1k", "pipeline_sec")
        baseline = timing[timing["method"] == reference][["case", "batch", *metrics]]
        pairs = timing[timing["method"] != reference].merge(baseline, on=["case", "batch"], suffixes=("", "_ref"))
        for (method, batch), block in pairs.groupby(["method", "batch"]):
            for metric in metrics:
                values = block.assign(log_ratio=np.log(block[metric] / block[metric + "_ref"]))
                estimates, draws = [], []
                for regime, part in values.groupby("regime"):
                    clusters = part.groupby("workload")["log_ratio"].agg(["sum", "size"])
                    indices = rng.integers(len(clusters), size=(repeats, len(clusters)))
                    boot = clusters["sum"].to_numpy()[indices].sum(axis=1) / clusters["size"].to_numpy()[indices].sum(axis=1)
                    estimate = part["log_ratio"].mean()
                    lo, hi = np.exp(np.percentile(boot, (2.5, 97.5)))
                    rows.append({
                        "reference": reference, "method": method, "batch": batch, "metric": metric,
                        "regime": regime, "workloads": len(clusters), "pairs": len(part),
                        "method_over_reference": np.exp(estimate), "ci_low": lo, "ci_high": hi,
                    })
                    estimates.append(estimate)
                    draws.append(boot)
                lo, hi = np.exp(np.percentile(np.mean(draws, axis=0), (2.5, 97.5)))
                rows.append({
                    "reference": reference, "method": method, "batch": batch, "metric": metric,
                    "regime": "equal_regime_macro", "workloads": block["workload"].nunique(), "pairs": len(block),
                    "method_over_reference": np.exp(np.mean(estimates)), "ci_low": lo, "ci_high": hi,
                })
    _write_table(pd.DataFrame(rows, columns=[
        "reference", "method", "batch", "metric", "regime", "workloads", "pairs", "method_over_reference", "ci_low", "ci_high",
    ]), output, "paired-timings.csv")


def _protocol_digest(protocol: dict) -> str:
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def _prepare_output(output: Path, protocol: dict, implementation: dict | None = None) -> None:
    """Validate or publish the manifest while the caller holds the output lock."""
    manifest = output / "protocol.json"
    identity_hash = _protocol_digest(protocol)
    if manifest.is_file():
        previous = _read_json(manifest)
        if implementation is not None:
            provenance.check_implementation(previous, implementation, manifest)
        if previous["sha256"] != identity_hash:
            raise ValueError(f"Output directory {output} belongs to a different protocol recipe.")
    else:
        with TemporaryDirectory(prefix=".protocol-", dir=output) as temporary:
            stage = Path(temporary) / "protocol.json"
            _write_json(stage, {"name": protocol["name"], "sha256": identity_hash,
                                "implementation": implementation or protocol.get("implementation")})
            stage.rename(manifest)


def _stage_unit(
    work: Path, data: Data, task: dict, case: dict, method: str, seed: int, options: dict,
    runtime: Runtime | None, protocol: dict, all_cases: list[dict], identity: dict,
) -> Path:
    """Validate generated batches, compute raw scores and stage an atomic publication."""
    case_id, regime = case["case_id"], case["regime"]
    timing = protocol.get("timing", {})
    tables, stats = _generate(data, case, options, seed, task["batches"], timing, runtime, method, work)
    if set(tables) != set(task["batches"] or [0]):
        raise RuntimeError("The adapter omitted one or more requested samples.")
    stage = work / "published"
    stage.mkdir()
    metrics, diagnostics, artifacts = {}, {}, {}
    for batch, table in tables.items():
        adapter = options.get("adapter", method)
        exact = adapter != "train" and not (regime == "rme" and adapter in DIFFUSION)
        _validate(data, table, exact_quota=exact)
        if batch and timing.get("generated_rows", len(table)) != len(table):
            raise ValueError("Generated row count differs from the timing protocol.")
        scoring, train = _scoring_setup(protocol, case, options, method, data)
        if regime == "srt":
            train = train.drop(columns="E")
            table = table.drop(columns="E")
        components = {}
        # Preserve the historical RME/SRT identifiers used by the DCR seed hash.
        scores = score(
            regime, train, table, oracle=data.oracle, real=data.real, config=scoring,
            case_id=case.get("metric_case_id", case_id) if regime == "cms" else
            f"track{'C' if regime == 'rme' else 'D'}_{case['dataset_name']}_seed{_data_seed(case)}",
            method_seed=seed,
            signature_index=_signature_index(protocol, case, method, all_cases), diagnostics=components,
        ) if scoring.get("enabled", True) else {}
        if regime == "cms" and case.get("shift_count") == 0 and scoring.get("positive_only"):
            for metric in scoring["positive_only"]:
                scores[metric] = type(scores[metric])(None, "not_applicable", "no_shift_control")
            for name in ("PMSR", "Recall"):
                if name in components:
                    components[name] = type(components[name])(None, "not_applicable", "no_shift_control")
        name = f"synthetic-b{batch}.csv" if batch else "synthetic.csv"
        path = stage / name
        table.to_csv(path, index=False)
        artifacts[name] = _digest(path)
        metrics[str(batch)] = {name: asdict(value) for name, value in scores.items()}
        diagnostics[str(batch)] = {name: asdict(value) for name, value in components.items()}
    if (work / "adapter.log").is_file():
        shutil.move(work / "adapter.log", stage / "adapter.log")
    _write_json(stage / "metrics.json", {
        "identity": identity, "generation": _json_stats(stats), "metrics": metrics, "diagnostics": diagnostics,
        "artifacts": artifacts,
    })
    return stage


def run(
    protocol: dict, runtimes: dict[str, Runtime], output: Path, *, only: str | None = None,
    selected: list[str] | None = None, data_root: Path = Path("data"), download: bool = False,
    sources: dict[str, Path] | None = None, pool: str | None = None,
) -> dict:
    expansion = plan(protocol, runtimes, only=only, selected=selected, data_root=data_root,
                     download=download, sources=sources, pool=pool)
    if not expansion["ready"]:
        issues = {name: reason for name, reason in expansion["methods"].items() if reason}
        raise ValueError(f"Preflight failed. Requirements {issues}. Data {expansion['missing_data']}.")
    output = output.resolve()
    if "audit" in protocol:
        from . import audits

        return audits.run(protocol, expansion, output, data_root=data_root.resolve(),
                          download=download, sources=sources or {})
    with output_lock(output):
        return _run_generation(protocol, runtimes, output, expansion, data_root.resolve(), download)


def _run_generation(
    protocol: dict, runtimes: dict[str, Runtime], output: Path, expansion: dict, data_root: Path, download: bool,
) -> dict:
    implementation = provenance.implementation()
    _prepare_output(output, protocol, implementation)
    provenance.check_existing(output, implementation)
    all_cases = _cases(protocol)
    selected_by_id = {item["case_id"]: item for item in expansion["cases"]}
    completed = {"completed": 0, "reused": 0, "failed": 0}
    for case in all_cases:
        case_id = case["case_id"]
        if case_id not in selected_by_id:
            continue
        task = selected_by_id[case_id]
        parent = output / case_id
        parent.mkdir(exist_ok=True)
        try:
            include_holdout = any(
                _srt_holdout(case, _method_spec(protocol, case, name)) for name in task["method_seeds"]
            )
            data = _load_case(protocol, case, data_root, download, include_holdout=include_holdout)
        except (OSError, ValueError, KeyError) as exc:
            for name in task["method_seeds"]:
                _write_failure(parent, name, str(exc))
                completed["failed"] += 1
            continue
        order_by_seed = protocol.get("timing", {}).get("method_order_by_seed", {})
        order = order_by_seed.get(str(case.get("execution_seed", _data_seed(case))), task["method_seeds"])
        for method in order:
            if method not in task["method_seeds"]:
                continue
            seed = task["method_seeds"][method]
            options = _method_spec(protocol, case, method)
            runtime = runtimes.get(options.get("runtime", options.get("adapter", method)))
            identity = _identity(protocol, case, method, seed, options, data, runtime, implementation)
            dest = parent / method
            if dest.exists():
                record = _read_json(dest / "metrics.json")
                if record["identity"] != identity:
                    raise ValueError(f"Existing outputs for {case_id}/{method} use a different recipe or input.")
                for name, digest in record["artifacts"].items():
                    if _digest(dest / name) != digest:
                        raise ValueError(f"Existing output {case_id}/{method}/{name} has changed.")
                clear_failure(dest)
                completed["reused"] += 1
                continue
            with TemporaryDirectory(prefix=".attempt-", dir=parent) as temporary:
                work = Path(temporary)
                try:
                    stage = _stage_unit(
                        work, data, task, case, method, seed, options, runtime, protocol, all_cases, identity,
                    )
                    stage.rename(dest)
                except Exception as exc:
                    _write_failure(parent, method, str(exc), work=work, detail=traceback.format_exc())
                    completed["failed"] += 1
                else:
                    completed["completed"] += 1
                    clear_failure(dest)
    _report(output, protocol, all_cases, implementation)
    return completed


def _write_failure(parent: Path, method: str, message: str, *, work: Path | None = None, detail: str = "") -> None:
    folder = parent / "failures"
    folder.mkdir(exist_ok=True)
    if work is not None and (work / "adapter.log").is_file():
        shutil.copyfile(work / "adapter.log", folder / f"{method}.log")
    _write_json(folder / f"{method}.json", {"error": message, "traceback": detail})
