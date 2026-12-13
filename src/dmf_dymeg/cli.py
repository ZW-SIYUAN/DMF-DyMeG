"""Command line for DMF evaluation and the paper's generation experiments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .baselines.external import load_runtimes
from .dmf.demo import run_demo
from .dmf.evaluate import evaluate_dmf
from .pipeline import cms, experiments


def _evaluation_csv(path: Path, source: str, *, strict: bool, **options) -> pd.DataFrame:
    try:
        if not strict:
            return pd.read_csv(path, **options)
        return _strict_csv(path, source, **options)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Cannot read {source} CSV {path.name!r}. Save it as UTF-8 and retry.") from exc


def _strict_csv(path: Path, source: str, **options) -> pd.DataFrame:
    # Inspect the original header before pandas can rename a duplicate to "name.1".
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            rows = csv.reader(stream, strict=True)
            header = next((row for row in rows if row), [])
        except csv.Error as exc:
            raise ValueError(f"{source} has a malformed CSV header.") from exc
        if not header or any(not col.strip() for col in header):
            raise ValueError(f"{source} needs a CSV header with nonempty column names.")
        repeated = [col for col, count in Counter(header).items() if count > 1]
        if repeated:
            raise ValueError(f"{source} has duplicate CSV columns {repeated}.")
        # An extra field on every row can otherwise become a silent pandas index.
        try:
            for row in rows:
                if row and len(row) != len(header):
                    raise ValueError(
                        f"{source} CSV line {rows.line_num} has {len(row)} fields. Expected {len(header)}."
                    )
        except csv.Error as exc:
            raise ValueError(f"{source} has a malformed CSV row near line {rows.line_num}.") from exc
        stream.seek(0)
        return pd.read_csv(stream, **options)


def _evaluate(args: argparse.Namespace) -> dict:
    strict = args.input_policy == "strict"
    labels = [name.strip() for group in args.categorical for name in group.split(",")]
    if any(not name or name == "E" for name in labels) or len(labels) != len(set(labels)):
        raise ValueError("Use distinct feature names in --categorical. E is the environment column.")
    options = {}
    if strict:
        # Keep literal labels such as NA and NULL. Empty fields are missing.
        options = {"keep_default_na": False, "na_values": [""], "float_precision": "round_trip"}
    if labels:
        options["dtype"] = dict.fromkeys(labels, str)
    reference = _evaluation_csv(args.reference, "reference", strict=strict, **options)
    unknown = sorted(set(labels) - set(reference))
    if unknown:
        raise ValueError(f"Unknown --categorical columns in reference {unknown}.")
    if strict:
        # A candidate may only contain the numeric-looking subset of a text column.
        options["dtype"] = {
            col: str for col in reference if not pd.api.types.is_numeric_dtype(reference[col])
        }
    scores = evaluate_dmf(
        reference,
        _evaluation_csv(args.synthetic, "synthetic", strict=strict, **options),
        reference_holdout=_evaluation_csv(args.holdout, "holdout", strict=strict, **options) if args.holdout else None,
        input_policy=args.input_policy,
        missing_policy=args.missing_policy,
    )
    return {name: asdict(score) for name, score in scores.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    demo = subcommands.add_parser("demo", help="Score a generated CPU example with SCM truth.")
    demo.add_argument("--seed", type=int, default=11)
    evaluate = subcommands.add_parser("evaluate", help="Score the practical axes of a local table.")
    evaluate.add_argument("--reference", type=Path, required=True)
    evaluate.add_argument("--synthetic", type=Path, required=True)
    evaluate.add_argument("--holdout", type=Path, help="Real P-EF test rows excluded from generator training.")
    evaluate.add_argument("--categorical", action="append", default=[], metavar="COL[,COL]",
                          help="Read these features as text in every table. Repeat for multiple columns.")
    evaluate.add_argument(
        "--input-policy", choices=["strict", "legacy"], default="strict",
        help="Reject missing cells, unseen categories and invalid numbers (default), "
             "or use the legacy CSV and scalar-code fallbacks.",
    )
    evaluate.add_argument(
        "--missing-policy", choices=["preserve", "legacy_zero_fill"], default="preserve",
        help="Handle undefined P-BS scores independently of input validation (default: preserve).",
    )
    tables = subcommands.add_parser("report", help="Build paper tables. RQ1 includes RQ1 and RQ2 correlations.")
    tables.add_argument("path", type=Path, help="A run directory or raw-metrics.csv.")
    tables.add_argument("--table", required=True, choices=["rq1", "rq3", "rq4"])
    tables.add_argument("--holdout", type=Path, help="Separate run containing the matching Holdout rows.")
    tables.add_argument("--diagnostics", type=Path, help="RQ1 components. Defaults to a sibling raw-diagnostics.csv.")
    tables.add_argument("--output", type=Path, help="Destination directory. Defaults to reports under the run.")
    tables.add_argument("--allow-partial", action="store_true", help="Report fewer cases with complete pools.")
    protocol = subcommands.add_parser("run", help="Run or plan generation, ablation, timing or appendix audits.")
    protocol.add_argument("protocol", type=Path)
    protocol.add_argument("--runtimes", type=Path)
    protocol.add_argument("--output", type=Path)
    selection = protocol.add_mutually_exclusive_group()
    selection.add_argument("--method")
    selection.add_argument("--pool", help="Evaluate one declared method pool in a robustness audit.")
    protocol.add_argument(
        "--source", metavar="NAME=DIR", action="append", default=[],
        help="Read a prior generation run for an appendix audit. Repeat for multiple sources.",
    )
    protocol.add_argument("--case", action="append", help="Select a case ID or real dataset. Repeat to select several.")
    protocol.add_argument("--data-root", type=Path, default=Path("data"))
    protocol.add_argument("--download-data", action="store_true", help="Fetch official datasets when local splits are absent.")
    protocol.add_argument("--dry-run", action="store_true")
    protocol.add_argument("--require-ready", action="store_true",
                          help="With --dry-run, exit with code 1 when requirements are missing.")
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            result = run_demo(args.seed)
        elif args.command == "report":
            from .pipeline.report import report

            result = report(args.path, args.table, args.output, args.holdout, allow_partial=args.allow_partial,
                            diagnostics=args.diagnostics)
        elif args.command == "evaluate":
            result = _evaluate(args)
            if args.holdout is None:
                print("Without --holdout, copying training rows can inflate P-EF. "
                      "Use real test rows excluded from generator training.", file=sys.stderr)
        else:
            if args.require_ready and not args.dry_run:
                parser.error("--require-ready requires --dry-run")
            spec = experiments.load(args.protocol)
            required = ["name"] if "audit" in spec else ["cases", "name"]
            missing = [key for key in required if key not in spec]
            if missing:
                raise ValueError(
                    f"{args.protocol} is not a runnable protocol. Missing keys: {', '.join(missing)}."
                )
            runtimes = load_runtimes(args.runtimes)
            runner = experiments if spec.get("format") == "paper" or args.case else cms
            kwargs = {"only": args.method}
            if runner is experiments:
                kwargs.update(selected=args.case, data_root=args.data_root, download=args.download_data)
            if args.pool is not None:
                if spec.get("audit", {}).get("kind") != "evaluator":
                    parser.error("--pool requires an evaluator audit")
                kwargs["pool"] = args.pool
            if args.source:
                if "audit" not in spec:
                    parser.error("--source is only available for appendix audits")
                sources = {}
                for item in args.source:
                    name, _, directory = item.partition("=")
                    if not name or not directory or name in sources:
                        parser.error("Each --source must be a distinct NAME=DIR")
                    sources[name] = Path(directory)
                kwargs["sources"] = sources
            if args.dry_run:
                result = runner.plan(spec, runtimes, **kwargs)
            else:
                if args.output is None:
                    parser.error("run requires --output unless --dry-run is used")
                result = runner.run(spec, runtimes, args.output, **kwargs)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "run" and args.require_ready and not result["ready"]:
        return 1
    return int(bool(result.get("failed", 0))) if isinstance(result, dict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
