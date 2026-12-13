"""Subprocess entrypoint for independently installed paper baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def run(path: Path) -> None:
    request = json.loads(path.read_text(encoding="utf-8"))
    if request.get("version") != 2:
        raise ValueError("Unsupported paper adapter request version.")
    work = path.parent
    method = request["adapter"]
    train = pd.read_csv(work / "train.csv", float_precision="round_trip")
    checkout = Path(request["checkout"]) if request["checkout"] else None
    fd_checkout = Path(request["fd_checkout"]) if request["fd_checkout"] else None
    rows, seed, options = request["rows_per_env"], request["seed"], request["options"]
    if method in {"official_great", "official_paft", "official_grade"}:
        from dmf_dymeg.baselines.llm import run as run_llm

        tables, stats = run_llm(
            method, train, rows, options, work / "fit", seed=seed, checkout=checkout,
            fd_checkout=fd_checkout, mode=request["mode"], batches=request["batches"],
        )
    elif method in {"tabddpm", "tabsyn", "tabdiff"}:
        from dmf_dymeg.baselines.diffusion import run as run_diffusion

        table, stats = run_diffusion(
            method, checkout, train, options, work, rows=rows, seed=seed,
            regime=request["regime"], case_seed=request["case_seed"],
        )
        tables = {0: table}
    elif method in {"tabddpm_env", "radialgan"}:
        from dmf_dymeg.baselines.conditional import run as run_conditional

        table, stats = run_conditional(method, train, options, rows, seed, checkout)
        tables = {0: table}
    else:
        raise ValueError(f"Unsupported paper adapter {method!r}.")
    for batch, table in tables.items():
        table.to_csv(work / f"sample-{batch}.csv", index=False)
    (work / "adapter.json").write_text(json.dumps(stats, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
