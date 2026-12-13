"""Prepare a disposable two-environment dataset and register a local adapter."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def prepare(root: Path) -> None:
    """Create three independent balanced splits and an absolute worker command."""
    directory = root / "splits/rme/Sensor/11"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for split, rows in [("train", 64), ("valid", 16), ("test", 64)]:
        env = np.repeat([0, 1], rows)
        x = rng.normal(size=len(env))
        # One sensor drifts after recalibration. The other signals stay stable.
        data = pd.DataFrame({
            "E": env, "reading": x + 5 * env, "ambient": rng.normal(size=len(env)),
            "pressure": rng.normal(size=len(env)), "target": x + rng.normal(0, 0.5, len(env)),
        })
        with (directory / f"{split}.csv").open("x", encoding="utf-8", newline="") as stream:
            data.to_csv(stream, index=False)
    worker = Path(__file__).resolve().with_name("sample.py")
    with (root / "runtimes.local.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump({"sensor": {"command": [sys.executable, str(worker)]}}, stream)


if __name__ == "__main__":
    prepare(Path("outputs/custom"))
