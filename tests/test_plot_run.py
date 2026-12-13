"""Exercise the optional rendering path with generated tables and no model training."""

import runpy
from pathlib import Path

import pandas as pd
import pytest

from dmf_dymeg.pipeline.experiments import _paired_timing

pytest.importorskip("matplotlib")
plot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/plot_run.py"))["plot"]


def test_local_plots(tmp_path):
    methods = ["dymeg", "great", "paft", "grade", "holdout", "train"]
    metrics = ["Shape", "Trend", "TSTR", "Global Utility", "Authenticity", "DCR Score"]
    summary = pd.DataFrame([
        dict(method=m, metric=metric, mean=((i + 3 * j) % 6) / 5, count=2)
        for i, m in enumerate(methods) for j, metric in enumerate(metrics)
    ])
    summary.loc[1, "mean"] = None
    summary.to_csv(tmp_path / "adtm-summary.csv", index=False)
    variants = ["dymeg", "all_shared", "all_shifted", "random_routing", "empty_context"]
    regimes = pd.DataFrame([
        dict(method=m, regime=regime, adtm=(i + j + 1) / 7)
        for i, m in enumerate(variants) for j, regime in enumerate(("cms", "rme"))
    ])
    regimes.to_csv(tmp_path / "regime-adtm.csv", index=False)
    regimes.groupby("method").adtm.mean().to_csv(tmp_path / "equal-regime-adtm.csv")
    timings = pd.DataFrame([
        dict(case=f"{regime}_{w}", method=m, batch=batch, regime=regime, workload=f"{regime}_{w}",
             generation_sec_per_1k=(i + 1) * 2 + w, pipeline_sec=(i + 1) + w + 10)
        for regime in ("cms", "rme") for w in (1, 2) for i, m in enumerate(methods[:4]) for batch in (16, 32)
    ])
    _paired_timing(timings, tmp_path, {"bootstrap_repeats": 20})
    output = tmp_path / "plots"
    for view in ("privacy", "stationary", "ablation", "runtime"):
        plot(tmp_path, view, output)
    assert len(list(output.glob("*.pdf"))) == len(list(output.glob("*.png"))) == 4
    assert all(f.read_bytes().startswith(b"%PDF") for f in output.glob("*.pdf"))
    assert all(f.read_bytes().startswith(b"\x89PNG") for f in output.glob("*.png"))
    with pytest.raises(ValueError, match="one reference"):
        plot(tmp_path, "runtime", output, "srt")
    summary.iloc[:0].to_csv(tmp_path / "adtm-summary.csv", index=False)
    with pytest.raises(ValueError, match="No completed"):
        plot(tmp_path, "privacy", output)
