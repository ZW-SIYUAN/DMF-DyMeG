"""Plot local pipeline summaries. Only the optional plots extra is needed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from dmf_dymeg.pipeline.report import LABELS

NAMES = {**LABELS, "train": "Train", "train_resample": "Train resample", "empty_context": "Empty contexts",
         "all_shared": "All shared", "all_shifted": "All shifted", "random_routing": "Random routing"}
FILES = {
    "privacy": "adtm-summary.csv", "stationary": "adtm-summary.csv",
    "ablation": "regime-adtm.csv", "runtime": "paired-timings.csv",
}
INK, ACCENT = "#163448", "#B44122"


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"No completed comparisons in {path}.")
    if missing := set(columns) - set(frame):
        raise ValueError(f"Missing columns in {path.name} {sorted(missing)}.")
    return frame


def _quality(folder: Path, view: str) -> Figure:
    if view == "ablation":
        data = _read(folder / FILES[view], ["method", "regime", "adtm"])
        values = data.pivot(index="method", columns="regime", values="adtm")
        equal = _read(folder / "equal-regime-adtm.csv", ["method", "adtm"]).set_index("method")
        if set(values.columns) != {"cms", "rme"} or set(values.index) != set(equal.index):
            raise ValueError("The ablation needs matching CMS and RME summaries.")
        values = values[["cms", "rme"]].rename(columns=str.upper)
        values["Equal weight"] = equal.adtm
        counts = None
        title = "Context and routing ablations"
    else:
        data = _read(folder / FILES[view], ["method", "metric", "mean", "count"])
        metrics = ["DCR Score", "Authenticity"] if view == "privacy" else ["Shape", "Trend", "Global Utility", "TSTR"]
        values = data.pivot(index="method", columns="metric", values="mean")
        if not set(metrics) <= set(values):
            raise ValueError(f"The {view} view needs {', '.join(metrics)}.")
        values = values[metrics]
        counts = data.pivot(index="method", columns="metric", values="count")[metrics]
        title = "Training-row copying diagnostics" if view == "privacy" else "Stationary table fidelity"
    if not values.count().sum() or ((values < 0) | (values > 1)).any().any():
        raise ValueError("Expected at least one defined ADTM score and values in [0, 1].")
    methods = sorted(values.index, key=lambda m: (m != "dymeg", m in {"holdout", "train", "train_resample"}, m))
    values = values.loc[methods]
    fig = Figure(figsize=(max(5.5, 2.1 + 1.45 * len(values.columns)), 1.6 + 0.56 * len(methods)), layout="constrained")
    ax = fig.subplots()
    cmap = LinearSegmentedColormap.from_list("fidelity", ["#F1F6F6", "#7BC3BB", "#104561"])
    ax.imshow(values.to_numpy(), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(values.columns)), values.columns, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(methods)), [NAMES.get(m, m) for m in methods])
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    for i, (name, row) in enumerate(values.iterrows()):
        if name == "dymeg":
            ax.get_yticklabels()[i].set(color=ACCENT, weight="bold")
        for j, (column, value) in enumerate(row.items()):
            label = "—" if pd.isna(value) else f"{value:.3f}"
            if counts is not None and pd.notna(value):
                label += f"\n(n={int(counts.loc[name, column])})"
            ax.text(j, i, label, ha="center", va="center", color="white" if value > 0.64 else INK, fontsize=9)
    ax.set_title(title, loc="left", pad=15, weight="bold", color=INK)
    note = "Mean ADTM from 0 to 1   ·   — undefined"
    ax.set_xlabel(note + ("   ·   n defined cases" if counts is not None else ""), labelpad=10, fontsize=9)
    return fig


def _runtime(folder: Path, regime: str) -> Figure:
    data = _read(folder / FILES["runtime"], [
        "reference", "method", "batch", "metric", "regime", "method_over_reference", "ci_low", "ci_high", "pairs",
    ])
    data = data[data.regime == regime].sort_values(["batch", "method"])
    metrics = ["generation_sec_per_1k", "pipeline_sec"]
    if data.reference.nunique() != 1 or not set(metrics) <= set(data.metric):
        raise ValueError(f"Expected paired decode and pipeline times with one reference for {regime}.")
    numbers = data[["method_over_reference", "ci_low", "ci_high"]].to_numpy()
    if not (np.isfinite(numbers) & (numbers > 0)).all() or (data.ci_low > data.ci_high).any():
        raise ValueError("Expected finite positive time ratios and ordered intervals.")
    frames = [data[data.metric == metric].set_index(["batch", "method"]) for metric in metrics]
    if frames[0].index.has_duplicates or not frames[0].index.equals(frames[1].index):
        raise ValueError("Expected one paired interval per method, batch and metric.")
    labels = [f"{NAMES.get(m, m)}   ·   B{b}   (n={int(row.pairs)})" for (b, m), row in frames[0].iterrows()]
    reference = data.reference.iloc[0]
    fig = Figure(figsize=(8.4, 1.85 + 0.44 * len(labels)), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True, sharex=True)
    for ax, frame, title in zip(axes, frames, ("Decode per 1,000 rows", "Full pipeline"), strict=True):
        ax.axvline(1, ls="--", lw=1.1, color="#72848F")
        for i, row in enumerate(frame.itertuples()):
            ax.plot([row.ci_low, row.ci_high], [i, i], color="#267D81", lw=2.3, solid_capstyle="round")
            ax.plot(row.method_over_reference, i, marker="o", color=INK, ms=6)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
        ax.set_title(title, color=INK, fontsize=11, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.margins(x=0.12, y=0.13)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=9)
    axes[0].invert_yaxis()
    name = "Equal regime weights" if regime == "equal_regime_macro" else regime.upper()
    fig.suptitle(f"{name}   ·   Time relative to {NAMES.get(reference, reference)}", color=INK, weight="bold")
    fig.supxlabel("Above 1× takes longer   ·   95% workload bootstrap intervals   ·   n matched pairs", fontsize=9)
    return fig


def plot(folder: Path, view: str, output: Path, regime: str = "equal_regime_macro") -> None:
    """Write vector and high-resolution views of a user's existing summary CSVs."""
    with rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK}):
        figure = _runtime(folder, regime) if view == "runtime" else _quality(folder, view)
        output.mkdir(parents=True, exist_ok=True)
        name = f"runtime-{regime}" if view == "runtime" else view
        for suffix in ("pdf", "png"):
            figure.savefig(output / f"{name}.{suffix}", dpi=300, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=FILES)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to the plots directory under the run.")
    parser.add_argument("--regime", choices=["cms", "rme", "srt", "equal_regime_macro"], help="Runtime panel only.")
    args = parser.parse_args()
    if args.regime and args.view != "runtime":
        parser.error("--regime requires the runtime view")
    output = args.output or args.run / "plots"
    try:
        plot(args.run, args.view, output, args.regime or "equal_regime_macro")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote PDF and PNG to {output}")


if __name__ == "__main__":
    main()
