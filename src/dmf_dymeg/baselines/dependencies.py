"""Run HyFD and transform its output into PAFT order and GraDe constraints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def orders(fds: list, columns: list[str]) -> tuple[list[str], list]:
    import networkx as nx

    dependencies = {column: [] for column in columns}
    grade = []
    for left, right in fds:
        lhs = [index for index in map(int, left) if 0 <= index < len(columns)]
        rhs = [index for index in map(int, right) if 0 <= index < len(columns)]
        key = tuple(columns[index] for index in lhs)
        dependencies[key[0] if len(key) == 1 else key] = [columns[index] for index in rhs]
        if lhs and rhs:
            grade.append([lhs, rhs])

    graph = nx.DiGraph()
    for left, right in dependencies.items():
        if isinstance(left, str):
            graph.add_edges_from((left, destination) for destination in right)
        else:
            graph.add_edges_from((destination, source) for destination in right for source in left)
    if nx.is_directed_acyclic_graph(graph):
        order = list(nx.topological_sort(graph))
    else:
        condensed = nx.condensation(graph, scc=list(nx.strongly_connected_components(graph)))
        order = [name for block in nx.topological_sort(condensed) for name in sorted(condensed.nodes[block]["members"])]
    return [*order, *(name for name in columns if name not in order)], grade


def discover(frame: pd.DataFrame, checkout: Path, work: Path, timeout: float) -> tuple[list[str], list, dict]:
    script = checkout / "fd_extraction" / "hyfd" / "hyfd.py"
    if not script.is_file():
        raise FileNotFoundError(f"HyFD source was not found at {script}.")
    for subdirectory in ("datasets", "json", "results"):
        (work / subdirectory).mkdir(parents=True)
    frame.to_csv(work / "datasets" / "case.csv", index=False)
    if sys.platform == "win32":
        # HyFD uses the Unix resource module for its memory log only.
        (work / "resource.py").write_text(
            "from types import SimpleNamespace\n"
            "RUSAGE_SELF = 0\n"
            "def getrusage(_):\n    return SimpleNamespace(ru_maxrss=0)\n", encoding="utf-8",
        )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(work), os.environ.get("PYTHONPATH", "")))}
    subprocess.run(
        [sys.executable, str(script), "datasets/case.csv", "-i", "-m", "-r"],
        cwd=work, env=env, check=True, timeout=timeout,
    )
    reports = list((work / "json").glob("*.json"))
    if len(reports) != 1:
        raise RuntimeError("HyFD completed without producing a single dependency report.")
    fds = json.loads(reports[0].read_text(encoding="utf-8"))
    order, grade = orders(fds, frame.columns.tolist())
    return order, grade, {
        "hyfd_status": "ok", "fd_pair_count": len(fds), "fd_rhs_count": sum(len(rhs) for _, rhs in fds),
    }
