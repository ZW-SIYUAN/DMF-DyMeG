"""Track the executable inputs that must agree when reusing generation units."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from dmf_dymeg.baselines.external import SCRIPT_SUFFIXES

PACKAGE = Path(__file__).resolve().parents[1]


def implementation() -> dict:
    """Hash the imported package, including editable changes without a version bump."""
    try:
        version = importlib.metadata.version("dmf-dymeg")
    except importlib.metadata.PackageNotFoundError:
        version = "source"
    digest = hashlib.sha256()
    files = sorted([*PACKAGE.rglob("*.py"), PACKAGE / "data/datasets.yaml"])
    for path in files:
        name = path.relative_to(PACKAGE).as_posix()
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(content).digest())
    return {
        "version": version, "source_sha256": digest.hexdigest(),
        "python": ".".join(map(str, sys.version_info[:3])),
        "libraries": {m.__name__: m.__version__ for m in (np, pd, scipy, sklearn)},
    }


def command_files(command: tuple[str, ...]) -> dict[str, str]:
    """Track local executables and script arguments, excluding transient job inputs."""
    hashes = {}
    for i, arg in enumerate(command):
        path = Path(shutil.which(arg) or arg) if i == 0 else Path(arg)
        if not path.is_absolute():
            continue
        if i and path.suffix.lower() not in SCRIPT_SUFFIXES:
            continue
        if path.is_file():
            hashes[str(path)] = file_digest(path)
    return hashes


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_implementation(saved: dict, current: dict, path: Path) -> None:
    """Never mix unversioned or stale units into a new comparison."""
    previous = saved.get("implementation")
    if previous != current:
        reason = "missing implementation metadata" if not previous else "a different implementation or environment"
        raise ValueError(f"{path} has {reason}. Use a new --output directory and keep the old results for inspection.")


def check_scripts(identity: dict, path: Path, checked: set[tuple[str, str]]) -> None:
    """Also check external methods omitted from this invocation but included in its report."""
    runtime = identity.get("runtime") or {}
    for name, expected in runtime.get("command_files", {}).items():
        if (name, expected) in checked:
            continue
        source = Path(name)
        if not source.is_file() or file_digest(source) != expected:
            raise ValueError(f"External command file changed or missing for {path}: {name}. Use a new --output.")
        checked.add((name, expected))


def check_existing(output: Path, current: dict) -> None:
    """Check the whole directory before writing any units, including unselected methods."""
    checked: set[tuple[str, str]] = set()
    for previous in output.glob("*/*/metrics.json"):
        saved = json.loads(previous.read_bytes()).get("identity", {})
        check_implementation(saved, current, previous)
        check_scripts(saved, previous, checked)
