"""Run first-party adapters in user-installed baseline environments."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

CONDITIONING_MODES = frozenset({"pooled", "E_as_column", "per_env_separate", "native_conditional"})
SCRIPT_SUFFIXES = (".py", ".pyw", ".sh", ".ps1", ".bat", ".cmd", ".r", ".jl")
PAPER_ADAPTERS = {
    "official_great": "be_great/great.py", "official_paft": "baselines/be_great_pafted/be_great/great.py",
    "official_grade": "grade/grade.py", "tabddpm": "baselines/tabddpm/main_train.py",
    "tabsyn": "tabsyn/main.py", "tabdiff": "tabdiff/main.py", "tabddpm_env": "tab_ddpm/modules.py",
    "radialgan": "src/synthcity/plugins/domain_adaptation/plugin_radialgan.py",
}
_WORKER_LAUNCH = """
import importlib.util
from pathlib import Path
import runpy
import sys

package = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location(
    'dmf_dymeg', package / '__init__.py', submodule_search_locations=[str(package)]
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
runpy.run_module('dmf_dymeg.baselines.worker', run_name='__main__')
""".strip()


@dataclass(frozen=True)
class Runtime:
    command: tuple[str, ...]
    checkout: Path | None = None
    fd_checkout: Path | None = None
    builtin: bool = False

    def check(self, revision: str | None = None, *, adapter: str | None = None) -> str | None:
        if not shutil.which(self.command[0]):
            return "Configured executable was not found."
        if self.checkout is not None and not self.checkout.is_dir():
            return "Configured checkout does not exist."
        if adapter in PAPER_ADAPTERS:
            if not self.builtin:
                return "This adapter requires a runtime with a python entry."
            if self.checkout is None and adapter not in {"official_great", "radialgan"}:
                return "This adapter requires a checkout entry."
            if self.checkout is not None and not (self.checkout / PAPER_ADAPTERS[adapter]).is_file():
                return f"Checkout is missing {PAPER_ADAPTERS[adapter]}."
            if adapter in {"official_paft", "official_grade"}:
                source = self.fd_checkout or (self.checkout if adapter == "official_grade" else None)
                if source is None or not (source / "fd_extraction/hyfd/hyfd.py").is_file():
                    return "Configure a GraDe checkout as fd_checkout to supply HyFD."
        if revision is not None:
            if shutil.which("git") is None:
                return "Install Git to verify the upstream revision."
            if self.checkout is None or not (self.checkout / ".git").exists():
                return "The protocol revision requires a separate upstream Git checkout."
            actual = subprocess.run(
                ["git", "-C", str(self.checkout), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False,
            )
            if actual.returncode != 0 or actual.stdout.strip() != revision:
                return f"The checkout does not match the protocol revision {revision}."
            changes = subprocess.run(
                ["git", "-C", str(self.checkout), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True, text=True, check=False,
            )
            if changes.returncode or changes.stdout.strip():
                return "The pinned checkout must have a clean tracked tree."
        return None


def load_runtimes(path: str | Path | None) -> dict[str, Runtime]:
    if path is None:
        return {}
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Runtime file {config_path} not found. Copy examples/runtimes.example.yaml "
            "and set the interpreter and checkout paths for your installed baselines."
        )
    entries = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError("Expected a mapping of runtime names to options.")

    def resolve_local(value: str) -> str:
        item = Path(value).expanduser()
        if item.is_absolute():
            return str(item)
        if len(item.parts) > 1 or (config_path.parent / item).exists():
            return str((config_path.parent / item).resolve())
        return value

    runtimes = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Expected runtime options for {name!r}.")
        builtin = "python" in entry and name != "great_native"
        if "python" in entry and "command" in entry:
            raise ValueError(f"Runtime {name!r} needs one of python or command.")
        if "python" in entry and name == "great_native":
            worker = Path(__file__).with_name("great_native.py")
            command = [entry["python"], str(worker)]
        elif builtin:
            command = [entry["python"], "-c", _WORKER_LAUNCH, str(Path(__file__).resolve().parents[1])]
        else:
            command = entry.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
            raise ValueError(f"Runtime {name!r} requires a command argument list.")
        checkout = (config_path.parent / Path(entry["checkout"]).expanduser()).resolve() if "checkout" in entry else None
        fd_checkout = (
            (config_path.parent / Path(entry["fd_checkout"]).expanduser()).resolve() if "fd_checkout" in entry else None
        )
        args = list(command[1:])
        if not builtin:
            for i, arg in enumerate(args):
                if arg.lower().endswith(SCRIPT_SUFFIXES):
                    args[i] = resolve_local(arg)
        runtimes[name] = Runtime((resolve_local(command[0]), *args), checkout, fd_checkout, builtin)
    return runtimes


def generate_paper(
    runtime: Runtime, train: pd.DataFrame, *, adapter: str, mode: str, rows_per_env: int,
    seed: int, options: Mapping, work: Path, batches: list[int], regime: str,
    case_seed: int, timeout: float | None,
) -> tuple[dict[int, pd.DataFrame], dict]:
    train.to_csv(work / "train.csv", index=False)
    request = work / "request.json"
    fd_checkout = runtime.fd_checkout or (runtime.checkout if adapter == "official_grade" else None)
    request.write_text(
        json.dumps({
            "version": 2, "adapter": adapter, "mode": mode, "rows_per_env": rows_per_env,
            "checkout": str(runtime.checkout) if runtime.checkout else None,
            "fd_checkout": str(fd_checkout) if fd_checkout else None, "seed": seed, "options": dict(options),
            "batches": batches, "regime": regime, "case_seed": case_seed,
        }, allow_nan=False),
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with (work / "adapter.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [*runtime.command, str(request)], cwd=work, env=env,
            stdout=log, stderr=subprocess.STDOUT, check=False, timeout=timeout,
        )
    if result.returncode:
        raise RuntimeError(f"{adapter} exited with status {result.returncode}. See adapter.log.")
    return {
        batch: pd.read_csv(work / f"sample-{batch}.csv", float_precision="round_trip")
        for batch in batches or [0]
    }, json.loads((work / "adapter.json").read_text(encoding="utf-8"))


def generate_external(
    runtime: Runtime,
    train: pd.DataFrame,
    *,
    method: str,
    mode: str,
    rows_per_env: int,
    seed: int,
    options: Mapping,
    work: Path,
    timeout: float | None,
) -> pd.DataFrame:
    """Exchange a training table and generation request with one external adapter."""
    if mode not in CONDITIONING_MODES:
        raise ValueError(f"Unknown conditioning mode: {mode!r}")
    request = work / "request.json"
    source = work / "train.csv"
    target = work / "synthetic.csv"
    train.to_csv(source, index=False)
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "training": str(source),
                "synthetic": str(target),
                "method": method,
                "mode": mode,
                "environment": "E",
                "rows_per_env": rows_per_env,
                "seed": seed,
                "options": dict(options),
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if runtime.checkout is not None:
        import_paths = (str(runtime.checkout), str(runtime.checkout / "src"), env.get("PYTHONPATH", ""))
        env["PYTHONPATH"] = os.pathsep.join(item for item in import_paths if item)
    with (work / "adapter.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [*runtime.command, str(request)], cwd=work, env=env,
            stdout=log, stderr=subprocess.STDOUT, check=False, timeout=timeout,
        )
    if result.returncode != 0:
        raise RuntimeError(f"{method} exited with status {result.returncode}. See adapter.log.")
    if not target.is_file():
        raise RuntimeError(f"{method} did not write synthetic.csv.")
    labels = {name: str for name in train if not pd.api.types.is_numeric_dtype(train[name])}
    return pd.read_csv(target, dtype=labels, keep_default_na=False, na_values=[""], float_precision="round_trip")
