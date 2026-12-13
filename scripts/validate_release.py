"""Scan the Git release candidates or one built wheel for private artifacts."""

from __future__ import annotations

import argparse
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT_METADATA = {
    ".gitattributes", ".gitignore", "CITATION.cff", "LICENSE", "README.md", "pyproject.toml",
    "CONTRIBUTING.md", "CHANGELOG.md",
}
ALLOWED_TOP = {
    *ROOT_METADATA, ".github", "docs",
    "constraints", "examples", "experiments", "paper", "scripts", "src", "tests",
}
TEXT_EXTENSIONS = {".py", ".md", ".toml", ".yml", ".yaml", ".cff", ".txt"}
BLOCKED_COMPONENTS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", "artifacts", "checkpoints",
    "official_reviews", "raw", "rebuttal", "results", "runs", "vendor", "weights",
}
PATTERNS = {
    "machine absolute path": re.compile(
        r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]|"
        r"(?<![a-z0-9])/(?:users|home|mnt/c/users)/[a-z0-9_.-]+(?:/|$))"
    ),
    "email address": re.compile(r"(?i)[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"),
    "credential pattern": re.compile(
        r"(?:gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
        r"sk-(?:proj-)?[A-Za-z0-9_-]{24,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----)"
    ),
}


def inspect(name: str, body: bytes, *, wheel: bool) -> list[str]:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        return ["unsafe path"]
    if not path.parts or any(part.lower() in BLOCKED_COMPONENTS for part in path.parts):
        return ["private or generated directory"]
    if wheel:
        if path.parts[0] != "dmf_dymeg" and not path.parts[0].endswith(".dist-info"):
            return ["unexpected wheel member"]
        if path.suffix in {".csv", ".npz", ".pt", ".safetensors", ".bin", ".pyc", ".zip"}:
            return ["generated artifact in wheel"]
    else:
        if path.parts[0] not in ALLOWED_TOP:
            return ["unexpected release path"]
        if path.parts[0] == "constraints" and path.suffix != ".txt":
            return ["unexpected constraint file type"]
        if path.parts[0] == "paper" and path.suffix.lower() in {".pdf", ".png"}:
            return []
        if name not in ROOT_METADATA and path.suffix not in TEXT_EXTENSIONS:
            return ["unexpected release file type"]
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return ["unexpected binary file"]
    if path.parts[0] == "constraints" and any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][A-Za-z0-9_.+-]*", line)
        for line in text.splitlines() if line.strip()
    ):
        return ["expected only exact package pins in constraints"]
    return [label for label, check in PATTERNS.items() if check.search(text)]


def scan_checkout(root: Path) -> list[tuple[str, str]]:
    tracked = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    ).decode("utf-8")
    findings = []
    for name in sorted(set(tracked.rstrip("\x00").split("\x00")) - {""}):
        file = root / name
        if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root):
            findings.append((name, "unavailable file or external link"))
        else:
            findings.extend((name, reason) for reason in inspect(name, file.read_bytes(), wheel=False))
    return findings


def scan_wheel(archive: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(archive) as bundle:
        return [
            (member.filename, reason)
            for member in bundle.infolist()
            if not member.is_dir()
            for reason in inspect(member.filename, bundle.read(member), wheel=True)
        ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    findings = scan_wheel(args.wheel) if args.wheel else scan_checkout(args.root.resolve())
    for path, reason in findings:
        print(f"{path}\t{reason}")
    if not findings:
        print("Release scan passed.")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
