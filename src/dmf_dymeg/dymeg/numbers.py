"""Numeric text formatting and parsing used by the generation implementation."""

import re

import numpy as np

NUMERIC_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def format_value(value: float, *, precision: int = 4) -> str:
    value = float(value)
    if not np.isfinite(value):
        return "nan"
    text = f"{value:.{precision}f}".rstrip("0").rstrip(".")
    if text == "-0":
        return "0"
    return text


def extract_first_number(text: str) -> float | None:
    match = NUMERIC_RE.search(text)
    if match is None:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    if not np.isfinite(value):
        return None
    return value
