"""Scalar-code schema used by the published real-data runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ScalarCodeSchema:
    columns: list[str]
    x_columns: list[str]
    categorical_values: dict[str, list[str]]
    fill_values: dict[str, Any]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> ScalarCodeSchema:
        columns = [str(c) for c in train.columns]
        x_columns = [f"X{i}" for i in range(len(columns))]
        categorical_values: dict[str, list[str]] = {}
        fill_values: dict[str, Any] = {}
        for col in columns:
            series = train[col]
            if pd.api.types.is_numeric_dtype(series):
                fill_values[col] = float(pd.to_numeric(series, errors="coerce").median())
            else:
                values = sorted(series.astype(str).fillna("__MISSING__").unique().tolist())
                categorical_values[col] = values if values else ["__MISSING__"]
                fill_values[col] = categorical_values[col][0]
        return cls(columns=columns, x_columns=x_columns, categorical_values=categorical_values, fill_values=fill_values)

    def encode(self, frame: pd.DataFrame, *, env: int = 0) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for idx, col in enumerate(self.columns):
            x_col = self.x_columns[idx]
            if col in self.categorical_values:
                values = self.categorical_values[col]
                code = {value: i for i, value in enumerate(values)}
                # Legacy encoding stringifies nulls before lookup. Strict evaluation
                # rejects them on the raw tables, even if "nan" is a valid label.
                out[x_col] = frame[col].astype(str).fillna("__MISSING__").map(code).fillna(0).astype(float)
            else:
                # Nullable integer columns cannot store a fractional training median.
                numbers = pd.to_numeric(frame[col], errors="coerce").astype(float)
                out[x_col] = numbers.fillna(float(self.fill_values[col]))
        out["E"] = int(env)
        return out.reset_index(drop=True)

    def decode(self, encoded: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=encoded.index)
        for idx, col in enumerate(self.columns):
            x_col = self.x_columns[idx]
            values = encoded[x_col] if x_col in encoded.columns else pd.Series(np.nan, index=encoded.index)
            if col in self.categorical_values:
                cats = self.categorical_values[col]
                codes = pd.to_numeric(values, errors="coerce").fillna(0).round().astype(int).clip(0, len(cats) - 1)
                out[col] = [cats[int(code)] for code in codes]
            else:
                out[col] = pd.to_numeric(values, errors="coerce").fillna(float(self.fill_values[col])).astype(float)
        return out[self.columns].reset_index(drop=True)
