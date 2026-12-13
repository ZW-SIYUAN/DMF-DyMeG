"""Fit and apply the scalar-code feature schema and a stable environment map."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .schema import ScalarCodeSchema


@dataclass
class TableSchema:
    """Map raw feature names and environment labels to the paper's numeric schema."""

    column_order: list[str]
    environment: str
    labels: list[str | int | float | bool]
    scalar: ScalarCodeSchema

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        *,
        environment: str = "E",
        reference_environment: str | int | None = None,
    ) -> TableSchema:
        """Learn scalar codes on training rows and assign the reference environment ID zero."""
        if train.empty or environment not in train:
            raise ValueError("Training data must contain rows and an environment column.")
        if not train.columns.is_unique or not all(isinstance(name, str) for name in train):
            raise ValueError("Column names must be unique strings.")
        features = train.drop(columns=[environment])
        if features.shape[1] == 0:
            raise ValueError("At least one feature column is required.")
        env = train[environment]
        if env.isna().any():
            raise ValueError("Environment labels must be present on every row.")
        try:
            labels = sorted(pd.unique(env).tolist())
        except TypeError as exc:
            raise ValueError("Use one comparable type for environment labels.") from exc
        if not all(isinstance(value, str | int | float | bool) for value in labels):
            raise ValueError("Environment labels must be strings or numbers.")
        if any(isinstance(value, float) and not np.isfinite(value) for value in labels):
            raise ValueError("Numeric environment labels must be finite.")
        if reference_environment is not None:
            if reference_environment not in labels:
                raise ValueError("The reference environment is absent from training data.")
            labels.remove(reference_environment)
            labels.insert(0, reference_environment)
        return cls(list(train.columns), environment, labels, ScalarCodeSchema.fit(features))

    def encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted scalar coding and environment map in training column order."""
        if not frame.columns.is_unique or set(frame.columns) != set(self.column_order):
            raise ValueError(f"Expected table columns {self.column_order}.")
        env = frame[self.environment].map({value: idx for idx, value in enumerate(self.labels)})
        if env.isna().any():
            raise ValueError("An environment label is missing or absent from the training schema.")
        encoded = self.scalar.encode(frame[self.scalar.columns])
        encoded["E"] = env.to_numpy(dtype=int)
        if not np.isfinite(encoded.to_numpy(dtype=float)).all():
            raise ValueError("Numeric features must be finite after training-set imputation.")
        return encoded

    def decode(self, encoded: pd.DataFrame) -> pd.DataFrame:
        """Restore raw feature and environment labels from a numeric generated table."""
        decoded = self.scalar.decode(encoded)
        decoded[self.environment] = [self.labels[int(code)] for code in encoded["E"]]
        return decoded[self.column_order]

    def to_dict(self) -> dict:
        """Export the mapping, including the fitted categories and numeric fill values."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TableSchema:
        """Restore a mapping exported by to_dict without refitting it."""
        return cls(
            column_order=data["column_order"],
            environment=data["environment"],
            labels=data["labels"],
            scalar=ScalarCodeSchema(**data["scalar"]),
        )
