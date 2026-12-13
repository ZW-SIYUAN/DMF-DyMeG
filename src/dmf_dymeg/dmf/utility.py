"""Task-aware reference utility from the executed RME evaluation."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

N_ESTIMATORS = 60
MAX_DEPTH = 7
MIN_SAMPLES_LEAF = 8
N_JOBS = 1
EPS = 1e-12


def _is_classification(series: pd.Series) -> bool:
    return (
        pd.api.types.is_bool_dtype(series)
        or not pd.api.types.is_numeric_dtype(series)
        or int(series.nunique(dropna=True)) <= 20
    )


def _feature_schema(frame: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], list[str]]:
    numeric = [
        col
        for col in feature_cols
        if pd.api.types.is_numeric_dtype(frame[col]) and not pd.api.types.is_bool_dtype(frame[col])
    ]
    categorical = [col for col in feature_cols if col not in numeric]
    return numeric, categorical


def _coerce_features(
    frame: pd.DataFrame,
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    out = frame[[*numeric_cols, *categorical_cols]].copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in categorical_cols:
        missing = out[col].isna()
        out[col] = out[col].astype(str)
        out.loc[missing, col] = np.nan
    return out


def _preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median"))]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )
    if not transformers:
        raise ValueError("No predictor columns")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _valid_target_rows(frame: pd.DataFrame, target: str, task: str) -> tuple[pd.DataFrame, pd.Series]:
    if task == "classification":
        mask = frame[target].notna()
        clean = frame.loc[mask].copy()
        target_values = clean[target].astype(str)
        return clean, target_values
    values = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    mask = values.notna()
    clean = frame.loc[mask].copy()
    return clean, values.loc[mask].astype(float)


def _fit_score(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    target: str,
    task: str,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int,
) -> tuple[float, int, int]:
    train_clean, y_train = _valid_target_rows(train_frame, target, task)
    test_clean, y_test = _valid_target_rows(test_frame, target, task)
    if len(train_clean) < 10 or len(test_clean) < 10:
        return math.nan, len(train_clean), len(test_clean)

    x_train = _coerce_features(
        train_clean[feature_cols],
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    x_test = _coerce_features(
        test_clean[feature_cols],
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    prep = _preprocessor(numeric_cols, categorical_cols)
    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            n_jobs=N_JOBS,
            random_state=int(seed),
        )
    else:
        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            n_jobs=N_JOBS,
            random_state=int(seed),
        )
    pipe = Pipeline([("pre", prep), ("model", model)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(x_train, y_train)
        prediction = pipe.predict(x_test)
    if task == "classification":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = float(balanced_accuracy_score(y_test, prediction))
    else:
        score = float(np.sqrt(mean_squared_error(y_test.to_numpy(dtype=float), prediction)))
    return score, len(train_clean), len(test_clean)

def mixed_type_utility(
    reference: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    environment: str,
    holdout: pd.DataFrame | None,
    seed: int,
) -> float:
    """Compare real- and synthetic-trained predictors on the same held-out rows."""
    columns = [name for name in reference if name != environment]
    utilities: list[float] = []
    for env_index, label in enumerate(sorted(pd.unique(reference[environment]))):
        ref = reference.loc[reference[environment] == label, columns].reset_index(drop=True)
        syn = synthetic.loc[synthetic[environment] == label, columns].reset_index(drop=True)
        if len(ref) < 20 or len(syn) < 20 or len(columns) < 2:
            continue
        split_seed = seed + env_index
        if holdout is None:
            real_train, real_test = train_test_split(ref, test_size=0.35, random_state=split_seed)
        else:
            real_train = ref
            real_test = holdout.loc[holdout[environment] == label, columns]
        for index, target in enumerate(columns):
            features = [name for name in columns if name != target]
            numeric, category = _feature_schema(ref, features)
            task = "classification" if _is_classification(ref[target]) else "regression"
            settings = {
                "target": target,
                "task": task,
                "feature_cols": features,
                "numeric_cols": numeric,
                "categorical_cols": category,
            }
            real_score, _, _ = _fit_score(real_train, real_test, seed=split_seed + index, **settings)
            syn_score, _, _ = _fit_score(syn, real_test, seed=split_seed + 1000 + index, **settings)
            if math.isfinite(real_score) and math.isfinite(syn_score):
                score = syn_score / (real_score + EPS) if task == "classification" else real_score / (syn_score + EPS)
                utilities.append(float(np.clip(score, 0.0, 2.0)))
    return float(np.mean(utilities)) if utilities else math.nan
