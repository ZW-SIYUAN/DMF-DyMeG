"""Reconstruct the paper's RME and SRT data splits or read local split CSVs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class RealData:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    target: str
    task: str
    holdout: pd.DataFrame | None = None


RME = {
    "Electricity-timeblock": ({"name": "electricity", "version": 1}, "class", "classification", 5),
    "BankMarketing-season": ({"data_id": 1461}, "Class", "classification", 4),
    "BikeSharing-season": ({"name": "Bike_Sharing_Demand", "version": 2}, "count", "regression", 4),
    "SpeedDating-waveblock": ({"name": "SpeedDating", "version": 1}, "match", "classification", 5),
    "Covertype-wilderness": ({"data_id": 1596}, "class", "classification", 4),
}
SRT = {
    "Adult": (179, "classification"), "BankMarketing": (1461, "classification"),
    "California": (None, "regression"), "Credit-g": (31, "classification"),
    "Elevators": (216, "regression"), "Phoneme": (1489, "classification"),
    "Vehicle": (54, "classification"),
}
SPEED_DATING = (
    "gender", "age", "age_o", "d_age", "race", "race_o", "samerace",
    "importance_same_race", "importance_same_religion", "pref_o_attractive",
    "pref_o_sincere", "pref_o_intelligence", "pref_o_funny", "pref_o_ambitious",
    "pref_o_shared_interests", "attractive", "sincere", "intelligence", "funny",
    "ambition", "sports", "dining", "museums", "art", "music", "shopping",
)
COVERTYPE = (
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
)
ELECTRICITY = ("day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "class")


def _train_fill(frames: tuple[pd.DataFrame, ...], target: str, task: str) -> tuple[pd.DataFrame, ...]:
    filled = [frame.replace("?", np.nan) for frame in frames]
    for name, values in frames[0].items():
        numeric = pd.api.types.is_numeric_dtype(values) or (name == target and task == "regression")
        if name == target and task == "classification":
            numeric = False
        if numeric:
            median = pd.to_numeric(filled[0][name], errors="coerce").median()
            for frame in filled:
                frame[name] = pd.to_numeric(frame[name], errors="coerce").fillna(
                    median if np.isfinite(median) else 0.0
                ).astype(float)
        else:
            for frame in filled:
                frame[name] = frame[name].astype(str).replace("nan", "__MISSING__").fillna("__MISSING__")
    return tuple(frame.reset_index(drop=True) for frame in filled)


def _stationary(
    frame: pd.DataFrame, task: str, caps: tuple[int, ...], seed: int, *, include_holdout: bool = False,
) -> RealData:
    def strata(rows: pd.DataFrame):
        return rows["target"].astype(str) if task == "classification" else None

    def limit(rows: pd.DataFrame, cap: int, offset: int) -> pd.DataFrame:
        if len(rows) <= cap:
            return rows
        try:
            return train_test_split(rows, train_size=cap, random_state=seed + offset, stratify=strata(rows))[0]
        except ValueError:
            return train_test_split(rows, train_size=cap, random_state=seed + offset)[0]

    pool, test = train_test_split(frame, test_size=0.1, random_state=seed, stratify=strata(frame))
    train, valid = train_test_split(pool, test_size=1 / 9, random_state=seed + 1, stratify=strata(pool))
    parts = [limit(part, cap, i) for i, (part, cap) in enumerate(zip((train, valid, test), caps, strict=True), 2)]
    if include_holdout:
        # Retain original indices until the equal-size control is disjoint from all three splits.
        unused = train.loc[~train.index.isin(parts[0].index)]
        if len(unused) < len(parts[0]):
            raise ValueError("Insufficient unused training rows for the equal-size SRT Holdout.")
        parts.append(limit(unused, len(parts[0]), 50_000))
    filled = _train_fill(tuple(parts), "target", task)
    return RealData(*filled[:3], "target", task, filled[3] if include_holdout else None)


def _electricity(frame: pd.DataFrame, caps: tuple[int, ...], seed: int) -> RealData:
    ordered = frame.sort_values(["date", "period"], kind="mergesort").reset_index(drop=True)
    ordered = ordered[list(ELECTRICITY)].copy()
    ordered.insert(0, "E", np.arange(len(ordered)) * 5 // len(ordered))
    ordered[list(ELECTRICITY[1:-1])] = ordered[list(ELECTRICITY[1:-1])].astype(float)
    ordered["day"] = ordered["day"].astype(str)
    ordered["class"] = ordered["class"].astype(str)
    splits = [[], [], []]
    for env, group in ordered.groupby("E", sort=True):
        cut1, cut2 = int(0.8 * len(group)), int(0.9 * len(group))
        parts = (group.iloc[:cut1], group.iloc[cut1:cut2], group.iloc[cut2:])
        for index, (part, cap) in enumerate(zip(parts, caps, strict=True)):
            if len(part) > cap:
                part = part.sample(cap, random_state=seed + index + 1 + 997 * int(env)).sort_index()
            splits[index].append(part)
    train, valid, test = (pd.concat(parts, ignore_index=True) for parts in splits)
    return RealData(train, valid, test, "class", "classification")


def _environment_table(name: str, frame: pd.DataFrame, target: str) -> pd.DataFrame:
    exclude = {target}
    if name == "BankMarketing-season":
        months = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
        env = frame["V11"].astype(str).str.lower().map({month: i // 3 for i, month in enumerate(months)})
        exclude.add("V11")
    elif name == "BikeSharing-season":
        seasons = ("spring", "summer", "fall", "winter")
        env = frame["season"].astype(str).str.lower().map({season: i for i, season in enumerate(seasons)})
        if env.isna().any():
            env = pd.to_numeric(frame["season"], errors="raise").astype(int) - 1
        exclude.update(("season", "month"))
    elif name == "SpeedDating-waveblock":
        wave = pd.to_numeric(frame["wave"], errors="raise")
        env = pd.cut(wave, [0, 4, 8, 12, 16, 10_000], labels=False, include_lowest=True)
        frame = frame[[*(col for col in SPEED_DATING if col in frame), target]]
    else:
        wilderness = [f"Wilderness_Area{i}" for i in range(1, 5)]
        soils = [f"Soil_Type{i}" for i in range(1, 41)]
        env = frame[wilderness].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy().argmax(axis=1)
        soil_codes = frame[soils].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy().argmax(axis=1)
        frame = frame[[*COVERTYPE, target]].assign(soil_type=[f"soil_{code + 1}" for code in soil_codes])
    columns = [col for col in frame if col not in exclude] + [target]
    output = frame[columns].rename(columns={target: "target"}).copy()
    output.insert(0, "E", np.asarray(env, dtype=float))
    if set(output["E"]) != set(range(RME[name][3])):
        raise ValueError(f"Unexpected environment labels in {name}.")
    output["E"] = output["E"].astype(int)
    return output.dropna(subset=["target"]).reset_index(drop=True)


def _balanced(frame: pd.DataFrame, task: str, caps: tuple[int, ...], seed: int) -> RealData:
    rng = np.random.default_rng(seed)
    splits = [[], [], []]
    total = sum(caps)
    for env, group in frame.groupby("E", sort=True):
        if len(group) < total:
            raise ValueError(f"Environment {env:g} has {len(group)} rows, fewer than the requested {total}.")
        chosen = rng.choice(group.index.to_numpy(), size=total, replace=False)
        rng.shuffle(chosen)
        for parts, indices in zip(splits, np.split(chosen, np.cumsum(caps)[:-1]), strict=True):
            parts.append(frame.loc[indices])
    filled = _train_fill(tuple(pd.concat(parts, ignore_index=True) for parts in splits), "target", task)
    train, valid, test = (
        part.sample(frac=1.0, random_state=seed + i).reset_index(drop=True)
        for i, part in enumerate(filled, start=101)
    )
    return RealData(train, valid, test, "target", task)


def split_directory(root: Path, regime: str, name: str, seed: int) -> Path:
    return root / "splits" / regime / name / str(seed)


def load_real(
    regime: str, name: str, seed: int, root: Path, options: dict, *, download: bool = False,
    include_holdout: bool = False,
) -> RealData:
    """Load shared splits. Download and preprocess upstream data only on request."""
    if regime not in {"rme", "srt"}:
        raise ValueError(f"Unknown real-data regime {regime!r}.")
    directory = split_directory(root, regime, name, seed)
    target = options.get("target", "class" if name == "Electricity-timeblock" else "target")
    task = options.get("task")
    if task is None:
        task = RME[name][2] if regime == "rme" else SRT[name][1]
    environments = options.get("n_envs", RME[name][3] if name in RME and regime == "rme" else 1)
    default_caps = {
        "SpeedDating-waveblock": (90, 40, 90),
        "Covertype-wilderness": (120, 60, 120),
    }.get(name, (180, 80, 180) if regime == "rme" else (320, 120, 240))
    caps = tuple(options.get("caps", default_caps))
    if task not in {"classification", "regression"} or len(caps) != 3 or min(caps) < 1:
        raise ValueError("A real case needs a valid task and three positive split caps.")
    paths = [directory / f"{part}.csv" for part in ("train", "valid", "test")]
    if any(path.exists() for path in paths):
        if include_holdout:
            paths.append(directory / "holdout.csv")
        categorical = {"day": str} if name == "Electricity-timeblock" else {}
        if name == "Adult":
            categorical.update({
                name: str for name in ("age", "capitalgain", "capitalloss", "hoursperweek")
            })
        if task == "classification":
            categorical[target] = str
        frames = [
            pd.read_csv(
                path, dtype={**categorical, **options.get("dtypes", {})},
                keep_default_na=False, float_precision="round_trip",
            )
            for path in paths
        ]
        data = RealData(*frames[:3], target, task, frames[3] if include_holdout else None)
    elif download:
        cache = root / "cache"
        if regime == "rme":
            spec, original_target, _, _ = RME[name]
            raw = fetch_openml(**spec, as_frame=True, parser="auto", data_home=str(cache)).frame
            data = (_electricity(raw, caps, seed) if name == "Electricity-timeblock" else
                    _balanced(_environment_table(name, raw, original_target), task, caps, seed))
        else:
            data_id, _ = SRT[name]
            if data_id is None:
                raw = fetch_california_housing(as_frame=True, data_home=str(cache))
            else:
                raw = fetch_openml(data_id=data_id, as_frame=True, parser="auto", data_home=str(cache))
            frame = raw.frame.rename(columns={raw.target_names[0]: "target"})
            data = _stationary(frame, task, caps, seed, include_holdout=include_holdout)
    else:
        raise FileNotFoundError(f"Missing splits in {directory}. Supply local CSVs or pass --download-data.")

    if data.holdout is not None and len(data.holdout) != len(data.train):
        raise ValueError(f"{name} needs one independent Holdout row per training row.")
    for part in (data.train, data.valid, data.test, data.holdout):
        if part is None:
            continue
        if part.empty or data.target not in part or not part.columns.equals(data.train.columns):
            raise ValueError(f"All splits for {name} must have rows and the same columns and target.")
        if regime == "rme":
            counts = part.groupby("E").size() if "E" in part else pd.Series(dtype=int)
            if set(counts.index) != set(range(environments)) or counts.nunique() != 1 or part["E"].isna().any():
                raise ValueError(f"{name} needs balanced splits covering environments 0 through {environments - 1}.")
        elif "E" in part:
            raise ValueError("SRT input must omit the environment column.")
    return data
