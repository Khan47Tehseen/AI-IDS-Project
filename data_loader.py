"""
Common loader for preprocessed IoT IDS datasets.

Usage:
    from data_loader import load_dataset, list_datasets

    data = load_dataset("cic", task="binary")
    X_train, y_train = data["X_train"], data["y_train"]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed"

# Frozen processed directories (do not re-run prep_*.py unless intentionally regenerating).
DATASETS = {
    "botiot": PROCESSED / "botiot",
    "cic": PROCESSED / "cic_iiot_2025",
    "nbaiot": PROCESSED / "nbaiot",
    "iot23": PROCESSED / "iot23",
}

# Recommended primary tasks for experiments (see PREPROCESSING_SUMMARY.txt).
DEFAULT_TASK = {
    "botiot": "multi4",
    "cic": "multi",
    "nbaiot": "family",
    "iot23": "multi",
}

# Label column used for each task name.
TASK_COLUMNS = {
    "binary": "y_binary",
    "multi": "y_multi",
    "multi4": "y_multi4",         # Bot-IoT only (DoS+DDoS merged)
    "family": "y_family",         # N-BaIoT only (benign / gafgyt / mirai)
    "sub": "y_sub",               # Bot-IoT subcategory
    "harmonized": "y_harmonized", # Cross-dataset coarse labels (all datasets)
}


def list_datasets() -> list[str]:
    return sorted(DATASETS)


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("y_")]


def _class_names(path: Path, task: str, label_encoder) -> list[str] | None:
    if task == "binary":
        return ["benign", "attack"]
    if task == "harmonized":
        p = path / "harmonized_classes.pkl"
        if p.exists():
            return list(joblib.load(p))
        shared = PROCESSED / "harmonized_label_scheme.pkl"
        if shared.exists():
            return list(joblib.load(shared)["classes"])
        return ["Benign", "DoS_DDoS", "Recon_Scan", "Botnet_Malware", "Other"]
    if task == "multi4":
        p = path / "classes4.pkl"
        return list(joblib.load(p)) if p.exists() else None
    if task == "family":
        p = path / "family_encoder.pkl"
        return list(joblib.load(p).classes_) if p.exists() else None
    if task == "sub":
        p = path / "sub_encoder.pkl"
        return list(joblib.load(p).classes_) if p.exists() else None
    if label_encoder is not None:
        return list(label_encoder.classes_)
    return None


def load_dataset(
    name: str,
    task: str | None = None,
    *,
    include_meta: bool = False,
    as_numpy: bool = True,
    train_version: str = "original",
) -> dict[str, Any]:
    """
    Load train/val/test splits for one frozen preprocessed dataset.

    Parameters
    ----------
    name : str
        One of: botiot, cic, nbaiot, iot23
    task : str or None
        binary | multi | multi4 | family | sub | harmonized
        If None, uses the recommended default for that dataset.
    include_meta : bool
        If True and meta_*.parquet exist, include them.
    as_numpy : bool
        If True, return X/y as numpy arrays; else pandas.
    train_version : str
        "original" -> train.parquet
        "n100k"    -> train_n100k.parquet (stratified train-only resample to 100k)

    Returns
    -------
    dict with keys:
        X_train, y_train, X_val, y_val, X_test, y_test,
        features, class_names, task, dataset, path,
        scaler, label_encoder, feature_info, train_version
        (+ meta_train/val/test if include_meta)
    """
    key = name.strip().lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list_datasets()}")

    path = DATASETS[key]
    train_version = train_version.strip().lower()
    train_file = {
        "original": "train.parquet",
        "n100k": "train_n100k.parquet",
    }.get(train_version)
    if train_file is None:
        raise ValueError("train_version must be 'original' or 'n100k'")

    for split_name, fname in (("train", train_file), ("val", "val.parquet"), ("test", "test.parquet")):
        f = path / fname
        if not f.exists():
            raise FileNotFoundError(f"Missing {f}")

    task = (task or DEFAULT_TASK[key]).strip().lower()
    if task not in TASK_COLUMNS:
        raise ValueError(f"Unknown task '{task}'. Choose from: {sorted(TASK_COLUMNS)}")

    y_col = TASK_COLUMNS[task]
    train = pd.read_parquet(path / train_file)
    val = pd.read_parquet(path / "val.parquet")
    test = pd.read_parquet(path / "test.parquet")

    if y_col not in train.columns:
        raise ValueError(
            f"Dataset '{key}' has no column '{y_col}' for task '{task}'. "
            f"Available label cols: {[c for c in train.columns if c.startswith('y_')]}"
        )

    features = _feature_columns(train)
    scaler = joblib.load(path / "scaler.pkl") if (path / "scaler.pkl").exists() else None
    label_encoder = (
        joblib.load(path / "label_encoder.pkl")
        if (path / "label_encoder.pkl").exists()
        else None
    )
    feature_info = (
        joblib.load(path / "feature_info.pkl")
        if (path / "feature_info.pkl").exists()
        else None
    )

    def pack(df: pd.DataFrame):
        X = df[features]
        y = df[y_col]
        if as_numpy:
            return X.to_numpy(dtype=np.float32), y.to_numpy()
        return X, y

    X_train, y_train = pack(train)
    X_val, y_val = pack(val)
    X_test, y_test = pack(test)

    out: dict[str, Any] = {
        "dataset": key,
        "path": path,
        "task": task,
        "y_column": y_col,
        "train_version": train_version,
        "features": features,
        "n_features": len(features),
        "class_names": _class_names(path, task, label_encoder),
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_info": feature_info,
    }

    if include_meta:
        meta_train_name = (
            "meta_train_n100k.parquet" if train_version == "n100k" else "meta_train.parquet"
        )
        meta_map = {
            "train": meta_train_name,
            "val": "meta_val.parquet",
            "test": "meta_test.parquet",
        }
        for split, fname in meta_map.items():
            mp = path / fname
            out[f"meta_{split}"] = pd.read_parquet(mp) if mp.exists() else None

    return out


def summarize_dataset(name: str, task: str | None = None) -> str:
    """Return a short text summary of shapes and class counts."""
    data = load_dataset(name, task=task, as_numpy=True)
    lines = [
        f"dataset={data['dataset']}  task={data['task']}  features={data['n_features']}",
        f"shapes: train={data['X_train'].shape}  val={data['X_val'].shape}  test={data['X_test'].shape}",
    ]
    names = data["class_names"]
    for split in ("train", "val", "test"):
        y = data[f"y_{split}"]
        vals, counts = np.unique(y, return_counts=True)
        parts = []
        for v, c in zip(vals, counts):
            label = names[int(v)] if names is not None and int(v) < len(names) else str(v)
            parts.append(f"{label}:{c}")
        lines.append(f"{split} classes: " + ", ".join(parts))
    return "\n".join(lines)


if __name__ == "__main__":
    for ds in list_datasets():
        print("=" * 60)
        print(summarize_dataset(ds))
        print("-" * 40)
        print(summarize_dataset(ds, task="harmonized"))
