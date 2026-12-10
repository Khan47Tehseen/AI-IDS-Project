"""
Stratified train-only resampling to a common size N=100,000.

- Touches ONLY train rows (and matching meta_train if present)
- Does NOT modify val/test
- Does NOT overwrite original train.parquet
- Saves: train_n100k.parquet (+ meta_train_n100k.parquet when available)

Leakage safety: samples are drawn only from each dataset's existing train split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATASETS, DEFAULT_TASK, TASK_COLUMNS

N = 100_000
SEED = 42
OUT_NAME = "train_n100k.parquet"
META_OUT_NAME = "meta_train_n100k.parquet"
REPORT = Path(__file__).resolve().parent / "resample_train_n100k_report.txt"


def _target_counts(y: pd.Series, n: int) -> dict:
    """Allocate n samples across classes proportional to current train distribution."""
    vc = y.value_counts().sort_index()
    props = vc / vc.sum()
    raw = props * n
    counts = np.floor(raw).astype(int)
    # give remainder to classes with largest fractional parts
    rem = n - int(counts.sum())
    frac_order = np.argsort(-(raw - counts).to_numpy())
    keys = vc.index.to_numpy()
    for i in range(rem):
        counts.iloc[int(frac_order[i % len(counts)])] += 1
    # ensure every existing class gets at least 1 if n >= n_classes
    if n >= len(vc):
        for k in vc.index:
            if counts.loc[k] == 0:
                donor = counts.idxmax()
                if counts.loc[donor] > 1:
                    counts.loc[donor] -= 1
                    counts.loc[k] = 1
    assert int(counts.sum()) == n
    return {int(k) if np.issubdtype(type(k), np.integer) else k: int(v) for k, v in counts.items()}


def stratified_resample(df: pd.DataFrame, y_col: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = df[y_col]
    targets = _target_counts(y, n)
    parts = []
    for cls, need in targets.items():
        idx = df.index[y == cls].to_numpy()
        if len(idx) == 0:
            continue
        if need <= len(idx):
            chosen = rng.choice(idx, size=need, replace=False)
        else:
            # keep all once, then oversample with replacement
            extra = rng.choice(idx, size=need - len(idx), replace=True)
            chosen = np.concatenate([idx, extra])
        parts.append(df.loc[chosen])
    out = pd.concat(parts, axis=0)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert len(out) == n
    return out


def _class_table(df: pd.DataFrame, y_col: str) -> str:
    vc = df[y_col].value_counts().sort_index()
    return ", ".join(f"{k}:{v}" for k, v in vc.items())


def main() -> None:
    lines = [
        f"Train-only stratified resample to N={N}, seed={SEED}",
        "Original train.parquet left unchanged; val/test untouched.",
        "",
    ]
    print(lines[0])

    for name, path in DATASETS.items():
        task = DEFAULT_TASK[name]
        y_col = TASK_COLUMNS[task]
        train_path = path / "train.parquet"
        meta_path = path / "meta_train.parquet"
        df = pd.read_parquet(train_path)
        if y_col not in df.columns:
            raise ValueError(f"{name}: missing {y_col}")

        before = len(df)
        mode = "upsample" if before < N else ("downsample" if before > N else "keep")
        print(f"\n=== {name} ===")
        print(f"task={task} y_col={y_col} before={before} mode={mode}")

        if before == N:
            out = df.copy().reset_index(drop=True)
            source_idx = np.arange(len(df))
        else:
            # resample with index tracking for meta alignment
            df2 = df.copy()
            df2["__row_id"] = np.arange(len(df2))
            tmp = stratified_resample(df2, y_col, N, SEED + hash(name) % 1000)
            source_idx = tmp["__row_id"].to_numpy()
            out = tmp.drop(columns=["__row_id"]).reset_index(drop=True)

        out_path = path / OUT_NAME
        out.to_parquet(out_path, index=False)

        if meta_path.exists():
            meta = pd.read_parquet(meta_path)
            if len(meta) != before:
                raise ValueError(f"{name}: meta_train rows {len(meta)} != train {before}")
            meta_out = meta.iloc[source_idx].reset_index(drop=True)
            meta_out.to_parquet(path / META_OUT_NAME, index=False)
            print(f"saved meta -> {META_OUT_NAME}")

        lines.append(f"=== {name} ===")
        lines.append(f"task={task} | y_col={y_col} | mode={mode}")
        lines.append(f"train before: {before}")
        lines.append(f"train after : {len(out)}")
        lines.append(f"class before: {_class_table(df, y_col)}")
        lines.append(f"class after : {_class_table(out, y_col)}")
        lines.append(f"saved: {out_path}")
        lines.append("")
        print(f"after={len(out)}")
        print("class after:", _class_table(out, y_col))
        print("saved:", out_path)

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\nReport:", REPORT)
    print("DONE.")


if __name__ == "__main__":
    main()
