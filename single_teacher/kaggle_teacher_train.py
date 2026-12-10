"""
Kaggle teacher training — all 4 datasets × 3 models.

Models
  mobilenet  MobileNet1D
  cnn1d      1D CNN
  mrmlp      Multi-Resolution MLP (MR MLP)

Datasets: botiot, cic, iot23, nbaiot.
After training, the script picks the best teacher per dataset by test macro-F1
(tie-break: higher test accuracy, then fewer parameters) and saves
best_teacher_per_dataset.csv. That file is the teacher to use for students.

Every saved model also records:
  false_alarm_rate          benign samples predicted as an attack / all benign samples
  params                    trainable parameter count
  model_size_mb             size of teacher.pt on disk
  inference_ms_per_sample   average forward-pass time per sample

How to run
----------
1. New Kaggle notebook. Accelerator = GPU T4.
2. Add the four preprocessed dataset folders as inputs (see the docstring
   section "Kaggle inputs" below). No teacher checkpoints are required.
3. Paste this file into one cell, or upload it and run:
     !python kaggle_teacher_train.py
4. Download /kaggle/working/teacher_results/.

To train a subset in one session, edit RUN_DATASETS.

Kaggle inputs
-------------
Upload each processed folder so this exact name exists somewhere under
/kaggle/input and contains train_n100k.parquet:

  botiot/            train_n100k.parquet, val.parquet, test.parquet, classes4.pkl
  cic_iiot_2025/     train_n100k.parquet, val.parquet, test.parquet, label_encoder.pkl
  nbaiot/            train_n100k.parquet, val.parquet, test.parquet, family_encoder.pkl
  iot23/             train_n100k.parquet, val.parquet, test.parquet, label_encoder.pkl

These are the folders already produced under processed/ in the project.
"""

# ============================================================
# CELL 1 — Imports & config
# ============================================================
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

ON_KAGGLE = Path("/kaggle/working").exists()
OUT = Path("/kaggle/working/teacher_results") if ON_KAGGLE else Path("teacher_results")
if ON_KAGGLE:
    OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = 15
BATCH = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4

# All four datasets. Narrow this list to split a session.
RUN_DATASETS = ["botiot", "cic", "iot23", "nbaiot"]
MODELS = ["mobilenet", "cnn1d", "mrmlp"]


def find_dataset_dir(folder_name: str) -> str:
    """Find .../<folder_name> under /kaggle/input."""
    root = Path("/kaggle/input")
    if not root.exists():
        raise FileNotFoundError(
            "/kaggle/input was not found. Add the preprocessed dataset folders with Add Input."
        )
    hits = [
        p for p in root.rglob(folder_name)
        if p.is_dir() and (p / "train_n100k.parquet").exists()
    ]
    if not hits:
        raise FileNotFoundError(
            f"Could not find '{folder_name}/train_n100k.parquet' under /kaggle/input."
        )
    hits = sorted(hits, key=lambda p: (len(p.parts), str(p)))
    return str(hits[0])


# ============================================================
# CELL 2 — Data
# ============================================================
DATASETS = {
    "botiot": {
        "folder": "botiot",
        "y_col": "y_multi4",
        "class_file": "classes4.pkl",
    },
    "cic": {
        "folder": "cic_iiot_2025",
        "y_col": "y_multi",
        "class_file": None,
    },
    "nbaiot": {
        "folder": "nbaiot",
        "y_col": "y_family",
        "class_file": "family_encoder.pkl",
    },
    "iot23": {
        "folder": "iot23",
        "y_col": "y_multi",
        "class_file": None,
    },
}


def feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if not str(c).startswith("y_")]


def load_split(ds_key: str):
    cfg = DATASETS[ds_key]
    d = Path(find_dataset_dir(cfg["folder"]))
    print("Using data dir:", d)
    train = pd.read_parquet(d / "train_n100k.parquet")
    val = pd.read_parquet(d / "val.parquet")
    test = pd.read_parquet(d / "test.parquet")
    feats = feature_cols(train)
    y_col = cfg["y_col"]

    if cfg["class_file"] and (d / cfg["class_file"]).exists():
        obj = joblib.load(d / cfg["class_file"])
        class_names = list(obj.classes_) if hasattr(obj, "classes_") else list(obj)
    else:
        le = joblib.load(d / "label_encoder.pkl")
        class_names = list(le.classes_)

    def xy(df):
        X = df[feats].to_numpy(np.float32)
        y = df[y_col].to_numpy(np.int64)
        return X, y

    Xtr, ytr = xy(train)
    Xva, yva = xy(val)
    Xte, yte = xy(test)
    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xva": Xva, "yva": yva,
        "Xte": Xte, "yte": yte,
        "feats": feats,
        "class_names": [str(c) for c in class_names],
        "n_features": len(feats),
        "n_classes": len(class_names),
    }


class TabSeqDataset(Dataset):
    """Tabular feature vector as a 1-channel sequence of length n_features."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i].unsqueeze(0), self.y[i]


def make_loaders(data, batch=BATCH):
    tr = DataLoader(
        TabSeqDataset(data["Xtr"], data["ytr"]),
        batch_size=batch, shuffle=True, num_workers=2, pin_memory=True,
    )
    va = DataLoader(
        TabSeqDataset(data["Xva"], data["yva"]),
        batch_size=batch, shuffle=False, num_workers=2, pin_memory=True,
    )
    te = DataLoader(
        TabSeqDataset(data["Xte"], data["yte"]),
        batch_size=batch, shuffle=False, num_workers=2, pin_memory=True,
    )
    return tr, va, te


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


# ============================================================
# CELL 3 — Models: MobileNet1D, CNN1D, MR MLP
# ============================================================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, stride=stride, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class MobileNet1D(nn.Module):
    """Lightweight MobileNet-style 1D teacher for tabular sequences."""

    def __init__(self, n_classes, in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableConv1d(32, 64),
            DepthwiseSeparableConv1d(64, 64),
            DepthwiseSeparableConv1d(64, 128, stride=2, padding=1),
            DepthwiseSeparableConv1d(128, 128),
            DepthwiseSeparableConv1d(128, 256, stride=2, padding=1),
            DepthwiseSeparableConv1d(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class CNN1D(nn.Module):
    """Standard 1D CNN teacher."""

    def __init__(self, n_classes, in_ch=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.net(x).squeeze(-1)
        return self.fc(x)


class ResolutionMLP(nn.Module):
    """One MLP branch over a single pooled view of the feature vector."""

    def __init__(self, in_len, hidden, out_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class MRMLP(nn.Module):
    """
    Multi-Resolution MLP (MR MLP).

    The feature vector is treated as a 1D sequence. Three MLP branches read it
    at full length, half length, and quarter length. The coarser branches use
    adaptive average pooling. A fusion MLP classifies the concatenated
    branch embeddings.
    """

    def __init__(self, n_classes, n_features):
        super().__init__()
        if n_features < 4:
            raise ValueError(f"MRMLP needs at least 4 features, got {n_features}")
        full = int(n_features)
        half = max(4, full // 2)
        quarter = max(4, full // 4)
        self.pool_half = nn.AdaptiveAvgPool1d(half)
        self.pool_quarter = nn.AdaptiveAvgPool1d(quarter)
        self.b_full = ResolutionMLP(full, 256, 128, dropout=0.1)
        self.b_half = ResolutionMLP(half, 256, 128, dropout=0.1)
        self.b_quarter = ResolutionMLP(quarter, 128, 128, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        # x: (B, 1, F)
        full = x.squeeze(1)
        half = self.pool_half(x).squeeze(1)
        quarter = self.pool_quarter(x).squeeze(1)
        z = torch.cat(
            [self.b_full(full), self.b_half(half), self.b_quarter(quarter)],
            dim=1,
        )
        return self.head(z)


def build_model(name: str, n_classes: int, n_features: int) -> nn.Module:
    name = name.lower()
    if name == "mobilenet":
        return MobileNet1D(n_classes)
    if name == "cnn1d":
        return CNN1D(n_classes)
    if name == "mrmlp":
        return MRMLP(n_classes, n_features)
    raise ValueError(name)


# ============================================================
# CELL 4 — Train / eval
# ============================================================
BENIGN_NAMES = {"benign", "normal"}


def benign_index(class_names):
    """Index of the benign class. Bot-IoT uses Normal; the others use Benign."""
    for i, name in enumerate(class_names):
        if str(name).strip().lower() in BENIGN_NAMES:
            return i
    raise ValueError(f"No benign/normal class found in {list(class_names)}")


def false_alarm_rate(y_true, y_pred, class_names):
    """Fraction of truly benign samples predicted as any attack."""
    idx = benign_index(class_names)
    benign = np.asarray(y_true) == idx
    support = int(benign.sum())
    if support == 0:
        return 0.0, 0, 0
    alarms = int((benign & (np.asarray(y_pred) != idx)).sum())
    return alarms / support, alarms, support


@torch.no_grad()
def evaluate(model, loader, class_names):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        logits = model(xb)
        pred = logits.argmax(1).cpu().numpy()
        ys.append(yb.numpy())
        ps.append(pred)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    far, alarms, benign_support = false_alarm_rate(y_true, y_pred, class_names)
    return {
        "accuracy": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "false_alarm_rate": float(far),
        "false_alarms": alarms,
        "benign_support": benign_support,
        "confusion_matrix": cm.tolist(),
    }


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one(model_name, ds_key, data, epochs=EPOCHS):
    tr, va, te = make_loaders(data)
    model = build_model(model_name, data["n_classes"], data["n_features"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w = class_weights(data["ytr"], data["n_classes"]).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)

    best_f1, best_state = -1.0, None
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in tr:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
        sched.step()

        va_m = evaluate(model, va, data["class_names"])
        row = {
            "epoch": ep,
            "train_acc": correct / max(total, 1),
            "train_loss": loss_sum / max(total, 1),
            "val_acc": va_m["accuracy"],
            "val_f1_macro": va_m["f1_macro"],
            "val_false_alarm_rate": va_m["false_alarm_rate"],
        }
        history.append(row)
        print(
            f"[{ds_key}|{model_name}] ep {ep:02d}/{epochs}  "
            f"train_acc={row['train_acc']:.4f}  val_acc={row['val_acc']:.4f}  "
            f"val_f1={row['val_f1_macro']:.4f}  val_far={row['val_false_alarm_rate']:.4f}",
            flush=True,
        )
        if va_m["f1_macro"] > best_f1:
            best_f1 = va_m["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(DEVICE)
    va_best = evaluate(model, va, data["class_names"])
    te_m = evaluate(model, te, data["class_names"])
    train_sec = time.time() - t0

    model.eval()
    n_time = min(512, len(data["Xte"]))
    xb0 = torch.from_numpy(data["Xte"][:n_time]).float().unsqueeze(1).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    with torch.no_grad():
        for _ in range(20):
            _ = model(xb0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_ms = ((time.time() - t1) / 20 / xb0.size(0)) * 1000.0

    save_dir = OUT / ds_key / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_name": model_name,
        "dataset": ds_key,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "class_names": data["class_names"],
        "state_dict": best_state,
        "val_f1_macro": best_f1,
        "val_metrics": va_best,
        "test_metrics": te_m,
    }
    ckpt_path = save_dir / "teacher.pt"
    torch.save(ckpt, ckpt_path)
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)

    n_params = count_params(model)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)
    result = {
        "dataset": ds_key,
        "model": model_name,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "params": n_params,
        "model_size_mb": model_size_mb,
        "inference_ms_per_sample": round(inference_ms, 5),
        "train_seconds": round(train_sec, 2),
        "val_f1_macro_best": round(va_best["f1_macro"], 4),
        "val_false_alarm_rate": round(va_best["false_alarm_rate"], 6),
        "test_accuracy": round(te_m["accuracy"], 4),
        "test_precision_macro": round(te_m["precision_macro"], 4),
        "test_recall_macro": round(te_m["recall_macro"], 4),
        "test_f1_macro": round(te_m["f1_macro"], 4),
        "test_false_alarm_rate": round(te_m["false_alarm_rate"], 6),
        "test_false_alarms": te_m["false_alarms"],
        "test_benign_support": te_m["benign_support"],
        "ckpt": str(ckpt_path),
    }
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"SAVED {result['ckpt']}  "
        f"test_f1={result['test_f1_macro']:.4f}  "
        f"far={result['test_false_alarm_rate']:.4f}  "
        f"params={result['params']}  "
        f"size_mb={result['model_size_mb']}  "
        f"inference_ms={result['inference_ms_per_sample']}",
        flush=True,
    )
    return result


def select_best(summary: pd.DataFrame) -> pd.DataFrame:
    """Best row per dataset: higher test macro-F1, then accuracy, then fewer params."""
    rows = []
    for ds_key, sub in summary.groupby("dataset", sort=False):
        sub = sub.sort_values(
            ["test_f1_macro", "test_accuracy", "params"],
            ascending=[False, False, True],
        )
        rows.append(sub.iloc[0])
    return pd.DataFrame(rows)


# ============================================================
# CELL 5 — Run 4 datasets × 3 models, then pick the best teacher
# ============================================================
def main():
    if not ON_KAGGLE:
        raise SystemExit(
            "Run this script on Kaggle. /kaggle/working was not found. "
            "Add the four dataset inputs, set Accelerator to GPU T4, and run there."
        )
    unknown = [d for d in RUN_DATASETS if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    all_results = []
    for ds_key in RUN_DATASETS:
        print("\n" + "=" * 70, flush=True)
        print("Loading", ds_key, flush=True)
        data = load_split(ds_key)
        print(
            f"{ds_key}: features={data['n_features']} classes={data['n_classes']} "
            f"{data['class_names']} | train={len(data['ytr'])} val={len(data['yva'])} test={len(data['yte'])}",
            flush=True,
        )
        for model_name in MODELS:
            print("\n--- Training", model_name, "on", ds_key, "---", flush=True)
            all_results.append(train_one(model_name, ds_key, data, epochs=EPOCHS))

    summary = pd.DataFrame(all_results)
    summary_path = OUT / "teacher_comparison_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n" + "=" * 70, flush=True)
    print("FINAL TEACHER COMPARISON", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("Saved:", summary_path, flush=True)

    best = select_best(summary)
    best_path = OUT / "best_teacher_per_dataset.csv"
    best.to_csv(best_path, index=False)
    print("\nBest teacher per dataset (test macro-F1, then accuracy, then fewer params):", flush=True)
    print(
        best[[
            "dataset", "model", "test_accuracy", "test_f1_macro", "test_false_alarm_rate",
            "params", "model_size_mb", "inference_ms_per_sample",
        ]].to_string(index=False),
        flush=True,
    )
    print("Saved:", best_path, flush=True)
    print("Use these checkpoints as the teachers for the student models.", flush=True)


if __name__ == "__main__":
    main()
