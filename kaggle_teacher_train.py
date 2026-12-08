"""
Kaggle Teacher Training — Bot-IoT + CIC-IIoT-2025
Models: MobileNet1D, CNN1D, MRMLD (Multi-Resolution Multi-Level Detector)

Paste into Kaggle notebook cells as marked, OR run as a script.
Set Accelerator = GPU T4 before running.
"""

# ============================================================
# CELL 1 — Imports & config
# ============================================================
import os, time, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

OUT = Path("/kaggle/working/teacher_results")
OUT.mkdir(parents=True, exist_ok=True)

# training hyperparams (safe for free GPU)
EPOCHS = 15
BATCH = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4


def find_dataset_dir(folder_name: str) -> str:
    """Find .../<folder_name> under /kaggle/input (supports multiple uploaded datasets)."""
    root = Path("/kaggle/input")
    hits = [p for p in root.rglob(folder_name) if p.is_dir() and (p / "train_n100k.parquet").exists()]
    if not hits:
        raise FileNotFoundError(
            f"Could not find '{folder_name}/train_n100k.parquet' under /kaggle/input. "
            "Add the dataset in Add Input first."
        )
    return str(hits[0])


# ============================================================
# CELL 2 — Data helpers
# ============================================================
# Change RUN_DATASETS to choose which datasets to train this session.
# Options: "botiot", "cic", "nbaiot", "iot23"
RUN_DATASETS = ["nbaiot", "iot23"]  # currently training the remaining two

DATASETS = {
    "botiot": {
        "folder": "botiot",
        "y_col": "y_multi4",          # 4-class primary
        "class_file": "classes4.pkl",
    },
    "cic": {
        "folder": "cic_iiot_2025",
        "y_col": "y_multi",           # 8-class primary
        "class_file": None,           # from label_encoder.pkl
    },
    "nbaiot": {
        "folder": "nbaiot",
        "y_col": "y_family",          # 3-class family primary
        "class_file": "family_encoder.pkl",  # sklearn encoder .classes_
    },
    "iot23": {
        "folder": "iot23",
        "y_col": "y_multi",           # 6-class primary
        "class_file": None,           # from label_encoder.pkl
    },
}


def feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if not c.startswith("y_")]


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
        "class_names": class_names,
        "n_features": len(feats),
        "n_classes": len(class_names),
    }


class TabSeqDataset(Dataset):
    """Treat tabular feature vector as a 1D sequence of length n_features."""
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)          # (N, F)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        # (1, F) channel-first for Conv1d
        return self.X[i].unsqueeze(0), self.y[i]


def make_loaders(data, batch=BATCH):
    tr = DataLoader(TabSeqDataset(data["Xtr"], data["ytr"]), batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    va = DataLoader(TabSeqDataset(data["Xva"], data["yva"]), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    te = DataLoader(TabSeqDataset(data["Xte"], data["yte"]), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    return tr, va, te


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


# ============================================================
# CELL 3 — Models: MobileNet1D, CNN1D, MRMLD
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


class ResBranch(nn.Module):
    """One resolution branch for MRMLD."""
    def __init__(self, in_ch, mid_ch, kernel):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, mid_ch, kernel, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(mid_ch)
        self.conv2 = nn.Conv1d(mid_ch, mid_ch, kernel, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(mid_ch)
        self.proj = nn.Conv1d(in_ch, mid_ch, 1, bias=False) if in_ch != mid_ch else nn.Identity()

    def forward(self, x):
        r = self.proj(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + r, inplace=True)


class MRMLD(nn.Module):
    """
    Multi-Resolution Multi-Level Detector (MRMLD).
    Parallel multi-scale 1D residual branches + late fusion.
    Stronger teacher candidate for knowledge distillation.
    """
    def __init__(self, n_classes, in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        # multi-resolution branches (different receptive fields)
        self.b3 = nn.Sequential(ResBranch(64, 64, 3), ResBranch(64, 96, 3))
        self.b5 = nn.Sequential(ResBranch(64, 64, 5), ResBranch(64, 96, 5))
        self.b7 = nn.Sequential(ResBranch(64, 64, 7), ResBranch(64, 96, 7))
        # multi-level fusion
        self.fuse = nn.Sequential(
            nn.Conv1d(96 * 3, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        x = self.fuse(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)


def build_model(name: str, n_classes: int) -> nn.Module:
    name = name.lower()
    if name == "mobilenet":
        return MobileNet1D(n_classes)
    if name == "cnn1d":
        return CNN1D(n_classes)
    if name == "mrmld":
        return MRMLD(n_classes)
    raise ValueError(name)


# ============================================================
# CELL 4 — Train / eval
# ============================================================
@torch.no_grad()
def evaluate(model, loader):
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
    # binary-ish FPR if treating class 0 as benign when present is dataset-specific;
    # report macro metrics + confusion for panel later
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "confusion_matrix": cm.tolist(),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one(model_name, ds_key, data, epochs=EPOCHS):
    tr, va, te = make_loaders(data)
    model = build_model(model_name, data["n_classes"]).to(DEVICE)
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

        va_m = evaluate(model, va)
        row = {
            "epoch": ep,
            "train_acc": correct / total,
            "train_loss": loss_sum / total,
            "val_acc": va_m["accuracy"],
            "val_f1_macro": va_m["f1_macro"],
        }
        history.append(row)
        print(
            f"[{ds_key}|{model_name}] ep {ep:02d}/{epochs}  "
            f"train_acc={row['train_acc']:.4f}  val_acc={row['val_acc']:.4f}  val_f1={row['val_f1_macro']:.4f}"
        )
        if va_m["f1_macro"] > best_f1:
            best_f1 = va_m["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(DEVICE)
    te_m = evaluate(model, te)
    train_sec = time.time() - t0

    # inference latency (ms / sample), batch=1 approx using batch average
    model.eval()
    xb0 = torch.from_numpy(data["Xte"][:512]).float().unsqueeze(1).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    with torch.no_grad():
        for _ in range(20):
            _ = model(xb0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.time()
    latency_ms = ((t2 - t1) / 20 / xb0.size(0)) * 1000.0

    # save model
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
        "test_metrics": {k: te_m[k] for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "confusion_matrix"]},
    }
    torch.save(ckpt, save_dir / "teacher.pt")
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)

    result = {
        "dataset": ds_key,
        "model": model_name,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "params": count_params(model),
        "train_seconds": round(train_sec, 2),
        "latency_ms_per_sample": round(latency_ms, 5),
        "val_f1_macro_best": round(best_f1, 4),
        "test_accuracy": round(te_m["accuracy"], 4),
        "test_precision_macro": round(te_m["precision_macro"], 4),
        "test_recall_macro": round(te_m["recall_macro"], 4),
        "test_f1_macro": round(te_m["f1_macro"], 4),
        "ckpt": str(save_dir / "teacher.pt"),
    }
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print("SAVED", result["ckpt"])
    return result


# ============================================================
# CELL 5 — Run experiments (selected datasets × 3 models)
# ============================================================
MODELS = ["mobilenet", "cnn1d", "mrmld"]
DATA_KEYS = list(RUN_DATASETS)

all_results = []
for ds_key in DATA_KEYS:
    print("\n" + "=" * 70)
    print("Loading", ds_key)
    data = load_split(ds_key)
    print(
        f"{ds_key}: features={data['n_features']} classes={data['n_classes']} "
        f"{data['class_names']} | train={len(data['ytr'])} val={len(data['yva'])} test={len(data['yte'])}"
    )
    for m in MODELS:
        print("\n--- Training", m, "on", ds_key, "---")
        res = train_one(m, ds_key, data, epochs=EPOCHS)
        all_results.append(res)

summary = pd.DataFrame(all_results)
summary_path = OUT / "teacher_comparison_summary.csv"
summary.to_csv(summary_path, index=False)
print("\n" + "=" * 70)
print("FINAL TEACHER COMPARISON")
print(summary.to_string(index=False))
print("Saved:", summary_path)

# pick best teacher per dataset by test macro-F1
print("\nBest teacher per dataset (by test macro-F1):")
for ds_key in DATA_KEYS:
    sub = summary[summary["dataset"] == ds_key].sort_values("test_f1_macro", ascending=False)
    print(sub.iloc[0][["dataset", "model", "test_accuracy", "test_f1_macro", "params"]].to_dict())
