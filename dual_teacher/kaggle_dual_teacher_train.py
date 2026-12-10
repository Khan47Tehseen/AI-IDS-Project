"""
Kaggle dual-teacher training — 4 datasets × 3 teacher pairs.

A dual teacher is one pair of the experiment-1 teachers:

  mobilenet + cnn1d     MobileNet1D + 1D CNN
  mobilenet + mrmlp     MobileNet1D + MR-MLP
  cnn1d + mrmlp         1D CNN + MR-MLP

Each teacher is trained once per dataset, with the same recipe as
kaggle_teacher_train.py. The pair reuses those two checkpoints. Its
prediction is a weighted sum of the two logit vectors:

  fused = w * logits_a + (1 - w) * logits_b

w is chosen on the validation split only, from 0.0, 0.1, ..., 1.0, to
maximize validation macro-F1. The test set is scored once with that frozen
weight. w = 0 or w = 1 is allowed: it means the mix did not beat the
stronger teacher on validation.

The best pair for each dataset is the one with the highest test macro-F1
(tie-break: higher test accuracy, then fewer parameters).

How to run
----------
1. New Kaggle notebook. Accelerator = GPU T4.
2. Add the same four preprocessed dataset folders used for the single
   teachers. No teacher checkpoints are required.
3. Upload this file and run:
     !python kaggle_dual_teacher_train.py
4. Download /kaggle/working/dual_teacher_results/.
   best_dual_teacher_per_dataset.csv is the pair to use for the next stage.

To train a subset, edit RUN_DATASETS. Finished teachers and pairs are
skipped unless FORCE is set to True.

Kaggle inputs
-------------
The folder name must exist under /kaggle/input and contain train_n100k.parquet:

  botiot/            train_n100k.parquet, val.parquet, test.parquet, classes4.pkl
  cic_iiot_2025/     train_n100k.parquet, val.parquet, test.parquet, label_encoder.pkl
  nbaiot/            train_n100k.parquet, val.parquet, test.parquet, family_encoder.pkl
  iot23/             train_n100k.parquet, val.parquet, test.parquet, label_encoder.pkl
"""

import json
import random
import time
from itertools import combinations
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
OUT = Path("/kaggle/working/dual_teacher_results") if ON_KAGGLE else Path("dual_teacher_results")

EPOCHS = 15
BATCH = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4
FORCE = False

RUN_DATASETS = ["botiot", "cic", "iot23", "nbaiot"]
MODELS = ["mobilenet", "cnn1d", "mrmlp"]
PAIRS = list(combinations(MODELS, 2))
MIX_WEIGHTS = [i / 10 for i in range(11)]
MODEL_LABEL = {
    "mobilenet": "MobileNet1D",
    "cnn1d": "1D CNN",
    "mrmlp": "MR-MLP",
}


def pair_name(model_a: str, model_b: str) -> str:
    return f"{model_a}_{model_b}"


def find_dataset_dir(folder_name: str) -> str:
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


DATASETS = {
    "botiot": {"folder": "botiot", "y_col": "y_multi4", "class_file": "classes4.pkl"},
    "cic": {"folder": "cic_iiot_2025", "y_col": "y_multi", "class_file": None},
    "nbaiot": {"folder": "nbaiot", "y_col": "y_family", "class_file": "family_encoder.pkl"},
    "iot23": {"folder": "iot23", "y_col": "y_multi", "class_file": None},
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


BENIGN_NAMES = {"benign", "normal"}


def benign_index(class_names):
    for i, name in enumerate(class_names):
        if str(name).strip().lower() in BENIGN_NAMES:
            return i
    raise ValueError(f"No benign/normal class found in {list(class_names)}")


def false_alarm_rate(y_true, y_pred, class_names):
    idx = benign_index(class_names)
    benign = np.asarray(y_true) == idx
    support = int(benign.sum())
    if support == 0:
        return 0.0, 0, 0
    alarms = int((benign & (np.asarray(y_pred) != idx)).sum())
    return alarms / support, alarms, support


def score_predictions(y_true, y_pred, class_names):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    far, alarms, benign_support = false_alarm_rate(y_true, y_pred, class_names)
    cm = confusion_matrix(y_true, y_pred)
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


@torch.no_grad()
def evaluate(model, loader, class_names):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        pred = model(xb).argmax(1).cpu().numpy()
        ys.append(yb.numpy())
        ps.append(pred)
    return score_predictions(np.concatenate(ys), np.concatenate(ps), class_names)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_metrics(path: Path):
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if "test_f1_macro" not in payload:
        return None
    return payload


def train_one(model_name, ds_key, data, epochs=EPOCHS):
    save_dir = OUT / ds_key / model_name
    metrics_path = save_dir / "metrics.json"
    ckpt_path = save_dir / "teacher.pt"
    done = None if FORCE else read_metrics(metrics_path)
    if done is not None and ckpt_path.exists():
        print(f"SKIP teacher {ds_key}/{model_name}", flush=True)
        ckpt = load_checkpoint(ckpt_path)
        return done, ckpt["state_dict"]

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
    torch.save(ckpt, ckpt_path)
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)

    n_params = count_params(model)
    result = {
        "dataset": ds_key,
        "model": model_name,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "params": n_params,
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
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
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"SAVED {ckpt_path}  test_f1={result['test_f1_macro']:.4f}  "
        f"far={result['test_false_alarm_rate']:.4f}",
        flush=True,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result, best_state


@torch.no_grad()
def collect_logits(state, model_name, X, n_classes, n_features, batch=2048):
    model = build_model(model_name, n_classes, n_features).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    outs = []
    for start in range(0, len(X), batch):
        xb = torch.from_numpy(X[start:start + batch]).unsqueeze(1).to(DEVICE, non_blocking=True)
        outs.append(model(xb).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def search_mix_weight(logits_a, logits_b, y_true, class_names):
    """Pick w on validation. Higher macro-F1 wins, then accuracy, then w closer to 0.5."""
    best_key = None
    best_w = 0.5
    rows = []
    for w in MIX_WEIGHTS:
        fused = w * logits_a + (1.0 - w) * logits_b
        pred = fused.argmax(1)
        metrics = score_predictions(y_true, pred, class_names)
        rows.append({
            "mix_weight_a": w,
            "mix_weight_b": round(1.0 - w, 1),
            "val_accuracy": round(metrics["accuracy"], 4),
            "val_f1_macro": round(metrics["f1_macro"], 4),
            "val_false_alarm_rate": round(metrics["false_alarm_rate"], 6),
        })
        key = (metrics["f1_macro"], metrics["accuracy"], -abs(w - 0.5))
        if best_key is None or key > best_key:
            best_key = key
            best_w = w
    return best_w, rows


@torch.no_grad()
def pair_inference_ms(state_a, name_a, state_b, name_b, weight_a, X, n_classes, n_features):
    model_a = build_model(name_a, n_classes, n_features).to(DEVICE)
    model_b = build_model(name_b, n_classes, n_features).to(DEVICE)
    model_a.load_state_dict(state_a)
    model_b.load_state_dict(state_b)
    model_a.eval()
    model_b.eval()
    n_time = min(512, len(X))
    xb = torch.from_numpy(X[:n_time]).float().unsqueeze(1).to(DEVICE)
    weight_b = 1.0 - weight_a
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(20):
        _ = weight_a * model_a(xb) + weight_b * model_b(xb)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = ((time.time() - t1) / 20 / xb.size(0)) * 1000.0
    params = count_params(model_a) + count_params(model_b)
    del model_a, model_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return elapsed, params


def evaluate_pair(ds_key, data, name_a, name_b, packed_a, packed_b, logits):
    save_dir = OUT / ds_key / pair_name(name_a, name_b)
    metrics_path = save_dir / "metrics.json"
    done = None if FORCE else read_metrics(metrics_path)
    if done is not None:
        print(f"SKIP pair {ds_key}/{pair_name(name_a, name_b)}", flush=True)
        return {k: v for k, v in done.items() if k not in {"confusion_matrix", "weight_search"}}

    result_a, state_a = packed_a
    result_b, state_b = packed_b
    weight_a, search_rows = search_mix_weight(
        logits[name_a]["val"], logits[name_b]["val"], data["yva"], data["class_names"]
    )
    weight_b = 1.0 - weight_a
    fused_val = weight_a * logits[name_a]["val"] + weight_b * logits[name_b]["val"]
    fused_test = weight_a * logits[name_a]["test"] + weight_b * logits[name_b]["test"]
    val_metrics = score_predictions(data["yva"], fused_val.argmax(1), data["class_names"])
    test_metrics = score_predictions(data["yte"], fused_test.argmax(1), data["class_names"])
    inference_ms, params = pair_inference_ms(
        state_a, name_a, state_b, name_b, weight_a,
        data["Xte"], data["n_classes"], data["n_features"],
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "dual_teacher.pt"
    torch.save({
        "dataset": ds_key,
        "pair": pair_name(name_a, name_b),
        "model_a": name_a,
        "model_b": name_b,
        "mix_weight_a": weight_a,
        "mix_weight_b": weight_b,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "class_names": data["class_names"],
        "state_dict_a": state_a,
        "state_dict_b": state_b,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }, ckpt_path)
    pd.DataFrame(search_rows).to_csv(save_dir / "weight_search.csv", index=False)

    result = {
        "dataset": ds_key,
        "pair": pair_name(name_a, name_b),
        "pair_label": f"{MODEL_LABEL[name_a]} + {MODEL_LABEL[name_b]}",
        "model_a": name_a,
        "model_b": name_b,
        "mix_weight_a": weight_a,
        "mix_weight_b": round(weight_b, 1),
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "params": int(params),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "inference_ms_per_sample": round(inference_ms, 5),
        "train_seconds": round(float(result_a["train_seconds"]) + float(result_b["train_seconds"]), 2),
        "teacher_a_test_f1_macro": result_a["test_f1_macro"],
        "teacher_b_test_f1_macro": result_b["test_f1_macro"],
        "val_f1_macro_best": round(val_metrics["f1_macro"], 4),
        "val_false_alarm_rate": round(val_metrics["false_alarm_rate"], 6),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_precision_macro": round(test_metrics["precision_macro"], 4),
        "test_recall_macro": round(test_metrics["recall_macro"], 4),
        "test_f1_macro": round(test_metrics["f1_macro"], 4),
        "test_false_alarm_rate": round(test_metrics["false_alarm_rate"], 6),
        "test_false_alarms": test_metrics["false_alarms"],
        "test_benign_support": test_metrics["benign_support"],
        "ckpt": str(ckpt_path),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({**result, "confusion_matrix": test_metrics["confusion_matrix"], "weight_search": search_rows}, f, indent=2)
    print(
        f"SAVED {ckpt_path}  w_{name_a}={weight_a:.1f}  "
        f"test_f1={result['test_f1_macro']:.4f}  "
        f"members={result['teacher_a_test_f1_macro']:.4f}/{result['teacher_b_test_f1_macro']:.4f}  "
        f"far={result['test_false_alarm_rate']:.4f}",
        flush=True,
    )
    return result


def select_best(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, sub in summary.groupby("dataset", sort=False):
        sub = sub.sort_values(
            ["test_f1_macro", "test_accuracy", "params"],
            ascending=[False, False, True],
        )
        rows.append(sub.iloc[0])
    return pd.DataFrame(rows)


def main():
    if not ON_KAGGLE:
        raise SystemExit(
            "Run this script on Kaggle. /kaggle/working was not found. "
            "Add the four dataset inputs, set Accelerator to GPU T4, and run there."
        )
    unknown = [d for d in RUN_DATASETS if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    OUT.mkdir(parents=True, exist_ok=True)

    print("Pairs:", [pair_name(a, b) for a, b in PAIRS], flush=True)
    pair_results = []
    for ds_key in RUN_DATASETS:
        print("\n" + "=" * 70, flush=True)
        print("Loading", ds_key, flush=True)
        data = load_split(ds_key)
        print(
            f"{ds_key}: features={data['n_features']} classes={data['n_classes']} "
            f"{data['class_names']} | train={len(data['ytr'])} val={len(data['yva'])} test={len(data['yte'])}",
            flush=True,
        )
        packed = {}
        for model_name in MODELS:
            print("\n--- Training", model_name, "on", ds_key, "---", flush=True)
            packed[model_name] = train_one(model_name, ds_key, data, epochs=EPOCHS)

        logits = {}
        for model_name in MODELS:
            _, state = packed[model_name]
            logits[model_name] = {
                "val": collect_logits(state, model_name, data["Xva"], data["n_classes"], data["n_features"]),
                "test": collect_logits(state, model_name, data["Xte"], data["n_classes"], data["n_features"]),
            }

        for name_a, name_b in PAIRS:
            print("\n--- Dual teacher", pair_name(name_a, name_b), "on", ds_key, "---", flush=True)
            pair_results.append(
                evaluate_pair(ds_key, data, name_a, name_b, packed[name_a], packed[name_b], logits)
            )
        del data, packed, logits

    summary = pd.DataFrame(pair_results)
    summary_path = OUT / "dual_teacher_comparison_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n" + "=" * 70, flush=True)
    print("DUAL TEACHER COMPARISON", flush=True)
    show = [
        "dataset", "pair_label", "mix_weight_a", "mix_weight_b",
        "test_f1_macro", "teacher_a_test_f1_macro", "teacher_b_test_f1_macro",
        "test_accuracy", "test_false_alarm_rate", "params", "model_size_mb",
        "inference_ms_per_sample",
    ]
    print(summary[show].to_string(index=False), flush=True)
    print("Saved:", summary_path, flush=True)

    best = select_best(summary)
    best_path = OUT / "best_dual_teacher_per_dataset.csv"
    best.to_csv(best_path, index=False)
    print("\nBest dual teacher per dataset (test macro-F1, then accuracy, then fewer parameters):", flush=True)
    print(best[show].to_string(index=False), flush=True)
    print("Saved:", best_path, flush=True)


if __name__ == "__main__":
    main()
