"""
Train the 16 student models: LightGBM, Random Forest, XGBoost, and Light MLP
on each of Bot-IoT, CIC-IIoT-2025, IoT-23, and N-BaIoT.

Each dataset is distilled from its best teacher.
Tree students use soft-label expansion (each row is copied once per class and
weighted by the teacher's temperature-scaled probability). The Light MLP is
trained with temperature-scaled KL divergence on the teacher logits.

Outputs land in single_teacher_student/student_results/<dataset>/<student>/.
Figures are built afterwards by make_student_figures.py.
The single-teacher checkpoints are read from single_teacher/teacher_results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "single_teacher"))

warnings.filterwarnings("ignore", message="Trying to unpickle")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.utils import check_random_state
from torch.utils.data import DataLoader, TensorDataset

from data_loader import load_dataset
from kaggle_teacher_train import build_model, false_alarm_rate

TEACHER_ROOT = PROJECT / "single_teacher" / "teacher_results"
OUT = HERE / "student_results"
BEST_CSV = TEACHER_ROOT / "best_teacher_per_dataset.csv"

SEED = 42
TEMPERATURE = 2.0
MIN_PROB = 1e-3
STUDENTS = ["lightgbm", "random_forest", "xgboost", "light_mlp"]
DATASETS = ["botiot", "cic", "iot23", "nbaiot"]

LGB_TREES = 400
XGB_TREES = 400
EARLY_STOP = 40
RF_TREES = 150
RF_MAX_DEPTH = 18
RF_MIN_LEAF = 5
MLP_HIDDEN = (128, 64)
MLP_DROPOUT = 0.2
MLP_EPOCHS = 25
MLP_PATIENCE = 6
MLP_BATCH = 1024
MLP_LR = 1e-3


def log(msg: str) -> None:
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "train.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def json_dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def reseed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class LightMLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        h1, h2 = MLP_HIDDEN
        self.net = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def kd_kl_loss(student_logits, teacher_logits, temperature: float):
    log_p = F.log_softmax(student_logits / temperature, dim=1)
    q = F.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temperature ** 2)


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_teacher(dataset: str, model_name: str):
    path = TEACHER_ROOT / dataset / model_name / "teacher.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    ckpt = load_checkpoint(path)
    n_classes = int(ckpt["n_classes"])
    n_features = int(ckpt["n_features"])
    model = build_model(model_name, n_classes, n_features)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, path


@torch.no_grad()
def teacher_logits(model, X, batch=4096):
    model.eval()
    outs = []
    for start in range(0, len(X), batch):
        xb = torch.from_numpy(X[start:start + batch]).unsqueeze(1)
        outs.append(model(xb).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def temperature_softmax(logits, temperature: float):
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    proba = ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)
    return proba.astype(np.float32)


def soft_label_expand(X, proba, min_prob=MIN_PROB):
    """Replicate each row once per class and weight it by the teacher probability."""
    proba = np.asarray(proba, dtype=np.float64)
    n, n_classes = proba.shape
    keep = proba >= min_prob
    keep[np.arange(n), np.argmax(proba, axis=1)] = True
    rows, cols = np.where(keep)
    X_exp = np.ascontiguousarray(X[rows], dtype=np.float32)
    y_exp = cols.astype(np.int64)
    w_exp = proba[rows, cols].astype(np.float64)
    present = set(np.unique(y_exp).tolist())
    if len(present) < n_classes:
        add_i, add_y, add_w = [], [], []
        for c in range(n_classes):
            if c in present:
                continue
            i = int(np.argmax(proba[:, c]))
            add_i.append(i)
            add_y.append(c)
            add_w.append(float(max(proba[i, c], min_prob)))
        X_exp = np.concatenate([X_exp, X[np.array(add_i)]], axis=0)
        y_exp = np.concatenate([y_exp, np.asarray(add_y, dtype=np.int64)])
        w_exp = np.concatenate([w_exp, np.asarray(add_w, dtype=np.float64)])
    return X_exp, y_exp, w_exp


def as_labels(pred):
    return np.asarray(pred).reshape(-1).astype(np.int64)


def score_split(y_true, y_pred, proba, class_names):
    labels = list(range(len(class_names)))
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = as_labels(y_pred)
    acc = float((y_true == y_pred).mean())
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0, labels=labels
    )
    bal = float(balanced_accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        zero_division=0, output_dict=True,
    )
    far, alarms, benign_support = false_alarm_rate(y_true, y_pred, class_names)
    roc_macro = float("nan")
    ap_macro = float("nan")
    per_class_roc = []
    per_class_ap = []
    y_bin = np.eye(len(class_names), dtype=np.int32)[y_true]
    try:
        roc_macro = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        pass
    try:
        ap_macro = float(average_precision_score(y_bin, proba, average="macro"))
    except ValueError:
        pass
    for i, name in enumerate(class_names):
        roc_i, ap_i = float("nan"), float("nan")
        if y_bin[:, i].min() != y_bin[:, i].max():
            try:
                roc_i = float(roc_auc_score(y_bin[:, i], proba[:, i]))
            except ValueError:
                pass
            try:
                ap_i = float(average_precision_score(y_bin[:, i], proba[:, i]))
            except ValueError:
                pass
        per_class_roc.append({"class_name": name, "roc_auc": None if np.isnan(roc_i) else round(roc_i, 4)})
        per_class_ap.append({"class_name": name, "average_precision": None if np.isnan(ap_i) else round(ap_i, 4)})
    return {
        "accuracy": acc,
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "balanced_accuracy": bal,
        "false_alarm_rate": float(far),
        "false_alarms": int(alarms),
        "benign_support": int(benign_support),
        "roc_auc_macro": None if np.isnan(roc_macro) else roc_macro,
        "average_precision_macro": None if np.isnan(ap_macro) else ap_macro,
        "per_class_roc_auc": per_class_roc,
        "per_class_average_precision": per_class_ap,
        "classification_report": report,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def stratified_sample(X, y, max_rows, seed):
    rng = check_random_state(seed)
    if len(y) <= max_rows:
        return X, y
    parts = []
    classes = np.unique(y)
    quota = max(1, max_rows // len(classes))
    for c in classes:
        idx = np.flatnonzero(y == c)
        take = min(len(idx), quota)
        parts.append(rng.choice(idx, size=take, replace=False))
    chosen = np.concatenate(parts)
    if len(chosen) > max_rows:
        chosen = rng.choice(chosen, size=max_rows, replace=False)
    return X[chosen], y[chosen]


def permutation_importance(predict_fn, X, y, feature_names, n_repeats=3, max_rows=2000):
    """Drop in macro-F1 when each feature is shuffled. Higher means more useful."""
    Xs, ys = stratified_sample(X, y, max_rows, SEED)
    baseline = f1_score(ys, as_labels(predict_fn(Xs)), average="macro", zero_division=0)
    rng = check_random_state(SEED)
    rows = []
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            X_perm = Xs.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            score = f1_score(ys, as_labels(predict_fn(X_perm)), average="macro", zero_division=0)
            drops.append(baseline - score)
        rows.append({
            "feature": name,
            "importance_mean": float(np.mean(drops)),
            "importance_std": float(np.std(drops)),
            "baseline_macro_f1": float(baseline),
        })
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return rows


def train_lightgbm(X_exp, y_exp, w_exp, X_val, y_val, n_classes, save_dir: Path):
    reseed()
    if len(np.unique(y_exp)) != n_classes:
        raise ValueError("Expanded labels do not cover every class.")
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=LGB_TREES,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    t0 = time.perf_counter()
    clf.fit(
        X_exp, y_exp,
        sample_weight=w_exp,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(50)],
    )
    seconds = time.perf_counter() - t0
    model_path = save_dir / "model.txt"
    clf.booster_.save_model(str(model_path))
    gain = clf.booster_.feature_importance(importance_type="gain")
    return clf.predict, clf.predict_proba, seconds, int(clf.booster_.num_trees()), model_path, gain


def train_random_forest(X_exp, y_exp, w_exp, save_dir: Path):
    from sklearn.ensemble import RandomForestClassifier
    reseed()
    clf = RandomForestClassifier(
        n_estimators=RF_TREES,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_LEAF,
        max_features="sqrt",
        n_jobs=-1,
        random_state=SEED,
    )
    t0 = time.perf_counter()
    clf.fit(X_exp, y_exp, sample_weight=w_exp)
    seconds = time.perf_counter() - t0
    model_path = save_dir / "model.joblib"
    joblib.dump(clf, model_path, compress=3)
    return clf.predict, clf.predict_proba, seconds, RF_TREES, model_path, clf.feature_importances_


def train_xgboost(X_exp, y_exp, w_exp, X_val, y_val, save_dir: Path):
    reseed()
    params = dict(
        objective="multi:softprob",
        n_estimators=XGB_TREES,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=2.0,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
        eval_metric="mlogloss",
        early_stopping_rounds=EARLY_STOP,
    )
    try:
        clf = xgb.XGBClassifier(**params)
        fit_early = None
    except TypeError:
        params.pop("early_stopping_rounds")
        clf = xgb.XGBClassifier(**params)
        fit_early = EARLY_STOP
    t0 = time.perf_counter()
    fit_kwargs = dict(sample_weight=w_exp, eval_set=[(X_val, y_val)], verbose=50)
    if fit_early is None:
        clf.fit(X_exp, y_exp, **fit_kwargs)
    else:
        clf.fit(X_exp, y_exp, early_stopping_rounds=fit_early, **fit_kwargs)
    seconds = time.perf_counter() - t0
    model_path = save_dir / "model.json"
    clf.save_model(str(model_path))
    booster = clf.get_booster()
    score = booster.get_score(importance_type="gain")
    gain = np.array([float(score.get(f"f{i}", 0.0)) for i in range(X_exp.shape[1])], dtype=np.float64)
    best_iteration = getattr(clf, "best_iteration", None)
    n_trees = XGB_TREES if best_iteration is None else int(best_iteration) + 1
    return clf.predict, clf.predict_proba, seconds, n_trees, model_path, gain


@torch.no_grad()
def mlp_predict_proba(model, X, batch=4096):
    was = model.training
    model.eval()
    outs = []
    for start in range(0, len(X), batch):
        xb = torch.from_numpy(X[start:start + batch])
        outs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    if was:
        model.train()
    return np.concatenate(outs, axis=0)


def train_light_mlp(X_train, y_train, teacher_logits_train, X_val, y_val, n_classes, save_dir: Path):
    reseed()
    model = LightMLP(X_train.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=1e-4)
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
        torch.from_numpy(np.ascontiguousarray(teacher_logits_train, dtype=np.float32)),
    )
    generator = torch.Generator()
    generator.manual_seed(SEED)
    loader = DataLoader(ds, batch_size=MLP_BATCH, shuffle=True, generator=generator)
    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, MLP_EPOCHS + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for xb, yb, tb in loader:
            opt.zero_grad(set_to_none=True)
            loss = kd_kl_loss(model(xb), tb, TEMPERATURE)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(yb)
            seen += len(yb)
        val_proba = mlp_predict_proba(model, X_val)
        val_pred = val_proba.argmax(1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_bal = float(balanced_accuracy_score(y_val, val_pred))
        history.append({
            "epoch": epoch,
            "train_kd_loss": loss_sum / max(seen, 1),
            "val_f1_macro": val_f1,
            "val_balanced_accuracy": val_bal,
        })
        log(f"    [light_mlp] epoch {epoch:02d}/{MLP_EPOCHS}  kd={history[-1]['train_kd_loss']:.4f}  val_f1={val_f1:.4f}  val_bal={val_bal:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= MLP_PATIENCE:
                log(f"    [light_mlp] early stop at epoch {epoch}")
                break
    seconds = time.perf_counter() - t0
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    model_path = save_dir / "student.pt"
    torch.save({
        "model_name": "light_mlp",
        "n_features": int(X_train.shape[1]),
        "n_classes": int(n_classes),
        "hidden": list(MLP_HIDDEN),
        "dropout": MLP_DROPOUT,
        "temperature": TEMPERATURE,
        "state_dict": best_state,
        "best_epoch": best_epoch,
    }, model_path)
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def predict(X):
        return mlp_predict_proba(model, X).argmax(1)

    def predict_proba(X):
        return mlp_predict_proba(model, X)

    return predict, predict_proba, seconds, int(n_params), model_path, None


def already_done(path: Path, force: bool):
    if force or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if "test_f1_macro" not in payload:
        return None
    return payload


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3)


def train_one_student(student, dataset, teacher_name, data, logits_train, expanded, force):
    class_names = data["class_names"]
    save_dir = OUT / dataset / student
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.json"
    done = already_done(metrics_path, force)
    if done is not None:
        log(f"SKIP {dataset}/{student}")
        return done

    X_train, y_train = data["X_train"], data["y_train"].astype(np.int64)
    X_val, y_val = data["X_val"], data["y_val"].astype(np.int64)
    X_test, y_test = data["X_test"], data["y_test"].astype(np.int64)
    uses_expansion = student != "light_mlp"
    log(f"\n--- {dataset} / {student}  teacher={teacher_name} ---")
    if student == "lightgbm":
        predict, predict_proba, seconds, size_metric, model_path, native = train_lightgbm(
            *expanded, X_val, y_val, data["n_classes"], save_dir
        )
    elif student == "random_forest":
        predict, predict_proba, seconds, size_metric, model_path, native = train_random_forest(
            *expanded, save_dir
        )
    elif student == "xgboost":
        predict, predict_proba, seconds, size_metric, model_path, native = train_xgboost(
            *expanded, X_val, y_val, save_dir
        )
    elif student == "light_mlp":
        predict, predict_proba, seconds, size_metric, model_path, native = train_light_mlp(
            X_train, y_train, logits_train, X_val, y_val, data["n_classes"], save_dir
        )
    else:
        raise ValueError(student)

    t1 = time.perf_counter()
    test_proba = np.asarray(predict_proba(X_test), dtype=np.float32)
    inference_ms = (time.perf_counter() - t1) / max(len(y_test), 1) * 1000.0
    test_pred = test_proba.argmax(1)
    val_proba = np.asarray(predict_proba(X_val), dtype=np.float32)
    val_pred = val_proba.argmax(1)
    test_scores = score_split(y_test, test_pred, test_proba, class_names)
    val_bal = float(balanced_accuracy_score(y_val, val_pred))
    val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))

    report_txt = classification_report(
        y_test, test_pred, target_names=class_names, zero_division=0, digits=4,
    )
    (save_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    pd.DataFrame(
        test_scores["confusion_matrix"],
        index=class_names,
        columns=class_names,
    ).to_csv(save_dir / "confusion_matrix.csv")
    np.savez_compressed(
        save_dir / "predictions.npz",
        y_test=y_test.astype(np.int64),
        proba=test_proba,
        y_val=y_val.astype(np.int64),
        val_pred=val_pred.astype(np.int64),
    )

    log(f"    explainability on a stratified sample")
    importance = permutation_importance(predict, X_test, y_test, data["features"])
    pd.DataFrame(importance).to_csv(save_dir / "permutation_importance.csv", index=False)
    if native is not None:
        pd.DataFrame({
            "feature": data["features"],
            "importance": np.asarray(native, dtype=np.float64),
        }).sort_values("importance", ascending=False).to_csv(save_dir / "native_importance.csv", index=False)

    row = {
        "dataset": dataset,
        "student": student,
        "teacher": teacher_name,
        "temperature": TEMPERATURE,
        "soft_label_expansion": uses_expansion,
        "n_features": data["n_features"],
        "n_classes": data["n_classes"],
        "n_train": int(len(y_train)),
        "n_train_expanded": int(len(expanded[1])) if uses_expansion else int(len(y_train)),
        "test_accuracy": round(test_scores["accuracy"], 4),
        "test_precision_macro": round(test_scores["precision_macro"], 4),
        "test_recall_macro": round(test_scores["recall_macro"], 4),
        "test_f1_macro": round(test_scores["f1_macro"], 4),
        "test_balanced_accuracy": round(test_scores["balanced_accuracy"], 4),
        "val_balanced_accuracy": round(val_bal, 4),
        "val_f1_macro": round(val_f1, 4),
        "test_false_alarm_rate": round(test_scores["false_alarm_rate"], 6),
        "roc_auc_macro": None if test_scores["roc_auc_macro"] is None else round(test_scores["roc_auc_macro"], 4),
        "average_precision_macro": None if test_scores["average_precision_macro"] is None else round(test_scores["average_precision_macro"], 4),
        "train_seconds": round(seconds, 2),
        "inference_ms_per_sample": round(inference_ms, 5),
        "n_trees_or_params": int(size_metric),
        "model_size_mb": file_size_mb(model_path),
        "model_path": str(model_path),
    }
    payload = {
        **row,
        "class_names": class_names,
        "classification_report": test_scores["classification_report"],
        "confusion_matrix": test_scores["confusion_matrix"],
        "per_class_roc_auc": test_scores["per_class_roc_auc"],
        "per_class_average_precision": test_scores["per_class_average_precision"],
        "top_features": importance[:15],
    }
    json_dump(metrics_path, payload)
    log(
        f"SAVED {dataset}/{student}  f1={row['test_f1_macro']:.4f}  "
        f"bal_acc={row['test_balanced_accuracy']:.4f}  val_bal={row['val_balanced_accuracy']:.4f}  "
        f"roc={row['roc_auc_macro']}  ap={row['average_precision_macro']}"
    )
    return row


def write_summary(rows):
    flat = []
    for row in rows:
        flat.append({k: v for k, v in row.items() if not isinstance(v, (dict, list))})
    path = OUT / "student_comparison_summary.csv"
    pd.DataFrame(flat).to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--students", nargs="*", default=STUDENTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(BEST_CSV)
    teacher_of = {row.dataset: row.model for row in best.itertuples(index=False)}
    json_dump(OUT / "config.json", {
        "temperature": TEMPERATURE,
        "min_prob": MIN_PROB,
        "students": args.students,
        "datasets": args.datasets,
        "teachers": {ds: teacher_of[ds] for ds in args.datasets},
        "lgb_trees": LGB_TREES,
        "xgb_trees": XGB_TREES,
        "rf_trees": RF_TREES,
        "mlp_epochs": MLP_EPOCHS,
        "seed": SEED,
    })

    all_rows = []
    for dataset in args.datasets:
        teacher_name = teacher_of[dataset]
        pending = []
        for student in args.students:
            done = already_done(OUT / dataset / student / "metrics.json", args.force)
            if done is not None:
                log(f"SKIP {dataset}/{student}")
                all_rows.append(done)
            else:
                pending.append(student)
        write_summary(all_rows)
        if not pending:
            continue
        log("\n" + "=" * 70)
        log(f"Loading {dataset}  teacher={teacher_name}")
        data = load_dataset(dataset, train_version="n100k")
        data["n_classes"] = len(data["class_names"])
        for key in ("y_train", "y_val", "y_test"):
            data[key] = np.asarray(data[key]).astype(np.int64)
        model, ckpt, ckpt_path = load_teacher(dataset, teacher_name)
        if int(ckpt["n_features"]) != data["n_features"] or int(ckpt["n_classes"]) != len(data["class_names"]):
            raise ValueError(f"{dataset}: teacher shape does not match the frozen split.")
        logits_train = teacher_logits(model, data["X_train"])
        proba_train = temperature_softmax(logits_train, TEMPERATURE)
        expanded = soft_label_expand(data["X_train"], proba_train, MIN_PROB)
        log(
            f"Soft-label expansion: {len(data['y_train'])} -> {len(expanded[1])} "
            f"({len(expanded[1]) / len(data['y_train']):.2f}x)"
        )
        json_dump(OUT / dataset / "teacher_used.json", {
            "dataset": dataset,
            "teacher": teacher_name,
            "ckpt": str(ckpt_path),
            "teacher_test_f1_macro": float(best.loc[best.dataset == dataset, "test_f1_macro"].iloc[0]),
            "class_names": data["class_names"],
            "n_train_expanded": int(len(expanded[1])),
            "temperature": TEMPERATURE,
        })
        del model
        for student in pending:
            row = train_one_student(student, dataset, teacher_name, data, logits_train, expanded, args.force)
            all_rows.append(row)
            write_summary(all_rows)
        del data, logits_train, proba_train, expanded

    path = write_summary(all_rows)
    log(f"\nSummary: {path}")


if __name__ == "__main__":
    main()
