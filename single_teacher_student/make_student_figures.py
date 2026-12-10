"""Graphs for the distilled students.

Reads single_teacher_student/student_results/<dataset>/<student>/ and writes
PNGs to single_teacher_student/student_results/figures/. The dashed teacher
line comes from single_teacher/teacher_results/.

  summary_macro_f1.png
  summary_balanced_accuracy.png
  summary_roc_pr.png
  <dataset>_<student>_confusion_matrix.png
  <dataset>_<student>_roc.png
  <dataset>_<student>_pr.png
  <dataset>_<student>_explainability.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULT_ROOT = HERE / "student_results"
OUT = RESULT_ROOT / "figures"
TEACHER_BEST = PROJECT / "single_teacher" / "teacher_results" / "best_teacher_per_dataset.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

DATASETS = ["botiot", "cic", "iot23", "nbaiot"]
STUDENTS = ["lightgbm", "random_forest", "xgboost", "light_mlp"]
DATASET_LABEL = {
    "botiot": "Bot-IoT",
    "cic": "CIC-IIoT-2025",
    "iot23": "IoT-23",
    "nbaiot": "N-BaIoT",
}
STUDENT_LABEL = {
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "light_mlp": "Light MLP",
}
STUDENT_COLOR = {
    "lightgbm": "#1f4e79",
    "random_forest": "#2a9d8f",
    "xgboost": "#e76f51",
    "light_mlp": "#e9c46a",
}


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_metrics():
    import json
    loaded = []
    for dataset in DATASETS:
        for student in STUDENTS:
            path = RESULT_ROOT / dataset / student / "metrics.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["_path"] = path.parent
            loaded.append(payload)
    if not loaded:
        raise FileNotFoundError(f"No student metrics under {RESULT_ROOT}")
    return loaded


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def summary_bars(records, column, ylabel, title, filename, teacher_column=None, annotate=True, ylim=(0.85, 1.08)):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)
    datasets = [d for d in DATASETS if any(r["dataset"] == d for r in records)]
    x = np.arange(len(datasets))
    width = 0.18
    for i, student in enumerate(STUDENTS):
        vals = []
        for dataset in datasets:
            hit = [r for r in records if r["dataset"] == dataset and r["student"] == student]
            vals.append(float(hit[0][column]) if hit and hit[0].get(column) is not None else np.nan)
        offset = (i - (len(STUDENTS) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=STUDENT_LABEL[student], color=STUDENT_COLOR[student])
        if annotate:
            for bar_i, v in enumerate(vals):
                if np.isnan(v):
                    continue
                ax.text(x[bar_i] + offset, v + 0.004, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7, rotation=90)
    if teacher_column and TEACHER_BEST.exists():
        teachers = pd.read_csv(TEACHER_BEST)
        for i, dataset in enumerate(datasets):
            row = teachers[teachers.dataset == dataset]
            if row.empty or teacher_column not in row.columns:
                continue
            y = float(row.iloc[0][teacher_column])
            ax.hlines(y, i - 0.4, i + 0.4, colors="#2e7d32", linestyles="dashed", linewidth=1.4)
        ax.plot([], [], color="#2e7d32", linestyle="dashed", label="Best teacher")
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABEL[d] for d in datasets])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    clean(ax)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    if teacher_column:
        fig.text(0.5, 0.02, "Dashed line: selected teacher's test macro-F1.",
                 ha="center", fontsize=10, style="italic")
    save(fig, filename)


def plot_confusion(record):
    cm = np.asarray(record["confusion_matrix"], dtype=float)
    names = record["class_names"]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    title = f"{DATASET_LABEL[record['dataset']]} · {STUDENT_LABEL[record['student']]}"
    ax.set_title(f"{title}\nConfusion matrix  ·  macro-F1 {record['test_f1_macro']:.4f}")
    thresh = cm.max() * 0.55 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "#1a1a1a")
    fig.tight_layout()
    save(fig, f"{record['dataset']}_{record['student']}_confusion_matrix.png")


def plot_roc(record, y_true, proba):
    names = record["class_names"]
    y_bin = np.eye(len(names), dtype=int)[y_true]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    fpr_grid = np.linspace(0, 1, 201)
    mean_tpr = []
    for i, name in enumerate(names):
        if y_bin[:, i].min() == y_bin[:, i].max():
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        score = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=1.6, label=f"{name} ({score:.3f})")
        mean_tpr.append(np.interp(fpr_grid, fpr, tpr))
    if mean_tpr:
        macro = np.mean(mean_tpr, axis=0)
        macro[0] = 0.0
        ax.plot(fpr_grid, macro, color="black", linewidth=2.2, linestyle="--",
                label=f"Macro average ({auc(fpr_grid, macro):.3f})")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(
        f"{DATASET_LABEL[record['dataset']]} · {STUDENT_LABEL[record['student']]}\n"
        f"ROC curves  ·  macro AUC {record.get('roc_auc_macro')}"
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    clean(ax)
    fig.tight_layout()
    save(fig, f"{record['dataset']}_{record['student']}_roc.png")


def plot_pr(record, y_true, proba):
    names = record["class_names"]
    y_bin = np.eye(len(names), dtype=int)[y_true]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    for i, name in enumerate(names):
        if y_bin[:, i].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
        ap = auc(recall, precision) if len(recall) > 1 else float("nan")
        ax.plot(recall, precision, linewidth=1.6, label=f"{name} (AP {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(
        f"{DATASET_LABEL[record['dataset']]} · {STUDENT_LABEL[record['student']]}\n"
        f"Precision-recall curves  ·  macro AP {record.get('average_precision_macro')}"
    )
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    clean(ax)
    fig.tight_layout()
    save(fig, f"{record['dataset']}_{record['student']}_pr.png")


def plot_explain(record):
    path = record["_path"] / "permutation_importance.csv"
    if not path.exists():
        return
    table = pd.read_csv(path).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(table["feature"], table["importance_mean"], xerr=table["importance_std"],
            color=STUDENT_COLOR[record["student"]], ecolor="#666666", capsize=2)
    ax.set_xlabel("Macro-F1 drop when the feature is shuffled")
    ax.set_title(
        f"{DATASET_LABEL[record['dataset']]} · {STUDENT_LABEL[record['student']]}\n"
        "Permutation importance"
    )
    clean(ax)
    fig.tight_layout()
    save(fig, f"{record['dataset']}_{record['student']}_explainability.png")


def main():
    records = load_metrics()
    summary_bars(
        records, "test_f1_macro", "Test macro-F1",
        "Student Test Macro-F1 against the Selected Teacher",
        "summary_macro_f1.png", teacher_column="test_f1_macro", annotate=False,
    )
    summary_bars(
        records, "test_balanced_accuracy", "Test balanced accuracy",
        "Student Test Balanced Accuracy",
        "summary_balanced_accuracy.png", teacher_column=None,
    )
    summary_bars(
        records, "val_balanced_accuracy", "Validation balanced accuracy",
        "Student Validation Balanced Accuracy",
        "summary_val_balanced_accuracy.png", teacher_column=None,
    )
    for record in records:
        plot_confusion(record)
        npz = record["_path"] / "predictions.npz"
        if npz.exists():
            packed = np.load(npz)
            plot_roc(record, packed["y_test"], packed["proba"])
            plot_pr(record, packed["y_test"], packed["proba"])
        plot_explain(record)
    print(f"\nFigures in {OUT}")


if __name__ == "__main__":
    main()
