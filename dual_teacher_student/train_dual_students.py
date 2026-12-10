"""
Train the same four students from the best dual teacher of each dataset.

Students: LightGBM, Random Forest, XGBoost, Light MLP.
Tree students use soft-label expansion on the dual teacher's temperature-scaled
probabilities. The Light MLP uses temperature-scaled KL divergence on the
fused dual-teacher logits.

The fused logits are:
    w_a * logits_a + w_b * logits_b
with the mix weights stored in the dual-teacher checkpoint.

Outputs land in dual_student/dual_student_results/<dataset>/<student>/.
The dual-teacher checkpoints are read from dual_teacher/dual_teacher_results/.
Figures are built afterwards by make_dual_student_figures.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "single_teacher_student"))
sys.path.insert(0, str(PROJECT / "dual_teacher"))

import train_students as ts
from data_loader import load_dataset
from kaggle_dual_teacher_train import build_model

DUAL_ROOT = PROJECT / "dual_teacher" / "dual_teacher_results"
BEST_CSV = DUAL_ROOT / "best_dual_teacher_per_dataset.csv"
OUT = HERE / "dual_student_results"

# Redirect the shared trainers so this run does not overwrite student_results/.
ts.OUT = OUT


def fused_train_logits(dataset: str, teacher_row, X):
    ckpt_path = DUAL_ROOT / dataset / teacher_row.pair / "dual_teacher.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    ckpt = ts.load_checkpoint(ckpt_path)
    n_classes = int(ckpt["n_classes"])
    n_features = int(ckpt["n_features"])
    model_a = build_model(ckpt["model_a"], n_classes, n_features)
    model_b = build_model(ckpt["model_b"], n_classes, n_features)
    model_a.load_state_dict(ckpt["state_dict_a"])
    model_b.load_state_dict(ckpt["state_dict_b"])
    model_a.eval()
    model_b.eval()
    logits_a = ts.teacher_logits(model_a, X)
    logits_b = ts.teacher_logits(model_b, X)
    weight_a = float(ckpt["mix_weight_a"])
    weight_b = float(ckpt["mix_weight_b"])
    fused = weight_a * logits_a + weight_b * logits_b
    del model_a, model_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fused.astype("float32"), ckpt, ckpt_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=ts.DATASETS)
    parser.add_argument("--students", nargs="*", default=ts.STUDENTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(BEST_CSV)
    teacher_of = {row.dataset: row for row in best.itertuples(index=False)}
    ts.json_dump(OUT / "config.json", {
        "temperature": ts.TEMPERATURE,
        "min_prob": ts.MIN_PROB,
        "students": args.students,
        "datasets": args.datasets,
        "teachers": {
            ds: {
                "pair": teacher_of[ds].pair,
                "pair_label": teacher_of[ds].pair_label,
                "mix_weight_a": float(teacher_of[ds].mix_weight_a),
                "mix_weight_b": float(teacher_of[ds].mix_weight_b),
                "teacher_test_f1_macro": float(teacher_of[ds].test_f1_macro),
            }
            for ds in args.datasets
        },
        "lgb_trees": ts.LGB_TREES,
        "xgb_trees": ts.XGB_TREES,
        "rf_trees": ts.RF_TREES,
        "mlp_epochs": ts.MLP_EPOCHS,
        "seed": ts.SEED,
    })

    all_rows = []
    for dataset in args.datasets:
        teacher = teacher_of[dataset]
        teacher_name = teacher.pair_label
        pending = []
        for student in args.students:
            done = ts.already_done(OUT / dataset / student / "metrics.json", args.force)
            if done is not None:
                ts.log(f"SKIP {dataset}/{student}")
                all_rows.append(done)
            else:
                pending.append(student)
        ts.write_summary(all_rows)
        if not pending:
            continue
        ts.log("\n" + "=" * 70)
        ts.log(f"Loading {dataset}  dual teacher={teacher.pair}  mix={teacher.mix_weight_a}/{teacher.mix_weight_b}")
        data = load_dataset(dataset, train_version="n100k")
        data["n_classes"] = len(data["class_names"])
        for key in ("y_train", "y_val", "y_test"):
            data[key] = np.asarray(data[key]).astype(np.int64)
        logits_train, ckpt, ckpt_path = fused_train_logits(dataset, teacher, data["X_train"])
        if int(ckpt["n_features"]) != data["n_features"] or int(ckpt["n_classes"]) != len(data["class_names"]):
            raise ValueError(f"{dataset}: dual teacher shape does not match the frozen split.")
        proba_train = ts.temperature_softmax(logits_train, ts.TEMPERATURE)
        expanded = ts.soft_label_expand(data["X_train"], proba_train, ts.MIN_PROB)
        ts.log(
            f"Soft-label expansion: {len(data['y_train'])} -> {len(expanded[1])} "
            f"({len(expanded[1]) / len(data['y_train']):.2f}x)"
        )
        ts.json_dump(OUT / dataset / "teacher_used.json", {
            "dataset": dataset,
            "teacher": teacher_name,
            "pair": teacher.pair,
            "model_a": teacher.model_a,
            "model_b": teacher.model_b,
            "mix_weight_a": float(teacher.mix_weight_a),
            "mix_weight_b": float(teacher.mix_weight_b),
            "ckpt": str(ckpt_path),
            "teacher_test_f1_macro": float(teacher.test_f1_macro),
            "class_names": data["class_names"],
            "n_train_expanded": int(len(expanded[1])),
            "temperature": ts.TEMPERATURE,
        })
        for student in pending:
            row = ts.train_one_student(
                student, dataset, teacher_name, data, logits_train, expanded, args.force
            )
            all_rows.append(row)
            ts.write_summary(all_rows)
        del data, logits_train, proba_train, expanded

    path = ts.write_summary(all_rows)
    ts.log(f"\nSummary: {path}")


if __name__ == "__main__":
    main()
