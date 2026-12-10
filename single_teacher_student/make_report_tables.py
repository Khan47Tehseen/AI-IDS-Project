"""Build a report-ready HTML file of teacher and student metric tables."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "report_metrics_tables.html"
TEACHER_ROOT = PROJECT / "single_teacher" / "teacher_results"
STUDENT_ROOT = HERE / "student_results"

DATASETS = ["botiot", "cic", "iot23", "nbaiot"]
TEACHERS = ["mobilenet", "cnn1d", "mrmlp"]
STUDENTS = ["lightgbm", "random_forest", "xgboost", "light_mlp"]

DATASET_LABEL = {
    "botiot": "Bot-IoT",
    "cic": "CIC-IIoT-2025",
    "iot23": "IoT-23",
    "nbaiot": "N-BaIoT",
}
TEACHER_LABEL = {
    "mobilenet": "MobileNet1D",
    "cnn1d": "1D CNN",
    "mrmlp": "MR-MLP",
}
STUDENT_LABEL = {
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "light_mlp": "Light MLP",
}
CLASS_COUNT = {"botiot": 4, "cic": 8, "iot23": 6, "nbaiot": 3}


def esc(value) -> str:
    return html.escape(str(value))


def num(value, digits: int) -> str:
    return f"{float(value):.{digits}f}"


def far_pct(value) -> str:
    percent = float(value) * 100.0
    if percent == 0:
        return "0"
    if percent < 0.01:
        return f"{percent:.4f}"
    return f"{percent:.3f}"


def signed(value, digits: int = 4) -> str:
    number = float(value)
    text = f"{number:.{digits}f}"
    return text if number < 0 else f"+{text}"


def capacity(student: str, count: int) -> str:
    count_txt = f"{int(count):,}"
    if student == "lightgbm":
        return f"{count_txt} trees"
    if student == "random_forest":
        return f"{count_txt} trees"
    if student == "xgboost":
        return f"{count_txt} rounds"
    return f"{count_txt} parameters"


def cell(text, kind: str = "") -> str:
    cls = f' class="{kind}"' if kind else ""
    return f"<td{cls}>{esc(text)}</td>"


def table(table_id: str, caption: str, headers: list[str], body: str, note: str) -> str:
    head = "".join(f"<th>{esc(header)}</th>" for header in headers)
    return f"""
<section>
  <div class="table-tools">
    <button type="button" onclick="copyTable('{table_id}')">Copy table</button>
    <span id="{table_id}-status" class="status"></span>
  </div>
  <table id="{table_id}">
    <caption>{esc(caption)}</caption>
    <thead><tr>{head}</tr></thead>
    <tbody>
{body}
    </tbody>
  </table>
  <p class="note">{note}</p>
</section>
"""


def row(cells: list[str], best: bool = False, first: bool = False) -> str:
    cls = "best" if best else ""
    if first:
        cls = (cls + " first").strip()
    attr = f' class="{cls}"' if cls else ""
    return f"      <tr{attr}>{''.join(cells)}</tr>"


def build() -> str:
    teachers = pd.read_csv(TEACHER_ROOT / "teacher_comparison_summary.csv")
    chosen = pd.read_csv(TEACHER_ROOT / "best_teacher_per_dataset.csv")
    students = pd.read_csv(STUDENT_ROOT / "student_comparison_summary.csv")
    chosen_of = {row.dataset: row.model for row in chosen.itertuples(index=False)}

    best_student = {}
    for dataset in DATASETS:
        block = students[students.dataset == dataset]
        best_student[dataset] = block.loc[block.test_f1_macro.idxmax()]

    overview = []
    for dataset in DATASETS:
        teacher_name = chosen_of[dataset]
        teacher = teachers[(teachers.dataset == dataset) & (teachers.model == teacher_name)].iloc[0]
        student = best_student[dataset]
        delta = float(student.test_f1_macro) - float(teacher.test_f1_macro)
        overview.append(row([
            cell(DATASET_LABEL[dataset]),
            cell(str(CLASS_COUNT[dataset]), "num"),
            cell(str(int(teacher.n_features)), "num"),
            cell(TEACHER_LABEL[teacher_name]),
            cell(num(teacher.test_f1_macro, 4), "num"),
            cell(far_pct(teacher.test_false_alarm_rate), "num"),
            cell(STUDENT_LABEL[student.student]),
            cell(num(student.test_f1_macro, 4), "num"),
            cell(signed(delta), "num"),
            cell(num(student.test_balanced_accuracy, 4), "num"),
            cell(num(student.val_balanced_accuracy, 4), "num"),
            cell(far_pct(student.test_false_alarm_rate), "num"),
            cell(num(student.roc_auc_macro, 4), "num"),
        ]))

    teacher_rows = []
    for dataset in DATASETS:
        for index, model in enumerate(TEACHERS):
            record = teachers[(teachers.dataset == dataset) & (teachers.model == model)].iloc[0]
            teacher_rows.append(row([
                cell(DATASET_LABEL[dataset] if index == 0 else ""),
                cell(TEACHER_LABEL[model]),
                cell(num(record.test_accuracy, 4), "num"),
                cell(num(record.test_precision_macro, 4), "num"),
                cell(num(record.test_recall_macro, 4), "num"),
                cell(num(record.test_f1_macro, 4), "num"),
                cell(num(record.val_f1_macro_best, 4), "num"),
                cell(far_pct(record.val_false_alarm_rate), "num"),
                cell(far_pct(record.test_false_alarm_rate), "num"),
                cell(f"{int(record.test_false_alarms):,} / {int(record.test_benign_support):,}", "num"),
                cell(f"{int(record.params):,}", "num"),
                cell(num(record.model_size_mb, 3), "num"),
                cell(num(record.inference_ms_per_sample, 5), "num"),
            ], best=(model == chosen_of[dataset]), first=(index == 0)))

    student_rows = []
    cost_rows = []
    for dataset in DATASETS:
        block = students[students.dataset == dataset]
        winner = best_student[dataset].student
        for index, student_name in enumerate(STUDENTS):
            record = block[block.student == student_name].iloc[0]
            is_best = student_name == winner
            student_rows.append(row([
                cell(DATASET_LABEL[dataset] if index == 0 else ""),
                cell(STUDENT_LABEL[student_name]),
                cell(TEACHER_LABEL[record.teacher]),
                cell(num(record.test_accuracy, 4), "num"),
                cell(num(record.test_precision_macro, 4), "num"),
                cell(num(record.test_recall_macro, 4), "num"),
                cell(num(record.test_f1_macro, 4), "num"),
                cell(num(record.test_balanced_accuracy, 4), "num"),
                cell(num(record.val_balanced_accuracy, 4), "num"),
                cell(num(record.val_f1_macro, 4), "num"),
                cell(far_pct(record.test_false_alarm_rate), "num"),
                cell(num(record.roc_auc_macro, 4), "num"),
                cell(num(record.average_precision_macro, 4), "num"),
            ], best=is_best, first=(index == 0)))
            cost_rows.append(row([
                cell(DATASET_LABEL[dataset] if index == 0 else ""),
                cell(STUDENT_LABEL[student_name]),
                cell(f"{int(record.n_train_expanded):,}", "num"),
                cell(num(record.train_seconds, 1), "num"),
                cell(num(record.inference_ms_per_sample, 5), "num"),
                cell(num(record.model_size_mb, 3), "num"),
                cell(capacity(student_name, record.n_trees_or_params), "num"),
            ], best=is_best, first=(index == 0)))

    per_class = []
    for dataset in DATASETS:
        winner = best_student[dataset]
        payload = json.loads((STUDENT_ROOT / dataset / winner.student / "metrics.json").read_text(encoding="utf-8"))
        report = payload["classification_report"]
        names = payload["class_names"]
        for index, name in enumerate(names):
            stats = report[name]
            per_class.append(row([
                cell(DATASET_LABEL[dataset] if index == 0 else ""),
                cell(STUDENT_LABEL[winner.student] if index == 0 else ""),
                cell(name),
                cell(num(stats["precision"], 4), "num"),
                cell(num(stats["recall"], 4), "num"),
                cell(num(stats["f1-score"], 4), "num"),
                cell(f"{int(stats['support']):,}", "num"),
            ], first=(index == 0)))

    sections = [
        table(
            "overview",
            "Table 1. Selected teacher and best student on each dataset.",
            ["Dataset", "Classes", "Features", "Teacher", "Teacher macro-F1", "Teacher FAR (%)",
             "Best student", "Student macro-F1", "Change", "Balanced accuracy",
             "Val. balanced accuracy", "Student FAR (%)", "ROC-AUC"],
            "\n".join(overview),
            "Change is the best student's test macro-F1 minus the selected teacher's test macro-F1. "
            "The best student is chosen by test macro-F1.",
        ),
        table(
            "teachers",
            "Table 2. All teacher models.",
            ["Dataset", "Model", "Accuracy", "Macro precision", "Macro recall", "Macro-F1",
             "Val. macro-F1", "Val. FAR (%)", "Test FAR (%)", "False alarms",
             "Parameters", "Size (MB)", "Inference (ms)"],
            "\n".join(teacher_rows),
            "The highlighted row is the teacher used to train the students. "
            "Selection uses test macro-F1, then test accuracy, then fewer parameters. "
            "False alarms are benign test flows predicted as an attack, shown as alarms / benign flows.",
        ),
        table(
            "students",
            "Table 3. All student models on the held-out test set.",
            ["Dataset", "Student", "Teacher", "Accuracy", "Macro precision", "Macro recall",
             "Macro-F1", "Balanced accuracy", "Val. balanced accuracy", "Val. macro-F1",
             "FAR (%)", "ROC-AUC", "Average precision"],
            "\n".join(student_rows),
            "The highlighted row has the highest test macro-F1 among the four students. "
            "ROC-AUC and average precision are macro-averaged. Validation scores use the frozen validation split.",
        ),
        table(
            "cost",
            "Table 4. Student training cost and model size.",
            ["Dataset", "Student", "Expanded train rows", "Train time (s)", "Inference (ms)",
             "Size (MB)", "Capacity"],
            "\n".join(cost_rows),
            "Tree students are trained on soft-label expansion, so the expanded row count is larger than 100,000. "
            "The Light MLP keeps the original 100,000 rows. LightGBM's tree count includes one tree per class "
            "at each boosting round. XGBoost shows the boosting rounds kept after early stopping.",
        ),
        table(
            "per-class",
            "Table 5. Per-class test scores of the best student on each dataset.",
            ["Dataset", "Student", "Class", "Precision", "Recall", "F1", "Support"],
            "\n".join(per_class),
            "These are the students highlighted in Table 3. Support is the number of test flows in that class.",
        ),
    ]
    return "\n".join(sections)


def main() -> None:
    body = build()
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Teacher and student metrics</title>
  <style>
    :root {{
      --ink: #1c2430;
      --muted: #5c6770;
      --line: #d5dbe3;
      --head: #1f4e79;
      --best: #e7f4ea;
      --band: #f7f9fb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0 auto;
      max-width: 1280px;
      padding: 32px 28px 64px;
      color: var(--ink);
      font-family: "Segoe UI", Calibri, Arial, sans-serif;
      line-height: 1.45;
    }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .lead {{ max-width: 920px; margin: 0 0 28px; color: var(--muted); }}
    section {{ margin: 0 0 34px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    caption {{
      caption-side: top;
      margin: 0 0 8px;
      text-align: left;
      font-weight: 700;
      font-size: 16px;
      color: var(--ink);
    }}
    th, td {{
      border: 1px solid var(--line);
      padding: 6px 8px;
      vertical-align: top;
    }}
    th {{
      background: var(--head);
      color: white;
      font-weight: 600;
      text-align: left;
    }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tbody tr:nth-child(even) {{ background: var(--band); }}
    tr.best td {{ background: var(--best); font-weight: 650; }}
    tr.first td {{ border-top: 2px solid #8ea0b5; }}
    .note {{ margin: 8px 0 0; color: var(--muted); font-size: 13px; }}
    .table-tools {{ display: flex; gap: 10px; align-items: center; margin-bottom: 6px; }}
    button {{
      border: 1px solid var(--head);
      background: white;
      color: var(--head);
      border-radius: 4px;
      padding: 4px 10px;
      cursor: pointer;
      font: inherit;
    }}
    .status {{ color: var(--muted); font-size: 13px; }}
    @media print {{
      body {{ max-width: none; padding: 0; }}
      .table-tools {{ display: none; }}
      section {{ break-inside: avoid; }}
      tr.best td {{ font-weight: 700; }}
    }}
  </style>
</head>
<body>
  <h1>Teacher and student metrics</h1>
  <p class="lead">
    Each dataset uses the teacher with the highest test macro-F1.
    LightGBM, Random Forest, and XGBoost learn from that teacher by soft-label expansion at temperature 2.
    The Light MLP learns by temperature-scaled KL divergence on the teacher logits.
    Highlighted rows are the selected teacher, or the student with the highest test macro-F1.
    The false-alarm rate is the percentage of benign test flows predicted as an attack.
    Open this file in a browser and use Copy table, or open it in Word and copy a table into the report.
  </p>
  {body}
  <script>
    function copyTable(id) {{
      const table = document.getElementById(id);
      const status = document.getElementById(id + "-status");
      const range = document.createRange();
      range.selectNode(table);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      let ok = false;
      try {{ ok = document.execCommand("copy"); }} catch (err) {{ ok = false; }}
      selection.removeAllRanges();
      status.textContent = ok ? "Copied. Paste it into the report." : "Select the table and copy it manually.";
    }}
  </script>
</body>
</html>
"""
    OUT.write_text(document, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
