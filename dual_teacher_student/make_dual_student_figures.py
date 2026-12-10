"""Graphs and a report page for students distilled from the best dual teachers.

Reads dual_student_results/ and, for comparison, student_results/ from the
single-teacher experiment. Writes PNGs to dual_student_results/figures/ and
dual_student_report.html.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "single_teacher_student"))

import make_student_figures as figs

RESULT_ROOT = HERE / "dual_student_results"
SINGLE_SUMMARY = PROJECT / "single_teacher_student" / "student_results" / "student_comparison_summary.csv"
DUAL_BEST = PROJECT / "dual_teacher" / "dual_teacher_results" / "best_dual_teacher_per_dataset.csv"
REPORT = HERE / "dual_student_report.html"

figs.RESULT_ROOT = RESULT_ROOT
figs.OUT = RESULT_ROOT / "figures"
figs.TEACHER_BEST = DUAL_BEST

DATASETS = figs.DATASETS
STUDENTS = figs.STUDENTS
DATASET_LABEL = figs.DATASET_LABEL
STUDENT_LABEL = figs.STUDENT_LABEL
STUDENT_COLOR = figs.STUDENT_COLOR


def esc(value) -> str:
    return html.escape(str(value))


def far_text(rate) -> str:
    percent = float(rate) * 100.0
    if percent == 0:
        return "0"
    if percent < 0.01:
        return f"{percent:.4f}"
    return f"{percent:.3f}"


def signed(value) -> str:
    number = float(value)
    text = f"{number:.4f}"
    return text if number < 0 else f"+{text}"


def comparison_chart(dual: pd.DataFrame, single: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Change in Test Macro-F1 when the Student Uses the Dual Teacher", fontsize=18, fontweight="bold", y=0.98)
    x = np.arange(len(DATASETS))
    width = 0.18
    for i, student in enumerate(STUDENTS):
        deltas = []
        for dataset in DATASETS:
            drow = dual[(dual.dataset == dataset) & (dual.student == student)]
            srow = single[(single.dataset == dataset) & (single.student == student)]
            if drow.empty or srow.empty:
                deltas.append(np.nan)
            else:
                deltas.append(float(drow.test_f1_macro.iloc[0]) - float(srow.test_f1_macro.iloc[0]))
        offset = (i - (len(STUDENTS) - 1) / 2) * width
        ax.bar(x + offset, deltas, width, label=STUDENT_LABEL[student], color=STUDENT_COLOR[student])
    ax.axhline(0, color="#666666", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABEL[d] for d in DATASETS])
    ax.set_ylabel("Dual-teacher student minus single-teacher student")
    figs.clean(ax)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.text(
        0.5, 0.02,
        "Positive means the student trained from the dual teacher has a higher test macro-F1.",
        ha="center", fontsize=10, style="italic",
    )
    figs.save(fig, "summary_vs_single_teacher_students.png")


def html_table(table_id, caption, headers, rows, note):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for cells, kind in rows:
        attr = f' class="{kind}"' if kind else ""
        tds = []
        for i, cell in enumerate(cells):
            cls = "" if i == 0 else ' class="num"'
            tds.append(f"<td{cls}>{esc(cell)}</td>")
        body.append(f"<tr{attr}>{''.join(tds)}</tr>")
    return f"""
<section>
  <div class="tools"><button type="button" onclick="copyTable('{table_id}')">Copy table</button>
  <span id="{table_id}-status"></span></div>
  <table id="{table_id}"><caption>{esc(caption)}</caption>
  <thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
  <p class="note">{note}</p>
</section>
"""


def embed(name: str) -> str:
    path = figs.OUT / name
    if not path.exists():
        return ""
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img alt="{esc(name)}" src="data:image/png;base64,{raw}"></figure>'


def build_report(dual: pd.DataFrame, single: pd.DataFrame, teachers: pd.DataFrame):
    detail_rows = []
    compare_rows = []
    best_rows = []
    for dataset in DATASETS:
        block = dual[dual.dataset == dataset]
        winner = block.loc[block.test_f1_macro.idxmax()]
        teacher = teachers[teachers.dataset == dataset].iloc[0]
        for student in STUDENTS:
            row = block[block.student == student].iloc[0]
            srow = single[(single.dataset == dataset) & (single.student == student)]
            single_f1 = float(srow.test_f1_macro.iloc[0]) if not srow.empty else float("nan")
            kind = "best" if student == winner.student else ""
            detail_rows.append(([
                DATASET_LABEL[dataset],
                STUDENT_LABEL[student],
                row.teacher,
                f"{row.test_f1_macro:.4f}",
                f"{row.test_balanced_accuracy:.4f}",
                f"{row.val_balanced_accuracy:.4f}",
                f"{row.test_accuracy:.4f}",
                f"{row.test_precision_macro:.4f}",
                f"{row.test_recall_macro:.4f}",
                far_text(row.test_false_alarm_rate),
                f"{row.roc_auc_macro:.4f}",
                f"{row.average_precision_macro:.4f}",
                f"{int(row.n_trees_or_params):,}",
                f"{row.model_size_mb:.3f}",
                f"{row.inference_ms_per_sample:.5f}",
            ], kind))
            compare_rows.append(([
                DATASET_LABEL[dataset],
                STUDENT_LABEL[student],
                f"{single_f1:.4f}",
                f"{row.test_f1_macro:.4f}",
                signed(float(row.test_f1_macro) - single_f1),
                f"{float(srow.test_balanced_accuracy.iloc[0]):.4f}" if not srow.empty else "",
                f"{row.test_balanced_accuracy:.4f}",
                far_text(srow.test_false_alarm_rate.iloc[0]) if not srow.empty else "",
                far_text(row.test_false_alarm_rate),
            ], kind))
        single_block = single[single.dataset == dataset]
        single_best = single_block.loc[single_block.test_f1_macro.idxmax()]
        best_rows.append(([
            DATASET_LABEL[dataset],
            teacher.pair_label,
            f"{teacher.test_f1_macro:.4f}",
            far_text(teacher.test_false_alarm_rate),
            STUDENT_LABEL[winner.student],
            f"{winner.test_f1_macro:.4f}",
            signed(float(winner.test_f1_macro) - float(teacher.test_f1_macro)),
            f"{winner.test_balanced_accuracy:.4f}",
            f"{winner.val_balanced_accuracy:.4f}",
            far_text(winner.test_false_alarm_rate),
            f"{winner.roc_auc_macro:.4f}",
            STUDENT_LABEL[single_best.student],
            f"{single_best.test_f1_macro:.4f}",
            signed(float(winner.test_f1_macro) - float(single_best.test_f1_macro)),
        ], "best"))

    sections = [
        html_table(
            "best",
            "Table 1. Best student trained from each dual teacher.",
            ["Dataset", "Dual teacher", "Teacher macro-F1", "Teacher FAR (%)", "Best student",
             "Student macro-F1", "Change vs teacher", "Balanced accuracy", "Val. balanced accuracy",
             "Student FAR (%)", "ROC-AUC", "Best single-teacher student", "That student's macro-F1",
             "Change vs that student"],
            best_rows,
            "Change vs teacher is the dual-teacher student's test macro-F1 minus the dual teacher's test macro-F1. "
            "The last two columns compare this student with the best student from the single-teacher experiment on the same dataset.",
        ),
        embed("summary_macro_f1.png"),
        embed("summary_vs_single_teacher_students.png"),
        html_table(
            "students",
            "Table 2. All 16 students trained from the dual teachers.",
            ["Dataset", "Student", "Dual teacher", "Macro-F1", "Balanced accuracy", "Val. balanced accuracy",
             "Accuracy", "Macro precision", "Macro recall", "FAR (%)", "ROC-AUC", "Average precision",
             "Trees or parameters", "Size (MB)", "Inference (ms)"],
            detail_rows,
            "Highlighted rows have the highest test macro-F1 among the four students on that dataset. "
            "LightGBM's tree count includes one tree per class at each boosting round. "
            "Tree students use soft-label expansion. The Light MLP uses temperature-scaled KL divergence.",
        ),
        embed("summary_balanced_accuracy.png"),
        embed("summary_val_balanced_accuracy.png"),
        html_table(
            "versus",
            "Table 3. Dual-teacher students against the same students trained from one teacher.",
            ["Dataset", "Student", "Single-teacher macro-F1", "Dual-teacher macro-F1", "Change",
             "Single balanced accuracy", "Dual balanced accuracy", "Single FAR (%)", "Dual FAR (%)"],
            compare_rows,
            "Both students use the same architecture and the same frozen test split. "
            "Only the teacher that produced the soft labels changed.",
        ),
    ]
    body = "\n".join(sections)
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Dual-teacher student metrics</title>
  <style>
    body {{ margin: 0 auto; max-width: 1280px; padding: 32px 28px 64px; color: #1c2430;
            font-family: "Segoe UI", Calibri, Arial, sans-serif; line-height: 1.45; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .lead {{ max-width: 980px; color: #5c6770; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    caption {{ caption-side: top; text-align: left; font-weight: 700; font-size: 16px; margin: 0 0 8px; }}
    th, td {{ border: 1px solid #d5dbe3; padding: 6px 8px; }}
    th {{ background: #1f4e79; color: white; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr.best td {{ background: #e7f4ea; font-weight: 650; }}
    .note {{ color: #5c6770; font-size: 13px; }}
    img {{ width: 100%; height: auto; }}
    button {{ border: 1px solid #1f4e79; background: white; color: #1f4e79; border-radius: 4px; padding: 4px 10px; }}
    section {{ margin: 0 0 28px; }}
    @media print {{ .tools {{ display: none; }} }}
  </style>
</head>
<body>
  <h1>Students trained from the best dual teacher</h1>
  <p class="lead">
    LightGBM, Random Forest, XGBoost, and the Light MLP were distilled from the selected dual teacher on each dataset.
    Confusion matrices, ROC curves, precision-recall curves, and permutation-importance charts for every student
    are in dual_student_results/figures. Copy a table into the report, or insert the PNGs into the slides.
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
      status.textContent = ok ? "Copied." : "Select the table and copy it manually.";
    }}
  </script>
</body>
</html>
"""
    REPORT.write_text(document, encoding="utf-8")
    print("report", REPORT)


def main():
    records = figs.load_metrics()
    figs.summary_bars(
        records, "test_f1_macro", "Test macro-F1",
        "Dual-Teacher Students — Test Macro-F1",
        "summary_macro_f1.png", teacher_column="test_f1_macro", annotate=False,
        ylim=(0.78, 1.06),
    )
    figs.summary_bars(
        records, "test_balanced_accuracy", "Test balanced accuracy",
        "Dual-Teacher Students — Test Balanced Accuracy",
        "summary_balanced_accuracy.png",
    )
    figs.summary_bars(
        records, "val_balanced_accuracy", "Validation balanced accuracy",
        "Dual-Teacher Students — Validation Balanced Accuracy",
        "summary_val_balanced_accuracy.png",
    )
    for record in records:
        figs.plot_confusion(record)
        npz = record["_path"] / "predictions.npz"
        if npz.exists():
            packed = np.load(npz)
            figs.plot_roc(record, packed["y_test"], packed["proba"])
            figs.plot_pr(record, packed["y_test"], packed["proba"])
        figs.plot_explain(record)

    dual = pd.read_csv(RESULT_ROOT / "student_comparison_summary.csv")
    single = pd.read_csv(SINGLE_SUMMARY)
    teachers = pd.read_csv(DUAL_BEST)
    comparison_chart(dual, single)
    build_report(dual, single, teachers)
    print(f"Figures in {figs.OUT}")


if __name__ == "__main__":
    main()
