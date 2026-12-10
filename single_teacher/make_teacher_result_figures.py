"""PPT figures for the MobileNet / 1D CNN / MR MLP teacher comparison.

Reads teacher_results/teacher_comparison_summary.csv and
teacher_results/best_teacher_per_dataset.csv, then writes 16:9 PNGs to
ppt_figures/. The selected teacher on each dataset is the uploaded winner
(highest test macro-F1).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "teacher_results" / "teacher_comparison_summary.csv"
BEST = ROOT / "teacher_results" / "best_teacher_per_dataset.csv"
OUT = ROOT / "ppt_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

C_BLUE = "#1f4e79"
C_TEAL = "#2a9d8f"
C_ORANGE = "#e76f51"
C_GREEN = "#2e7d32"
C_LIGHT = "#edf2f7"
C_WIN = "#e8f5e9"

DATASETS = ["Bot-IoT", "CIC-IIoT-2025", "IoT-23", "N-BaIoT"]
MODELS = ["MobileNet", "1D CNN", "MR MLP"]
COLORS = {"MobileNet": C_BLUE, "1D CNN": C_TEAL, "MR MLP": C_ORANGE}


def load():
    df = pd.read_csv(SUMMARY)
    best = pd.read_csv(BEST)
    df["dataset_label"] = df["dataset"].map({
        "botiot": "Bot-IoT",
        "cic": "CIC-IIoT-2025",
        "iot23": "IoT-23",
        "nbaiot": "N-BaIoT",
    })
    df["model_label"] = df["model"].map({
        "mobilenet": "MobileNet",
        "cnn1d": "1D CNN",
        "mrmlp": "MR MLP",
    })
    best["dataset_label"] = best["dataset"].map({
        "botiot": "Bot-IoT",
        "cic": "CIC-IIoT-2025",
        "iot23": "IoT-23",
        "nbaiot": "N-BaIoT",
    })
    best["model_label"] = best["model"].map({
        "mobilenet": "MobileNet",
        "cnn1d": "1D CNN",
        "mrmlp": "MR MLP",
    })
    if df[["dataset_label", "model_label"]].isna().any().any():
        raise ValueError("Unexpected dataset or model name in the teacher summary.")
    winners = {
        row.dataset_label: row.model_label
        for row in best.itertuples(index=False)
    }
    return df, best, winners


def value(df, dataset, model, column):
    hit = df[(df.dataset_label == dataset) & (df.model_label == model)]
    if hit.empty:
        raise KeyError(f"Missing {dataset} / {model}")
    return hit.iloc[0][column]


def style_table(table):
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(C_BLUE)
            cell.set_text_props(color="white", fontweight="bold", ha="center")
        else:
            cell.set_facecolor("white" if r % 2 else "#f7fafc")
            cell.set_text_props(ha="center")


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def grouped_bars(ax, df, column, ylabel, title, scale=1.0, fmt="{:.3f}", ylim=None):
    x = np.arange(len(DATASETS))
    width = 0.25
    for i, model in enumerate(MODELS):
        vals = [float(value(df, d, model, column)) * scale for d in DATASETS]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=COLORS[model])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    clean_axes(ax)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.18)


def fig_overview(df, winners):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("Teacher Models — Results Overview", fontsize=18, fontweight="bold", y=0.98)

    cards = [
        (12.5, "4 Datasets", "Bot-IoT · CIC-IIoT\nIoT-23 · N-BaIoT"),
        (37.5, "3 Teachers", "MobileNet\n1D CNN · MR MLP"),
        (62.5, "12 Runs", "100k train rows\n15 epochs · GPU T4"),
        (87.5, "Selection", "Best test macro-F1\nper dataset"),
    ]
    for x, title, sub in cards:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - 10, 78), 20, 16,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=C_LIGHT, edgecolor=C_BLUE, linewidth=1.4,
        ))
        ax.text(x, 89, title, ha="center", va="center", fontsize=11, fontweight="bold", color=C_BLUE)
        ax.text(x, 82.5, sub, ha="center", va="center", fontsize=8, color="#444444")

    order = {"Bot-IoT": 0, "CIC-IIoT-2025": 1, "IoT-23": 2, "N-BaIoT": 3}
    model_order = {"MobileNet": 0, "1D CNN": 1, "MR MLP": 2}
    show = df.copy()
    show["_d"] = show["dataset_label"].map(order)
    show["_m"] = show["model_label"].map(model_order)
    show = show.sort_values(["_d", "_m"])
    rows = []
    for _, r in show.iterrows():
        rows.append([
            r["dataset_label"],
            r["model_label"],
            f"{r['test_accuracy'] * 100:.2f}%",
            f"{r['test_f1_macro']:.4f}",
            f"{r['test_false_alarm_rate'] * 100:.3f}%",
            f"{int(r['params']):,}",
            f"{r['model_size_mb']:.2f}",
            f"{r['inference_ms_per_sample']:.4f}",
        ])
    table = ax.table(
        cellText=rows,
        colLabels=["Dataset", "Model", "Accuracy", "Macro-F1", "False alarm", "Params", "MB", "ms / sample"],
        loc="center",
        cellLoc="center",
        bbox=[0.02, 0.08, 0.96, 0.64],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    style_table(table)
    for (r, c), cell in table.get_celld().items():
        cell.set_height(0.072)
        if r > 0 and rows[r - 1][1] == winners[rows[r - 1][0]]:
            cell.set_facecolor(C_WIN)
    ax.text(
        50, 3.2,
        "Green rows are the selected teacher for that dataset (highest test macro-F1). "
        "False alarm rate = benign flows predicted as an attack.",
        ha="center", fontsize=9, style="italic", color="#333333",
    )
    return fig


def fig_macro_f1(df):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Test Macro-F1 by Dataset and Teacher", fontsize=18, fontweight="bold", y=0.98)
    grouped_bars(
        ax, df, "test_f1_macro", "Test macro-F1",
        "Higher is better. Axis starts at 0.88 so gaps stay visible.",
        fmt="{:.3f}", ylim=(0.88, 1.08),
    )
    fig.text(
        0.5, 0.02,
        "1D CNN leads on Bot-IoT. MobileNet leads on CIC-IIoT-2025, IoT-23, and N-BaIoT.",
        ha="center", fontsize=10, style="italic",
    )
    return fig


def fig_false_alarm(df):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Test False Alarm Rate", fontsize=18, fontweight="bold", y=0.98)
    grouped_bars(
        ax, df, "test_false_alarm_rate", "False alarm rate (%)",
        "Share of benign test rows predicted as an attack. Lower is better.",
        scale=100.0, fmt="{:.2f}", ylim=(0, 3.1),
    )
    fig.text(
        0.5, 0.02,
        "Bot-IoT is 0% for every teacher. On CIC-IIoT-2025, 1D CNN has the lowest false alarm rate, "
        "while MobileNet has the highest macro-F1.",
        ha="center", fontsize=10, style="italic",
    )
    return fig


def fig_efficiency(df):
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 7.5))
    fig.suptitle("Model Cost — Parameters, File Size, and Inference Time", fontsize=18, fontweight="bold", y=0.98)
    specs = [
        ("params", 1 / 1000, "Parameters (thousands)", "Fewer parameters"),
        ("model_size_mb", 1.0, "Checkpoint size (MB)", "Smaller file"),
        ("inference_ms_per_sample", 1.0, "Inference (ms / sample)", "Faster forward pass"),
    ]
    x = np.arange(len(DATASETS))
    width = 0.25
    for ax, (column, scale, ylabel, subtitle) in zip(axes, specs):
        for i, model in enumerate(MODELS):
            vals = [float(value(df, d, model, column)) * scale for d in DATASETS]
            ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
        ax.set_xticks(x)
        ax.set_xticklabels(["Bot-IoT", "CIC", "IoT-23", "N-BaIoT"])
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        clean_axes(ax)
        ymax = max(float(value(df, d, m, column)) * scale for d in DATASETS for m in MODELS)
        ax.set_ylim(0, ymax * 1.35)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(
        0.5, 0.02,
        "MR MLP has the most parameters and the largest file, and the shortest inference time. "
        "MobileNet is the smallest model and the slowest of the three.",
        ha="center", fontsize=10, style="italic",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    return fig


def fig_selected(df, best):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("Selected Teacher for Each Dataset", fontsize=18, fontweight="bold", y=0.98)

    positions = [(25, 55), (75, 55), (25, 18), (75, 18)]
    for (cx, cy), dataset in zip(positions, DATASETS):
        row = best[best.dataset_label == dataset].iloc[0]
        others = df[df.dataset_label == dataset].sort_values(
            ["test_f1_macro", "test_accuracy", "params"],
            ascending=[False, False, True],
        )
        runner = others.iloc[1]
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - 22, cy - 12), 44, 30,
            boxstyle="round,pad=0.4,rounding_size=1.4",
            facecolor=C_WIN, edgecolor=C_GREEN, linewidth=1.8,
        ))
        ax.text(cx, cy + 13, dataset, ha="center", va="center", fontsize=12, fontweight="bold", color=C_BLUE)
        ax.text(cx, cy + 8, row.model_label, ha="center", va="center", fontsize=14, fontweight="bold", color=C_GREEN)
        ax.text(
            cx, cy + 2.2,
            f"Macro-F1  {row.test_f1_macro:.4f}    Accuracy  {row.test_accuracy * 100:.2f}%",
            ha="center", va="center", fontsize=9,
        )
        ax.text(
            cx, cy - 2.2,
            f"False alarm  {row.test_false_alarm_rate * 100:.3f}%    "
            f"({int(row.test_false_alarms)} / {int(row.test_benign_support)} benign)",
            ha="center", va="center", fontsize=9,
        )
        ax.text(
            cx, cy - 6.4,
            f"{int(row.params):,} params    {row.model_size_mb:.2f} MB    "
            f"{row.inference_ms_per_sample:.4f} ms/sample",
            ha="center", va="center", fontsize=9,
        )
        ax.text(
            cx, cy - 10,
            f"Runner-up: {runner.model_label}  (macro-F1 {runner.test_f1_macro:.4f})",
            ha="center", va="center", fontsize=8, color="#555555",
        )
    return fig


def fig_winner_metrics(best):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.axis("off")
    fig.suptitle("Selected Teachers — Metrics Used for the Student Stage", fontsize=18, fontweight="bold", y=0.98)
    rows = []
    for dataset in DATASETS:
        r = best[best.dataset_label == dataset].iloc[0]
        rows.append([
            dataset,
            r.model_label,
            f"{r.test_accuracy * 100:.2f}%",
            f"{r.test_precision_macro:.4f}",
            f"{r.test_recall_macro:.4f}",
            f"{r.test_f1_macro:.4f}",
            f"{r.test_false_alarm_rate * 100:.3f}%",
            f"{int(r.params):,}",
            f"{r.model_size_mb:.2f}",
            f"{r.inference_ms_per_sample:.4f}",
        ])
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Dataset", "Teacher", "Accuracy", "Precision", "Recall",
            "Macro-F1", "False alarm", "Params", "MB", "ms",
        ],
        loc="center",
        cellLoc="center",
        bbox=[0.02, 0.38, 0.96, 0.42],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    style_table(table)
    for (r, c), cell in table.get_celld().items():
        cell.set_height(0.16)
        if r > 0:
            cell.set_facecolor(C_WIN)
    ax.text(
        0.5, 0.22,
        "These four checkpoints are the teachers for knowledge distillation.\n"
        "Macro-F1 treats every class equally. False alarm rate is reported separately\n"
        "and was not the selection rule.",
        transform=ax.transAxes, ha="center", va="center", fontsize=12,
        bbox=dict(boxstyle="round,pad=0.6", facecolor=C_LIGHT, edgecolor=C_BLUE),
    )
    return fig


def main():
    if not SUMMARY.exists():
        raise FileNotFoundError(SUMMARY)
    df, best, winners = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    for old in OUT.glob("**/*.png"):
        old.unlink()

    figures = [
        ("01_overview.png", fig_overview(df, winners)),
        ("02_test_macro_f1.png", fig_macro_f1(df)),
        ("03_false_alarm_rate.png", fig_false_alarm(df)),
        ("04_model_cost.png", fig_efficiency(df)),
        ("05_selected_teachers.png", fig_selected(df, best)),
        ("06_selected_teacher_metrics.png", fig_winner_metrics(best)),
    ]
    for name, fig in figures:
        path = OUT / name
        fig.savefig(path)
        plt.close(fig)
        print(f"saved {path} ({path.stat().st_size} bytes)")
    print(f"\n{len(figures)} figures in {OUT}")


if __name__ == "__main__":
    main()
