"""PPT figures and a report page for the dual-teacher experiment.

Reads dual_teacher_results/ and the experiment-1 file
teacher_results/best_teacher_per_dataset.csv.

Writes 16:9 PNGs to dual_ppt_figures/ and a self-contained
dual_teacher_report.html with the same figures and copyable tables.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SUMMARY = ROOT / "dual_teacher_results" / "dual_teacher_comparison_summary.csv"
BEST = ROOT / "dual_teacher_results" / "best_dual_teacher_per_dataset.csv"
SINGLE = PROJECT / "single_teacher" / "teacher_results" / "best_teacher_per_dataset.csv"
OUT = ROOT / "dual_ppt_figures"
REPORT = ROOT / "dual_teacher_report.html"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

C_BLUE = "#1f4e79"
C_TEAL = "#2a9d8f"
C_ORANGE = "#e76f51"
C_GREEN = "#2e7d32"
C_GOLD = "#c48a12"
C_LIGHT = "#edf2f7"
C_WIN = "#e8f5e9"

DATASETS = ["botiot", "cic", "iot23", "nbaiot"]
PAIRS = ["mobilenet_cnn1d", "mobilenet_mrmlp", "cnn1d_mrmlp"]
DATASET_LABEL = {
    "botiot": "Bot-IoT",
    "cic": "CIC-IIoT-2025",
    "iot23": "IoT-23",
    "nbaiot": "N-BaIoT",
}
PAIR_LABEL = {
    "mobilenet_cnn1d": "MobileNet + 1D CNN",
    "mobilenet_mrmlp": "MobileNet + MR-MLP",
    "cnn1d_mrmlp": "1D CNN + MR-MLP",
}
MEMBER_LABEL = {"mobilenet": "MobileNet1D", "cnn1d": "1D CNN", "mrmlp": "MR-MLP"}
SINGLE_LABEL = {"mobilenet": "MobileNet1D", "cnn1d": "1D CNN", "mrmlp": "MR-MLP"}
COLORS = {
    "MobileNet + 1D CNN": C_BLUE,
    "MobileNet + MR-MLP": C_TEAL,
    "1D CNN + MR-MLP": C_ORANGE,
}


def load():
    df = pd.read_csv(SUMMARY)
    best = pd.read_csv(BEST)
    single = pd.read_csv(SINGLE)
    for frame in (df, best):
        frame["dataset_label"] = frame["dataset"].map(DATASET_LABEL)
        frame["pair_short"] = frame["pair"].map(PAIR_LABEL)
    single["dataset_label"] = single["dataset"].map(DATASET_LABEL)
    single["model_label"] = single["model"].map(SINGLE_LABEL)
    if df["pair_short"].isna().any() or df["dataset_label"].isna().any():
        raise ValueError("Unexpected dataset or pair name in the dual-teacher summary.")
    winners = {row.dataset: row.pair for row in best.itertuples(index=False)}
    return df, best, single, winners


def pair_row(df, dataset, pair):
    hit = df[(df.dataset == dataset) & (df.pair == pair)]
    if hit.empty:
        raise KeyError(f"Missing {dataset} / {pair}")
    return hit.iloc[0]


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_table(table, win_rows=()):
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor(C_BLUE)
            cell.set_text_props(color="white", fontweight="bold", ha="center")
        else:
            cell.set_facecolor(C_WIN if r in win_rows else ("white" if r % 2 else "#f7fafc"))
            cell.set_text_props(ha="center")


def far_text(rate):
    percent = float(rate) * 100.0
    if percent == 0:
        return "0"
    if percent < 0.01:
        return f"{percent:.4f}%"
    return f"{percent:.3f}%"


def mix_text(row):
    return f"{float(row.mix_weight_a):.1f} / {float(row.mix_weight_b):.1f}"


def stronger_member(row):
    a = float(row.teacher_a_test_f1_macro)
    b = float(row.teacher_b_test_f1_macro)
    if a >= b:
        return MEMBER_LABEL[row.model_a], a
    return MEMBER_LABEL[row.model_b], b


def fig_overview(df, winners):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("Dual Teachers — Results Overview", fontsize=18, fontweight="bold", y=0.98)
    cards = [
        (12.5, "4 Datasets", "Bot-IoT · CIC-IIoT\nIoT-23 · N-BaIoT"),
        (37.5, "3 Pairs", "MobileNet + 1D CNN\nMobileNet + MR-MLP\n1D CNN + MR-MLP"),
        (62.5, "12 Dual teachers", "Logit mix\nweight fit on validation"),
        (87.5, "Selection", "Best test macro-F1\nthen accuracy, then size"),
    ]
    for x, title, sub in cards:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - 10, 76), 20, 18,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=C_LIGHT, edgecolor=C_BLUE, linewidth=1.4,
        ))
        ax.text(x, 89.5, title, ha="center", va="center", fontsize=11, fontweight="bold", color=C_BLUE)
        ax.text(x, 82.2, sub, ha="center", va="center", fontsize=8, color="#444444")

    rows, win_rows = [], []
    for i, dataset in enumerate(DATASETS):
        for pair in PAIRS:
            r = pair_row(df, dataset, pair)
            rows.append([
                DATASET_LABEL[dataset],
                PAIR_LABEL[pair],
                mix_text(r),
                f"{r.test_accuracy * 100:.2f}%",
                f"{r.test_f1_macro:.4f}",
                far_text(r.test_false_alarm_rate),
                f"{int(r.params):,}",
                f"{r.model_size_mb:.2f}",
                f"{r.inference_ms_per_sample:.5f}",
            ])
            if winners[dataset] == pair:
                win_rows.append(len(rows))
    table = ax.table(
        cellText=rows,
        colLabels=["Dataset", "Pair", "Mix", "Accuracy", "Macro-F1", "False alarm", "Params", "MB", "ms / sample"],
        loc="center", cellLoc="center", bbox=[0.01, 0.06, 0.98, 0.66],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    style_table(table, win_rows)
    ax.text(
        50, 2.4,
        "Green rows are the selected dual teacher. Mix is the validation weight on the first / second teacher. "
        "False alarm rate = benign flows predicted as an attack.",
        ha="center", fontsize=9, style="italic", color="#333333",
    )
    return fig


def grouped(ax, df, column, ylabel, scale=1.0, ylim=None):
    x = np.arange(len(DATASETS))
    width = 0.24
    for i, pair in enumerate(PAIRS):
        vals = [float(pair_row(df, d, pair)[column]) * scale for d in DATASETS]
        ax.bar(x + (i - 1) * width, vals, width, label=PAIR_LABEL[pair], color=COLORS[PAIR_LABEL[pair]])
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABEL[d] for d in DATASETS])
    ax.set_ylabel(ylabel)
    clean(ax)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))


def fig_macro_f1(df):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Test Macro-F1 of Every Dual Teacher", fontsize=18, fontweight="bold", y=0.98)
    grouped(ax, df, "test_f1_macro", "Test macro-F1", ylim=(0.88, 1.05))
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig


def fig_false_alarm(df):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Test False Alarm Rate of Every Dual Teacher", fontsize=18, fontweight="bold", y=0.98)
    grouped(ax, df, "test_false_alarm_rate", "False alarm rate (%)", scale=100.0, ylim=(0, 3.2))
    fig.text(
        0.5, 0.02,
        "Bot-IoT and N-BaIoT are 0% for every pair. On CIC-IIoT-2025 the lowest rate is MobileNet + MR-MLP.",
        ha="center", fontsize=10, style="italic",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig


def fig_cost(df):
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 7.5))
    fig.suptitle("Dual-Teacher Cost — Parameters, File Size, and Inference Time", fontsize=18, fontweight="bold", y=0.98)
    specs = [
        ("params", 1 / 1000, "Parameters (thousands)"),
        ("model_size_mb", 1.0, "Checkpoint size (MB)"),
        ("inference_ms_per_sample", 1.0, "Inference (ms / sample)"),
    ]
    x = np.arange(len(DATASETS))
    width = 0.24
    for ax, (column, scale, ylabel) in zip(axes, specs):
        for i, pair in enumerate(PAIRS):
            vals = [float(pair_row(df, d, pair)[column]) * scale for d in DATASETS]
            ax.bar(
                x + (i - 1) * width, vals, width,
                label=PAIR_LABEL[pair], color=COLORS[PAIR_LABEL[pair]],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Bot-IoT", "CIC", "IoT-23", "N-BaIoT"])
        ax.set_ylabel(ylabel)
        clean(ax)
        ymax = max(float(pair_row(df, d, p)[column]) * scale for d in DATASETS for p in PAIRS)
        ax.set_ylim(0, ymax * 1.28)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(
        0.5, 0.02,
        "1D CNN + MR-MLP is the largest pair and the fastest. MobileNet + 1D CNN is the smallest and the slowest. "
        "A mix weight of 0 or 1 still stores and times both networks.",
        ha="center", fontsize=10, style="italic",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return fig


def fig_selected(df, best):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("Selected Dual Teacher for Each Dataset", fontsize=18, fontweight="bold", y=0.98)
    positions = [(25, 58), (75, 58), (25, 18), (75, 18)]
    for (cx, cy), dataset in zip(positions, DATASETS):
        row = best[best.dataset == dataset].iloc[0]
        others = df[df.dataset == dataset].sort_values(
            ["test_f1_macro", "test_accuracy", "params"],
            ascending=[False, False, True],
        )
        runner = others.iloc[1]
        member_name, member_f1 = stronger_member(row)
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - 22, cy - 14), 44, 32,
            boxstyle="round,pad=0.4,rounding_size=1.4",
            facecolor=C_WIN, edgecolor=C_GREEN, linewidth=1.8,
        ))
        ax.text(cx, cy + 14, DATASET_LABEL[dataset], ha="center", fontsize=12, fontweight="bold", color=C_BLUE)
        ax.text(cx, cy + 9.2, row.pair_short, ha="center", fontsize=13, fontweight="bold", color=C_GREEN)
        ax.text(cx, cy + 4.6, f"Mix weight  {mix_text(row)}", ha="center", fontsize=10)
        ax.text(
            cx, cy + 0.6,
            f"Macro-F1  {row.test_f1_macro:.4f}     Accuracy  {row.test_accuracy * 100:.2f}%",
            ha="center", fontsize=9,
        )
        ax.text(
            cx, cy - 3.2,
            f"False alarm  {far_text(row.test_false_alarm_rate)}    "
            f"({int(row.test_false_alarms):,} / {int(row.test_benign_support):,} benign)",
            ha="center", fontsize=9,
        )
        ax.text(
            cx, cy - 6.8,
            f"{int(row.params):,} params     {row.model_size_mb:.2f} MB     {row.inference_ms_per_sample:.5f} ms",
            ha="center", fontsize=9,
        )
        ax.text(
            cx, cy - 10.4,
            f"Best member this run: {member_name}  {member_f1:.4f}",
            ha="center", fontsize=8, color="#555555",
        )
        ax.text(
            cx, cy - 13.2,
            f"Runner-up: {PAIR_LABEL[runner.pair]}  {runner.test_f1_macro:.4f}",
            ha="center", fontsize=8, color="#555555",
        )
    return fig


def fig_selected_table(best):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.axis("off")
    fig.suptitle("Selected Dual Teachers — Metrics", fontsize=18, fontweight="bold", y=0.98)
    rows = []
    for dataset in DATASETS:
        r = best[best.dataset == dataset].iloc[0]
        _, member_f1 = stronger_member(r)
        rows.append([
            DATASET_LABEL[dataset],
            r.pair_short,
            mix_text(r),
            f"{r.test_accuracy * 100:.2f}%",
            f"{r.test_f1_macro:.4f}",
            f"{member_f1:.4f}",
            far_text(r.test_false_alarm_rate),
            f"{int(r.params):,}",
            f"{r.model_size_mb:.2f}",
            f"{r.inference_ms_per_sample:.5f}",
        ])
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Dataset", "Pair", "Mix", "Accuracy", "Macro-F1",
            "Member F1", "False alarm", "Params", "MB", "ms",
        ],
        loc="center", cellLoc="center", bbox=[0.02, 0.46, 0.96, 0.36],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    style_table(table, win_rows=set(range(1, 5)))
    widths = [0.13, 0.18, 0.08, 0.09, 0.09, 0.10, 0.10, 0.10, 0.06, 0.07]
    for col, width in enumerate(widths):
        for row_i in range(len(rows) + 1):
            table[row_i, col].set_width(width)
    ax.text(
        0.5, 0.24,
        "Macro-F1 is the selection rule. False alarm rate, parameter count,\n"
        "checkpoint size, and inference time are reported beside it.\n"
        "Best member is the higher test macro-F1 of the two teachers trained in this run.",
        transform=ax.transAxes, ha="center", va="center", fontsize=12,
        bbox=dict(boxstyle="round,pad=0.6", facecolor=C_LIGHT, edgecolor=C_BLUE),
    )
    return fig


def fig_vs_members(df, best):
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5))
    fig.suptitle("Selected Dual Teacher against Its Two Members", fontsize=18, fontweight="bold", y=0.98)
    for ax, dataset in zip(axes.ravel(), DATASETS):
        row = best[best.dataset == dataset].iloc[0]
        labels = [MEMBER_LABEL[row.model_a], MEMBER_LABEL[row.model_b], "Dual"]
        vals = [
            float(row.teacher_a_test_f1_macro),
            float(row.teacher_b_test_f1_macro),
            float(row.test_f1_macro),
        ]
        colors = [C_BLUE, C_TEAL, C_GREEN]
        bars = ax.bar(labels, vals, color=colors, width=0.72)
        span = max(vals) - min(vals)
        pad = max(span * 0.8, 0.002)
        ax.set_ylim(min(vals) - pad, max(vals) + pad * 2.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + pad * 0.15, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{DATASET_LABEL[dataset]}   ·   {row.pair_short}")
        ax.set_ylabel("Test macro-F1")
        clean(ax)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    return fig


def fig_vs_single(best, single):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.suptitle("Best Dual Teacher against the Experiment-1 Teacher", fontsize=18, fontweight="bold", y=0.98)
    x = np.arange(len(DATASETS))
    width = 0.34
    single_vals, dual_vals, deltas = [], [], []
    for dataset in DATASETS:
        s = single[single.dataset == dataset].iloc[0]
        d = best[best.dataset == dataset].iloc[0]
        single_vals.append(float(s.test_f1_macro))
        dual_vals.append(float(d.test_f1_macro))
        deltas.append(float(d.test_f1_macro) - float(s.test_f1_macro))
    ax.bar(x - width / 2, single_vals, width, label="Experiment-1 teacher", color=C_BLUE)
    ax.bar(x + width / 2, dual_vals, width, label="Best dual teacher", color=C_GREEN)
    for i, delta in enumerate(deltas):
        top = max(single_vals[i], dual_vals[i])
        ax.text(x[i], top + 0.004, f"{delta:+.4f}", ha="center", va="bottom", fontsize=10, color=C_GREEN if delta >= 0 else "#9b2c2c")
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABEL[d] for d in DATASETS])
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0.90, 1.045)
    clean(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.text(
        0.5, 0.02,
        "The number above each pair is the dual-teacher macro-F1 minus the experiment-1 teacher. "
        "CIC-IIoT-2025 is higher. Bot-IoT and IoT-23 are lower. N-BaIoT is unchanged.",
        ha="center", fontsize=10, style="italic",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig


def fig_weights(best):
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5))
    fig.suptitle("Validation Macro-F1 Used to Choose the Mix Weight", fontsize=18, fontweight="bold", y=0.98)
    for ax, dataset in zip(axes.ravel(), DATASETS):
        row = best[best.dataset == dataset].iloc[0]
        search = pd.read_csv(ROOT / "dual_teacher_results" / dataset / row.pair / "weight_search.csv")
        ax.plot(search.mix_weight_a, search.val_f1_macro, color=C_BLUE, marker="o", linewidth=1.8)
        chosen = float(row.mix_weight_a)
        y = float(search.loc[np.isclose(search.mix_weight_a, chosen), "val_f1_macro"].iloc[0])
        ax.scatter([chosen], [y], s=60, color=C_GREEN, zorder=3, label="Chosen weight")
        ax.axvline(chosen, color=C_GREEN, linestyle="dashed", linewidth=1)
        vals = search.val_f1_macro.to_numpy()
        pad = max(float(vals.max() - vals.min()) * 0.35, 0.0003)
        ax.set_ylim(float(vals.min()) - pad, float(vals.max()) + pad)
        ax.set_xlim(-0.05, 1.05)
        ax.set_title(f"{DATASET_LABEL[dataset]}   ·   {row.pair_short}")
        ax.set_xlabel(f"Weight on {MEMBER_LABEL[row.model_a]}")
        ax.set_ylabel("Validation macro-F1")
        clean(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    return fig


def class_names(dataset, pair):
    path = ROOT / "dual_teacher_results" / dataset / pair / "dual_teacher.pt"
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    names = [str(n) for n in ckpt["class_names"]]
    del ckpt
    return names


def fig_confusion(dataset, pair, matrix, names):
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    cm = np.asarray(matrix, dtype=float)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{DATASET_LABEL[dataset]}  ·  {PAIR_LABEL[pair]}")
    fig.suptitle("Confusion Matrix — Selected Dual Teacher", fontsize=18, fontweight="bold", y=0.98)
    limit = cm.max() if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            ax.text(
                j, i, f"{value:,}", ha="center", va="center", fontsize=8 if len(names) > 4 else 10,
                color="white" if value > limit * 0.55 else "#1c2430",
            )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    return fig


def esc(value):
    return html.escape(str(value))


def html_table(table_id, caption, headers, rows, note):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for cells, kind in rows:
        attr = f' class="{kind}"' if kind else ""
        tds = "".join(f"<td class=\"num\">{esc(c)}</td>" if i else f"<td>{esc(c)}</td>" for i, c in enumerate(cells))
        body.append(f"<tr{attr}>{tds}</tr>")
    return f"""
<section>
  <div class="tools"><button type="button" onclick="copyTable('{table_id}')">Copy table</button>
  <span id="{table_id}-status"></span></div>
  <table id="{table_id}">
    <caption>{esc(caption)}</caption>
    <thead><tr>{head}</tr></thead>
    <tbody>{''.join(body)}</tbody>
  </table>
  <p class="note">{note}</p>
</section>
"""


def build_report(df, best, single, images):
    def img(name):
        raw = base64.b64encode((OUT / name).read_bytes()).decode("ascii")
        return f'<figure><img alt="{esc(name)}" src="data:image/png;base64,{raw}"></figure>'

    compare_rows = []
    for dataset in DATASETS:
        s = single[single.dataset == dataset].iloc[0]
        d = best[best.dataset == dataset].iloc[0]
        delta = float(d.test_f1_macro) - float(s.test_f1_macro)
        compare_rows.append(([
            DATASET_LABEL[dataset],
            SINGLE_LABEL[s.model],
            f"{s.test_f1_macro:.4f}",
            far_text(s.test_false_alarm_rate),
            f"{int(s.params):,}",
            f"{s.model_size_mb:.3f}",
            f"{s.inference_ms_per_sample:.5f}",
            PAIR_LABEL[d.pair],
            mix_text(d),
            f"{d.test_f1_macro:.4f}",
            far_text(d.test_false_alarm_rate),
            f"{int(d.params):,}",
            f"{d.model_size_mb:.3f}",
            f"{d.inference_ms_per_sample:.5f}",
            f"{delta:+.4f}",
        ], ""))

    all_rows = []
    for dataset in DATASETS:
        for pair in PAIRS:
            r = pair_row(df, dataset, pair)
            kind = "best" if pair == best[best.dataset == dataset].iloc[0].pair else ""
            all_rows.append(([
                DATASET_LABEL[dataset],
                PAIR_LABEL[pair],
                mix_text(r),
                f"{r.test_accuracy:.4f}",
                f"{r.test_precision_macro:.4f}",
                f"{r.test_recall_macro:.4f}",
                f"{r.test_f1_macro:.4f}",
                f"{r.val_f1_macro_best:.4f}",
                far_text(r.val_false_alarm_rate),
                far_text(r.test_false_alarm_rate),
                f"{int(r.test_false_alarms):,} / {int(r.test_benign_support):,}",
                f"{int(r.params):,}",
                f"{r.model_size_mb:.3f}",
                f"{r.inference_ms_per_sample:.5f}",
                f"{r.train_seconds:.1f}",
            ], kind))

    selected_rows = []
    for dataset in DATASETS:
        r = best[best.dataset == dataset].iloc[0]
        member_name, member_f1 = stronger_member(r)
        selected_rows.append(([
            DATASET_LABEL[dataset],
            r.pair_short,
            mix_text(r),
            f"{r.test_f1_macro:.4f}",
            f"{member_name} {member_f1:.4f}",
            f"{r.test_accuracy:.4f}",
            f"{r.test_precision_macro:.4f}",
            f"{r.test_recall_macro:.4f}",
            f"{r.val_f1_macro_best:.4f}",
            far_text(r.test_false_alarm_rate),
            f"{int(r.test_false_alarms):,} / {int(r.test_benign_support):,}",
            f"{int(r.params):,}",
            f"{r.model_size_mb:.3f}",
            f"{r.inference_ms_per_sample:.5f}",
        ], "best"))

    sections = [
        html_table(
            "compare",
            "Table 1. Best dual teacher against the experiment-1 teacher.",
            ["Dataset", "Exp. 1 teacher", "Exp. 1 macro-F1", "Exp. 1 FAR", "Exp. 1 params", "Exp. 1 MB", "Exp. 1 ms",
             "Dual pair", "Mix", "Dual macro-F1", "Dual FAR", "Dual params", "Dual MB", "Dual ms", "Change"],
            compare_rows,
            "Change is dual macro-F1 minus the experiment-1 teacher. "
            "The two runs were trained separately, so a dual member is not the same checkpoint as experiment 1. "
            "FAR is the percentage of benign test flows predicted as an attack.",
        ),
        img("08_dual_vs_experiment1.png"),
        html_table(
            "all-pairs",
            "Table 2. All 12 dual teachers.",
            ["Dataset", "Pair", "Mix", "Accuracy", "Macro precision", "Macro recall", "Macro-F1",
             "Val. macro-F1", "Val. FAR", "Test FAR", "False alarms", "Parameters", "Size (MB)",
             "Inference (ms)", "Train (s)"],
            all_rows,
            "Highlighted rows are the selected dual teacher: highest test macro-F1, then higher test accuracy, then fewer parameters. "
            "Train time is the sum of the two member teachers. Each member is trained once and reused in two pairs. "
            "Inference time always includes both networks, including when the mix weight is 0 or 1.",
        ),
        img("01_overview.png"),
        img("02_test_macro_f1.png"),
        img("03_false_alarm_rate.png"),
        img("04_model_cost.png"),
        html_table(
            "selected",
            "Table 3. Selected dual teacher on each dataset.",
            ["Dataset", "Pair", "Mix", "Macro-F1", "Best member this run", "Accuracy", "Macro precision",
             "Macro recall", "Val. macro-F1", "Test FAR", "False alarms", "Parameters", "Size (MB)", "Inference (ms)"],
            selected_rows,
            "Best member is the higher test macro-F1 of the two teachers trained in this same run. "
            "On N-BaIoT the mix weight is 1.0 / 0.0, so the prediction is MobileNet1D alone.",
        ),
        img("05_selected_dual_teachers.png"),
        img("06_selected_metrics.png"),
        img("07_dual_vs_members.png"),
        img("09_validation_weights.png"),
    ]
    for dataset in DATASETS:
        sections.append(img(f"10_{dataset}_confusion.png"))

    gallery = "\n".join(sections)
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Dual-teacher metrics</title>
  <style>
    body {{ margin: 0 auto; max-width: 1280px; padding: 32px 28px 64px; color: #1c2430;
            font-family: "Segoe UI", Calibri, Arial, sans-serif; line-height: 1.45; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .lead {{ max-width: 980px; color: #5c6770; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
    caption {{ caption-side: top; text-align: left; font-weight: 700; font-size: 16px; margin: 0 0 8px; }}
    th, td {{ border: 1px solid #d5dbe3; padding: 6px 8px; }}
    th {{ background: #1f4e79; color: white; text-align: left; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr.best td {{ background: #e7f4ea; font-weight: 650; }}
    .note {{ color: #5c6770; font-size: 13px; }}
    figure {{ margin: 18px 0 28px; }}
    img {{ width: 100%; height: auto; }}
    button {{ border: 1px solid #1f4e79; background: white; color: #1f4e79; border-radius: 4px; padding: 4px 10px; cursor: pointer; }}
    section {{ margin-bottom: 28px; }}
    @media print {{ .tools {{ display: none; }} }}
  </style>
</head>
<body>
  <h1>Dual-teacher metrics</h1>
  <p class="lead">
    Each dual teacher is a pair of MobileNet1D, 1D CNN, and MR-MLP.
    The prediction is a weighted sum of the two logit vectors. The weight is chosen on the validation split.
    The selected pair has the highest test macro-F1.
    Slide images are also saved as separate PNGs in dual_ppt_figures.
    Copy a table into the report, or insert the PNGs into the slides.
  </p>
  {gallery}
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


def main():
    df, best, single, winners = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()

    figures = {
        "01_overview.png": fig_overview(df, winners),
        "02_test_macro_f1.png": fig_macro_f1(df),
        "03_false_alarm_rate.png": fig_false_alarm(df),
        "04_model_cost.png": fig_cost(df),
        "05_selected_dual_teachers.png": fig_selected(df, best),
        "06_selected_metrics.png": fig_selected_table(best),
        "07_dual_vs_members.png": fig_vs_members(df, best),
        "08_dual_vs_experiment1.png": fig_vs_single(best, single),
        "09_validation_weights.png": fig_weights(best),
    }
    for dataset in DATASETS:
        row = best[best.dataset == dataset].iloc[0]
        payload = json.loads((ROOT / "dual_teacher_results" / dataset / row.pair / "metrics.json").read_text(encoding="utf-8"))
        names = class_names(dataset, row.pair)
        figures[f"10_{dataset}_confusion.png"] = fig_confusion(dataset, row.pair, payload["confusion_matrix"], names)

    for name, fig in figures.items():
        path = OUT / name
        fig.savefig(path)
        plt.close(fig)
        print(f"saved {path}")
    build_report(df, best, single, figures)
    print(f"report {REPORT}")


if __name__ == "__main__":
    main()
