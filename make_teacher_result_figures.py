"""Generate PPT-ready figures for teacher-model results presentation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CSV = Path(r"C:\AI-IDS-Project\teacher_results\teacher_comparison_summary_all.csv")
OUT = Path(r"C:\AI-IDS-Project\ppt_figures\teacher_results")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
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
C_GOLD = "#e9c46a"
C_GREEN = "#2e7d32"
C_LIGHT = "#edf2f7"
C_GRAY = "#6c757d"

df = pd.read_csv(CSV)
df["dataset_label"] = df["dataset"].map({
    "botiot": "Bot-IoT",
    "cic": "CIC-IIoT-2025",
    "nbaiot": "N-BaIoT",
    "iot23": "IoT-23",
})
df["model_label"] = df["model"].map({
    "mobilenet": "MobileNet",
    "cnn1d": "1D CNN",
    "mrmld": "MRMLD",
})

datasets = ["Bot-IoT", "CIC-IIoT-2025", "N-BaIoT", "IoT-23"]
models = ["MobileNet", "1D CNN", "MRMLD"]
model_colors = {"MobileNet": C_BLUE, "1D CNN": C_TEAL, "MRMLD": C_ORANGE}

# average metrics
avg = df.groupby("model_label").agg(
    f1=("test_f1_macro", "mean"),
    acc=("test_accuracy", "mean"),
    params=("params", "mean"),
    latency=("latency_ms_per_sample", "mean"),
    train_s=("train_seconds", "mean"),
).reindex(models)


def style_table(table):
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor(C_BLUE)
            cell.set_text_props(color="white", fontweight="bold", ha="center")
        else:
            cell.set_facecolor("white" if r % 2 else "#f7fafc")


# ---------------------------------------------------------------------------
# FIG 1 — Overview status + decision
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.33, 7.5))
ax.axis("off")
fig.suptitle("Teacher Model Experiments — Overview & Final Decision", fontsize=18, fontweight="bold", y=0.97)

cards = [
    (14, "4 Datasets", "Bot-IoT · CIC\nN-BaIoT · IoT-23"),
    (38, "3 Teacher Models", "MobileNet\n1D CNN · MRMLD"),
    (62, "12 Experiments", "Equal train size\n100k per dataset"),
    (86, "Final Choice", "MobileNet\nas common teacher"),
]
for x, t, s in cards:
    ax.add_patch(mpatches.FancyBboxPatch(
        (x - 10, 0.62), 20, 0.28, transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=C_LIGHT, edgecolor=C_BLUE, linewidth=1.5,
    ))
# simpler card layout using axes coordinates via text boxes
ax.clear()
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.suptitle("Teacher Model Experiments — Overview & Final Decision", fontsize=18, fontweight="bold", y=0.97)

for x, t, s in [(12.5, "4 Datasets", "Bot-IoT · CIC\nN-BaIoT · IoT-23"),
                (37.5, "3 Teacher Models", "MobileNet\n1D CNN · MRMLD"),
                (62.5, "12 Experiments", "Train size 100k\nGPU (Kaggle T4)"),
                (87.5, "Final Choice", "MobileNet\ncommon teacher")]:
    ax.add_patch(mpatches.FancyBboxPatch(
        (x - 10, 68), 20, 24, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor=C_LIGHT, edgecolor=C_BLUE, linewidth=1.5,
    ))
    ax.text(x, 84, t, ha="center", va="center", fontsize=11, fontweight="bold", color=C_BLUE)
    ax.text(x, 74, s, ha="center", va="center", fontsize=9, color="#444")

# results table
rows = []
for _, r in df.sort_values(["dataset", "model"]).iterrows():
    rows.append([
        r["dataset_label"], r["model_label"],
        f"{r['test_accuracy']*100:.2f}%",
        f"{r['test_f1_macro']:.4f}",
        f"{int(r['params']):,}",
    ])
table = ax.table(
    cellText=rows,
    colLabels=["Dataset", "Model", "Test Acc", "Test macro-F1", "Params"],
    loc="center", cellLoc="center",
    bbox=[0.05, 0.08, 0.90, 0.52],
)
table.auto_set_font_size(False)
table.set_fontsize(8.5)
style_table(table)
for (r, c), cell in table.get_celld().items():
    cell.set_height(0.045 if r else 0.05)
    # highlight MobileNet rows
    if r > 0 and rows[r - 1][1] == "MobileNet":
        cell.set_facecolor("#e8f5e9")

ax.text(50, 2, "Decision: MobileNet selected as the common teacher for all 4 datasets (accuracy ≈ MRMLD, much lighter).",
        ha="center", fontsize=10, style="italic", color="#333")
p1 = OUT / "T1_overview_decision.png"
fig.savefig(p1)
plt.close(fig)
print("saved", p1)


# ---------------------------------------------------------------------------
# FIG 2 — Test macro-F1 comparison grouped bars
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.33, 7.5))
fig.suptitle("Test Macro-F1 Comparison Across Datasets", fontsize=18, fontweight="bold", y=0.98)

x = np.arange(len(datasets))
w = 0.25
for i, m in enumerate(models):
    vals = []
    for d in datasets:
        vals.append(float(df[(df.dataset_label == d) & (df.model_label == m)]["test_f1_macro"].iloc[0]))
    bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=model_colors[m])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylabel("Test macro-F1")
ax.set_ylim(0.88, 1.02)
ax.legend(frameon=False, loc="lower right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.axhline(avg.loc["MobileNet", "f1"], color=C_BLUE, linestyle="--", linewidth=1, alpha=0.7)
ax.text(3.45, avg.loc["MobileNet", "f1"] + 0.002, "MobileNet avg", color=C_BLUE, fontsize=8)
fig.text(0.5, 0.02, "Higher is better. MobileNet and MRMLD are close; 1D CNN drops on CIC and IoT-23.",
         ha="center", fontsize=10, style="italic")
p2 = OUT / "T2_test_f1_comparison.png"
fig.savefig(p2)
plt.close(fig)
print("saved", p2)


# ---------------------------------------------------------------------------
# FIG 3 — Accuracy + efficiency (params / latency)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
fig.suptitle("Accuracy vs Efficiency Trade-off", fontsize=18, fontweight="bold", y=0.98)

ax = axes[0]
x = np.arange(len(models))
acc_vals = [avg.loc[m, "acc"] * 100 for m in models]
f1_vals = [avg.loc[m, "f1"] for m in models]
b1 = ax.bar(x - 0.18, acc_vals, 0.35, label="Avg Test Acc (%)", color=C_BLUE)
b2 = ax.bar(x + 0.18, [v * 100 for v in f1_vals], 0.35, label="Avg macro-F1 (×100)", color=C_TEAL)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("Score")
ax.set_ylim(90, 100)
ax.set_title("Average detection performance")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}",
            ha="center", fontsize=8)

ax = axes[1]
params_k = [avg.loc[m, "params"] / 1000 for m in models]
lat = [avg.loc[m, "latency"] for m in models]
bars = ax.bar(models, params_k, color=[model_colors[m] for m in models])
ax.set_ylabel("Average parameters (thousands)")
ax.set_title("Model size (lower is better for IoT)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for b, p, l in zip(bars, params_k, lat):
    ax.text(b.get_x() + b.get_width() / 2, p + 8, f"{p:.0f}k\n{l:.3f} ms", ha="center", va="bottom", fontsize=9)

fig.text(0.5, 0.02,
         "Finding: MobileNet matches MRMLD accuracy with ~5× fewer parameters and much lower latency.",
         ha="center", fontsize=10, style="italic")
p3 = OUT / "T3_accuracy_vs_efficiency.png"
fig.savefig(p3)
plt.close(fig)
print("saved", p3)


# ---------------------------------------------------------------------------
# FIG 4 — Final decision slide
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.33, 7.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.suptitle("Final Decision: Selected Teacher Model", fontsize=18, fontweight="bold", y=0.97)

# winner card
ax.add_patch(mpatches.FancyBboxPatch(
    (20, 55), 60, 35, boxstyle="round,pad=0.4,rounding_size=2",
    facecolor="#e8f5e9", edgecolor=C_GREEN, linewidth=2.5,
))
ax.text(50, 80, "SELECTED TEACHER: MobileNet", ha="center", va="center",
        fontsize=18, fontweight="bold", color=C_GREEN)
ax.text(50, 68, "Common teacher architecture for all 4 IoT datasets",
        ha="center", va="center", fontsize=12, color="#333")
ax.text(50, 60, "Avg macro-F1 ≈ 0.958   |   ~134k params   |   Fast inference",
        ha="center", va="center", fontsize=11, color="#444")

# reason table
reason_rows = [
    ["Criteria", "MobileNet", "1D CNN", "MRMLD"],
    ["Avg accuracy", "High", "High", "High"],
    ["Avg macro-F1", "Best / tied", "Lower", "Best / tied"],
    ["Model size", "Smallest", "Medium", "Largest (~5×)"],
    ["Inference speed", "Fast", "Fastest", "Slowest"],
    ["Stability across datasets", "Strong", "Weak on CIC/IoT-23", "Strong"],
    ["Fits lightweight project goal", "Yes", "Partial", "No"],
]
table = ax.table(
    cellText=reason_rows[1:], colLabels=reason_rows[0],
    loc="center", cellLoc="center", bbox=[0.08, 0.08, 0.84, 0.42],
)
table.auto_set_font_size(False)
table.set_fontsize(10)
style_table(table)
for (r, c), cell in table.get_celld().items():
    cell.set_height(0.07 if r else 0.08)
    if c == 1 and r > 0:
        cell.set_facecolor("#e8f5e9")
        cell.set_text_props(fontweight="bold")

fig.text(0.5, 0.02,
         "Next step: Knowledge Distillation — transfer MobileNet teacher knowledge into a smaller student model.",
         ha="center", fontsize=10, style="italic", color="#333")
p4 = OUT / "T4_final_decision.png"
fig.savefig(p4)
plt.close(fig)
print("saved", p4)


# ---------------------------------------------------------------------------
# FIG 5 — Per-dataset best vs chosen MobileNet
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.33, 7.5))
ax.axis("off")
fig.suptitle("Per-Dataset Best Model vs Chosen Common Teacher (MobileNet)", fontsize=16, fontweight="bold", y=0.97)

rows = []
for d in datasets:
    sub = df[df.dataset_label == d].sort_values("test_f1_macro", ascending=False)
    best = sub.iloc[0]
    mob = sub[sub.model_label == "MobileNet"].iloc[0]
    gap = best["test_f1_macro"] - mob["test_f1_macro"]
    rows.append([
        d,
        best["model_label"],
        f"{best['test_f1_macro']:.4f}",
        f"{mob['test_f1_macro']:.4f}",
        f"{gap:.4f}",
        "Same / near-best" if gap <= 0.002 else "Slightly below best",
    ])

table = ax.table(
    cellText=rows,
    colLabels=["Dataset", "Best model", "Best F1", "MobileNet F1", "Gap", "Interpretation"],
    loc="center", cellLoc="center", bbox=[0.04, 0.25, 0.92, 0.55],
)
table.auto_set_font_size(False)
table.set_fontsize(10)
style_table(table)
for (r, c), cell in table.get_celld().items():
    cell.set_height(0.09 if r else 0.1)

ax.text(0.5, 0.12,
        "Interpretation: On every dataset, MobileNet is either best or within ~0.002 F1 of the best model,\nwhile remaining the lightest architecture. Therefore it is the best single choice for all datasets.",
        transform=ax.transAxes, ha="center", va="center", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9", edgecolor=C_GREEN))
p5 = OUT / "T5_per_dataset_vs_mobilenet.png"
fig.savefig(p5)
plt.close(fig)
print("saved", p5)

print("\nAll figures in", OUT)
for f in sorted(OUT.glob("T*.png")):
    print(f.name, f.stat().st_size)
