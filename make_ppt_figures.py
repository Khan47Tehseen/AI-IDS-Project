"""Generate PPT-ready PNGs for preprocessing findings (slides 1-3)."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = Path(r"C:\AI-IDS-Project\ppt_figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": False,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

C_BLUE = "#1f4e79"
C_TEAL = "#2a9d8f"
C_ORANGE = "#e76f51"
C_GOLD = "#e9c46a"
C_GRAY = "#6c757d"
C_GREEN = "#2e7d32"
C_LIGHT = "#edf2f7"

datasets = ["Bot-IoT", "CIC-IIoT-2025", "N-BaIoT", "IoT-23"]


def style_header(table):
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor(C_BLUE)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("white" if r % 2 else "#f7fafc")


# ---------------------------------------------------------------------------
# SLIDE 1
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.33, 7.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.suptitle("Preprocessing Status & Key Findings", fontsize=18, fontweight="bold", y=0.97)
ax.text(50, 90, "Lightweight Explainable AI for Network Intrusion Detection",
        ha="center", va="center", fontsize=13, color=C_BLUE)

cards = [
    (12.5, "4 Datasets\nPreprocessed", "Bot-IoT · CIC-IIoT-2025\nN-BaIoT · IoT-23"),
    (37.5, "Split Overlap\n= 0", "No train/val/test\nfeature-row leakage"),
    (62.5, "Label Schemes\nLocked", "Per-dataset primary\n+ harmonized 5-class"),
    (87.5, "Ready for\nModel Training", "Teacher -> Student\nKD next phase"),
]
for x, title, sub in cards:
    rect = mpatches.FancyBboxPatch(
        (x - 10, 58), 20, 26, boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor=C_LIGHT, edgecolor=C_BLUE, linewidth=1.5,
    )
    ax.add_patch(rect)
    ax.text(x, 74, title, ha="center", va="center", fontsize=12, fontweight="bold", color=C_BLUE)
    ax.text(x, 64, sub, ha="center", va="center", fontsize=9, color="#444444")

col_labels = ["Dataset", "Final rows", "Features", "Basis"]
table_data = [
    [
        "Bot-IoT", "57,762", "35",
        "Engineered flow + port/proto/flag/state;\n8 correlated features dropped",
    ],
    [
        "CIC-IIoT-2025", "404,952", "65",
        "Numeric CIC fields + 13 protocol flags;\n19 correlated features dropped",
    ],
    [
        "N-BaIoT", "720,057", "41",
        "115 statistical features reduced;\n74 correlated features dropped",
    ],
    [
        "IoT-23", "249,019", "42",
        "Zeek/conn engineered + encodings;\n10 correlated features dropped",
    ],
]
table = ax.table(
    cellText=table_data, colLabels=col_labels, loc="center",
    cellLoc="center", bbox=[0.04, 0.06, 0.92, 0.44],
    colWidths=[0.16, 0.14, 0.12, 0.58],
)
table.auto_set_font_size(False)
table.set_fontsize(9)
style_header(table)
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_height(0.08)
    else:
        cell.set_height(0.09)
        if c == 3:
            cell.set_text_props(ha="left")
            cell._loc = "left"

ax.text(
    50, 2,
    "Finding: Preprocessing frozen · all splits clean · ready for teacher-model phase",
    ha="center", fontsize=10, style="italic", color="#333333",
)
p1 = OUT / "slide1_preprocessing_status.png"
fig.savefig(p1)
plt.close(fig)
print("saved", p1)


# ---------------------------------------------------------------------------
# SLIDE 2
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
fig.suptitle("Final Dataset Sizes After Preprocessing", fontsize=18, fontweight="bold", y=0.98)

train = np.array([41324, 288842, 517540, 176662])
val = np.array([8207, 51802, 97511, 35420])
test = np.array([8231, 64308, 105006, 36937])
x = np.arange(len(datasets))
w = 0.65
ax = axes[0]
ax.bar(x, train, w, label="Train (~70%)", color=C_BLUE)
ax.bar(x, val, w, bottom=train, label="Val (~15%)", color=C_TEAL)
ax.bar(x, test, w, bottom=train + val, label="Test (~15%)", color=C_ORANGE)
ax.set_xticks(x)
ax.set_xticklabels(datasets, rotation=15, ha="right")
ax.set_ylabel("Number of rows")
ax.set_title("Train / Val / Test split sizes")
ax.legend(loc="upper left", frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
totals = train + val + test
for i, t in enumerate(totals):
    ax.text(i, t + max(totals) * 0.01, f"{t:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax = axes[1]
feats = [35, 65, 41, 42]
bars = ax.barh(
    datasets[::-1], feats[::-1],
    color=[C_GOLD, C_ORANGE, C_TEAL, C_BLUE], height=0.55,
)
ax.set_xlabel("Final feature count")
ax.set_title("Features retained after cleaning")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for bar, v in zip(bars, feats[::-1]):
    ax.text(v + 1, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontweight="bold")
ax.set_xlim(0, 80)

fig.text(
    0.5, 0.02,
    "Split method: time-/file-blocked ~70/15/15 with boundary embargo · Scaler fitted on train only",
    ha="center", fontsize=10, style="italic", color="#333333",
)
p2 = OUT / "slide2_final_dataset_sizes.png"
fig.savefig(p2)
plt.close(fig)
print("saved", p2)


# ---------------------------------------------------------------------------
# SLIDE 3
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw={"width_ratios": [1.15, 1]})
fig.suptitle("Cleaning Impact & Leakage Check", fontsize=18, fontweight="bold", y=0.98)

ax = axes[0]
raw = np.array([61525, 685671, 7062606, 288164], dtype=float)
clean = np.array([61452, 431572, 750068, 283728], dtype=float)
final = np.array([57762, 404952, 720057, 249019], dtype=float)
x = np.arange(len(datasets))
w = 0.25
ax.bar(x - w, raw, w, label="Loaded / raw", color=C_GRAY)
ax.bar(x, clean, w, label="After cleaning", color=C_TEAL)
ax.bar(x + w, final, w, label="Final usable", color=C_BLUE)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(datasets, rotation=15, ha="right")
ax.set_ylabel("Rows (log scale)")
ax.set_title("Row reduction through preprocessing")
ax.legend(frameon=False, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for i in range(4):
    pct = 100 * final[i] / raw[i]
    ax.text(i, final[i] * 0.55, f"{pct:.1f}% kept", ha="center", fontsize=8, color=C_BLUE)

ax = axes[1]
ax.axis("off")
ax.set_title("What was removed / verified", pad=12)
rows = [
    ["Bot-IoT", "Conflicts 8; dups 65;\nfinal-feature conflicts 81", "0"],
    ["CIC-IIoT-2025", "Conflicts 137,328;\ndups 116,771; purge 26,620", "0"],
    ["N-BaIoT", "Caps + dedup;\ncross-file dups 334,939", "0"],
    ["IoT-23", "Conflicts 807; dups 3,629;\nfinal conflict purge", "0"],
]
table = ax.table(
    cellText=rows,
    colLabels=["Dataset", "Key removals", "Overlap"],
    loc="upper center",
    cellLoc="left",
    colWidths=[0.28, 0.55, 0.17],
    bbox=[0.0, 0.25, 1.0, 0.7],
)
table.auto_set_font_size(False)
table.set_fontsize(9)
style_header(table)
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_height(0.12)
        cell.set_text_props(color="white", fontweight="bold", ha="center")
    else:
        cell.set_height(0.18)
        if c == 2:
            cell.set_text_props(color=C_GREEN, fontweight="bold", ha="center")
        if c == 0:
            cell.set_text_props(fontweight="bold")

ax.text(
    0.5, 0.12,
    "Finding: Aggressive cleaning removed leakage risks\nwhile preserving usable class coverage.",
    transform=ax.transAxes, ha="center", va="center", fontsize=11,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9", edgecolor=C_GREEN),
)

fig.text(
    0.5, 0.02,
    "Pipeline: conflict/dup removal -> blocked split -> embargo -> feature filter -> train-only scaling",
    ha="center", fontsize=10, style="italic", color="#333333",
)
p3 = OUT / "slide3_cleaning_impact.png"
fig.savefig(p3)
plt.close(fig)
print("saved", p3)

print("\nAll PNGs in", OUT)
for f in sorted(OUT.glob("slide*.png")):
    print(f.name, f.stat().st_size)
