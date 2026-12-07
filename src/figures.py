"""Generate report and presentation figures from saved experiment outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
OUTPUT = Path("output")
MODELS = {
    "majority": "Majority",
    "logreg": "Logistic",
    "mlp": "MLP",
    "lstm_only": "LSTM-only",
    "cnn_only": "CNN-only",
    "deeplob": "DeepLOB",
}
INK = "#14262b"
GREEN = "#0d7665"
GOLD = "#bd7525"
MUTED = "#53676c"


def read(path):
    return json.loads(path.read_text())


def load(seed=42):
    experiments = {}
    for dataset in ("fi2010", "crypto"):
        experiments[dataset] = {
            name: read(ROOT / dataset / f"{name}_h10_s{seed}.json") for name in MODELS
        }
    return experiments, read(ROOT / "crypto" / "replay.json")


def add_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#a6b5b7",
                         "figure.facecolor": "white", "axes.grid": True,
                         "grid.alpha": .25, "axes.axisbelow": True})


def plot_scores(experiments):
    f, axes = plt.subplots(1, 2, figsize=(10.7, 3.8), sharex=True, sharey=True)
    models = list(MODELS)
    max_score = max(entry["test"]["macro_f1"] for dataset in experiments.values()
                    for entry in dataset.values())
    for ax, dataset, title in zip(axes, ("fi2010", "crypto"), ("FI-2010", "Bybit BTC/USDT")):
        values = [experiments[dataset][m]["test"]["macro_f1"] for m in models]
        bars = ax.barh(list(MODELS.values()), values, color=[MUTED] * 3 + [GOLD] * 2 + [GREEN])
        ax.bar_label(bars, labels=[f"{x:.3f}" for x in values], padding=4, fontsize=10)
        if ax is axes[0]:
            ax.invert_yaxis()
        ax.set(title=title, xlabel="Test macro-F1", xlim=(0, max(.85, max_score + .1)))
        ax.grid(axis="y", visible=False)
    f.tight_layout()
    f.savefig(OUTPUT / "model-comparison.png", dpi=200)
    plt.close(f)


def plot_confusions(experiments):
    f, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), layout="constrained")
    for ax, dataset, title in zip(axes, ("fi2010", "crypto"), ("FI-2010", "Bybit BTC/USDT")):
        matrix = np.array(experiments[dataset]["deeplob"]["test"]["confusion"])
        rates = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(rates, vmin=0, vmax=1, cmap="GnBu")
        for row, col in np.ndindex(3, 3):
            ax.text(col, row, f"{rates[row,col]:.0%}\n{matrix[row,col]:,}", ha="center",
                    va="center", color="white" if rates[row,col] > .55 else INK, fontsize=9)
        ax.set(xticks=range(3), xticklabels=("Up", "Flat", "Down"),
               yticks=range(3), yticklabels=("Up", "Flat", "Down"), title=title,
               xlabel="Predicted", ylabel="Actual")
        ax.grid(False)
    f.savefig(OUTPUT / "confusions.png", dpi=200)
    plt.close(f)


def plot_costs(replay):
    stages = ["gross_bps", "spread_only_bps", "depth_only_bps", "net_bps"]
    f, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
    labels = {"fixed_interval": "Fixed interval", "logreg": "Logistic", "deeplob": "DeepLOB"}
    for name, color in zip(labels, (MUTED, GOLD, GREEN)):
        row = replay["strategies"][name]["scenarios"]["base"]
        if row["trades"]:
            ax.plot(range(4), [row[s] for s in stages], "o-", color=color, lw=2,
                    label=f"{labels[name]} ({row['trades']:,} trades)")
    focus = replay["strategies"]["deeplob"]["scenarios"]["base"]
    if focus["trades"]:
        for i, stage in enumerate(stages):
            value = focus[stage]
            offset = (0, 9) if i < 3 else (-8, 11)
            ax.annotate(f"{value:+.2f}", (i, value), xytext=offset,
                        textcoords="offset points", ha="center", color=GREEN,
                        fontsize=10, fontweight="bold")
    ax.axhline(0, color=INK, lw=.7)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * .06)
    ax.set(xticks=range(4), xticklabels=("Midpoint", "Bid/ask", "Depth", "After fees"),
           ylabel="Mean bps per closed trade")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.grid(axis="x", visible=False)
    f.savefig(OUTPUT / "cost-stages.png", dpi=200)
    plt.close(f)


def generate():
    OUTPUT.mkdir(exist_ok=True)
    experiments, replay = load()
    add_style()
    plot_scores(experiments)
    plot_confusions(experiments)
    plot_costs(replay)
    return experiments, replay
