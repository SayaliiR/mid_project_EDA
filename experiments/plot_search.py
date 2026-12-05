"""Step 1: plot the saved Stage A search results. Trains nothing.

Run from the repo root:  python experiments/plot_search.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN, VAL = "#2a78d6", "#eb6834"
ORDER = ["dummy", "logistic", "random_forest", "gradient_boosting"]
LABEL = ["Dummy", "Logistic\nregression", "Random\nforest", "Gradient\nboosting"]
os.makedirs("experiments/outputs", exist_ok=True)

best = pd.read_csv("artifacts/results/validation_metrics.csv").set_index("model").loc[ORDER]
trials = pd.read_csv("artifacts/results/search_results.csv")

# Plot 1: best version of each model, training vs validation
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x, w = np.arange(len(ORDER)), 0.38
for ax, metric, title, note in [
    (axes[0], "roc_auc", "ROC-AUC (higher is better)", "0.5 = guessing"),
    (axes[1], "accuracy", "Accuracy at threshold 0.5 (higher is better)", "about 0.5 = guessing")]:
    for off, col, color, name in [(-w / 2, "train_", TRAIN, "Training"), (w / 2, "val_", VAL, "Validation")]:
        bars = ax.bar(x + off, best[col + metric], w - 0.02, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    ax.axhline(0.5, color="#555555", ls="--", lw=1, label=note)
    ax.set_xticks(x, LABEL)
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Best version of each model: a large training-validation gap suggests overfitting")
fig.tight_layout()
fig.savefig("experiments/outputs/1a_model_train_vs_validation.png", dpi=150)

# Plot 2: every version tried (dummy omitted, it is a single point at 0.5)
fig, ax = plt.subplots(figsize=(11, 4.5))
rng = np.random.default_rng(42)
for i, m in enumerate(ORDER[1:]):
    g = trials[trials.model == m]
    ax.scatter(g.val_roc_auc, i + rng.uniform(-0.15, 0.15, len(g)), s=45, color=VAL,
               edgecolor="white", lw=0.8)
    ax.text(g.val_roc_auc.max() + 0.002, i, f"best {g.val_roc_auc.max():.4f}\n{len(g)} versions",
            va="center", fontsize=9)
ax.set_yticks(range(3), [s.replace("\n", " ") for s in LABEL[1:]])
ax.set_xlim(0.685, 0.795)
ax.set_xlabel("Validation ROC-AUC (axis zoomed in)")
ax.set_title("All versions tried: model type mattered more than the settings")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("experiments/outputs/1b_all_versions.png", dpi=150)
print("saved 1a and 1b")
