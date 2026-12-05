"""Presentation charts drawn from SAVED results only. Trains nothing and does not read the test data file.

Creates: ml0_models_tried.png, price_evidence_final.png, and redraws ml4_roc_curve.png.
Run after 02, 03 and 06:  python src/07_presentation_charts.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#555555", "#a9b4c2"
MODEL_DIR, RESULTS, PLOTS = "artifacts/model", "artifacts/results", "artifacts/figures/presentation"
os.makedirs(PLOTS, exist_ok=True)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# Every version tried, with validation ROC-AUC
trials = pd.read_csv(f"{RESULTS}/search_results.csv")
rows = [("dummy", "Dummy baseline", "benchmark"), ("logistic", "Logistic regression (linear)", "grid search"),
        ("random_forest", "Random forest (bagged trees)", "random search"),
        ("gradient_boosting", "Gradient boosting (boosted trees)", "random search")]
fig, ax = plt.subplots(figsize=(14, 5.6))
rng = np.random.default_rng(42)
for i, (key, label, method) in enumerate(rows):
    g = trials[trials.model == key]
    best = g.loc[g.val_roc_auc.idxmax()]
    color = ORANGE if key == "gradient_boosting" else BLUE
    ax.scatter(g.val_roc_auc, i + rng.uniform(-0.14, 0.14, len(g)), s=60, color=color, edgecolor="white", lw=0.8)
    n = len(g)
    ax.text(0.83, i, f"{n} version{'s' if n > 1 else ''}, {method}\nbest AUC {best.val_roc_auc:.3f}, "
            f"accuracy {best.val_accuracy:.1%}", va="center", fontsize=10.5)
ax.set_yticks(range(4), [r[1] for r in rows], fontsize=11)
ax.set_ylim(3.5, -0.5)
ax.set_xlim(0.48, 0.97)
ax.set_xticks(np.arange(0.5, 0.81, 0.05))
ax.axvline(0.5, color=GREY, ls="--", lw=1)
ax.set_xlabel("Validation ROC-AUC (0.5 = guessing; higher is better)")
ax.set_title(f"We tried {len(rows)} models in {len(trials)} versions: both tree methods clearly beat the linear model",
             fontsize=13)
clean(ax)
fig.text(0.01, 0.015, "Each dot is one set of settings, trained on 43,230 rows and scored on the same 10,808 "
         "validation rows. Accuracy at threshold 0.5. Orange = selected model type.", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{PLOTS}/ml0_models_tried.png", dpi=200)
plt.close(fig)

# Price evidence: the two current tests
alone = pd.read_csv("artifacts/results/price_1_each_feature_alone.csv").sort_values("auc_alone")
drop = pd.read_csv("artifacts/results/price_2_remove_price.csv").set_index("model")
names = {"PRICE": "Price", "RANDOM_NOISE": "Random noise", "MINIMUM_NIGHTS": "Minimum nights",
         "AVAILABILITY_365": "Availability", "CALCULATED_HOST_LISTINGS_COUNT": "Host's listing count",
         "NEIGHBOURHOOD": "Neighbourhood", "LONG": "Longitude", "LAT": "Latitude", "HOST_TYPE": "Host type",
         "NEIGHBOURHOOD_GROUP": "Borough", "ROOM_TYPE": "Room type", "CONSTRUCTION_YEAR": "Construction year",
         "CANCELLATION_POLICY": "Cancellation policy", "HOST_IDENTITY_VERIFIED": "Host ID verified",
         "INSTANT_BOOKABLE": "Instant bookable"}
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.05, 1]})
colors = alone.feature.map({"PRICE": ORANGE, "RANDOM_NOISE": "#222222"}).fillna(LIGHT)
a.barh([names[f] for f in alone.feature], alone.auc_alone - 0.45, left=0.45, color=colors)
for i, v in enumerate(alone.auc_alone):
    a.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
a.axvline(0.5, color="black", ls="--", lw=1)
a.set_xlim(0.45, 0.695)
a.set_xlabel("ROC-AUC using only this feature (axis starts at 0.45)")
a.set_title("Test 1: alone, price is no better than noise")
clean(a)
order = ["logistic", "random_forest", "boosting"]
x, w = np.arange(3), 0.38
for off, col, color, label in [(-w / 2, "auc_with_price", ORANGE, "With price"),
                               (w / 2, "auc_without_price", BLUE, "Without price")]:
    bars = b.bar(x + off, drop.loc[order, col], w - 0.02, color=color, label=label)
    b.bar_label(bars, fmt="%.3f", fontsize=10, padding=2)
b.set_xticks(x, ["Logistic\nregression", "Random\nforest", "Gradient\nboosting"])
b.set_ylim(0, 1)
b.set_ylabel("ROC-AUC")
b.set_title("Test 2: removing price does not lower performance")
b.legend(frameon=False, ncol=2, loc="upper left")
clean(b)
fig.text(0.01, 0.015, "Training data only (43,230 rows), cross-validated. Test 1 uses gradient boosting. "
         "Test 2 compares 14 features with 13.", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{PLOTS}/price_evidence_final.png", dpi=200)
plt.close(fig)

# ROC curve redrawn from the saved curve points, with the label moved clear of both lines
with open(f"{MODEL_DIR}/test_metrics.json") as f:
    m = json.load(f)
r, T = m["results"]["final_model_test"], m["threshold"]
c = pd.read_csv(f"{RESULTS}/curves.csv")
c = c[c.curve == "roc"]
point = (r["fp"] / (r["fp"] + r["tn"]), r["recall"])
fig, ax = plt.subplots(figsize=(7.5, 6.8))
ax.plot(c.x, c.y, color=BLUE, lw=2, label=f"Gradient boosting (AUC = {r['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Guessing (AUC = 0.500)")
ax.plot(*point, "o", color=ORANGE, ms=9, label=f"Threshold {T}")
ax.annotate(f"Finds {point[1]:.0%} of high demand;\nflags {point[0]:.0%} of low demand\nby mistake", point,
            xytext=(0.58, 0.34), fontsize=10, arrowprops={"arrowstyle": "->", "color": GREY},
            bbox={"fc": "white", "ec": "#cccccc", "boxstyle": "round,pad=0.4"})
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curve, final test:\nmuch better than guessing, but classes overlap")
ax.set_aspect("equal")
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="lower right")
clean(ax)
fig.tight_layout()
fig.savefig(f"{PLOTS}/ml4_roc_curve.png", dpi=200)
print("saved ml0, price_evidence_final, ml4")
