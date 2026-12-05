"""Final step: retrain the selected model on training + validation, test it once, draw charts 1-5.

All settings come from artifacts/model/selection.json. Nothing here is tuned on the test set.
Run from the repo root:  python src/06_final_test.py
"""
import json
import os
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
TRAIN, VAL, GREY = "#2a78d6", "#eb6834", "#555555"
MODEL_DIR, RESULTS, PLOTS = "artifacts/model", "artifacts/results", "artifacts/figures/presentation"
for folder in (MODEL_DIR, RESULTS, PLOTS):
    os.makedirs(folder, exist_ok=True)

with open(f"{MODEL_DIR}/selection.json") as f:
    sel = json.load(f)
features, T = sel["features"], sel["threshold"]
full = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/validation.csv")], ignore_index=True)
test = pd.read_csv("data/test.csv")
assert len(full) == 54038 and len(test) == 13510 and not set(full.ID) & set(test.ID)
CAT = [c for c in features if full[c].dtype in ("object", "bool")]
NUM = [c for c in features if c not in CAT]
y_full, y = full.HIGH_DEMAND.to_numpy(), test.HIGH_DEMAND.to_numpy()

model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
        sparse_threshold=0)),
    ("model", HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **sel["params"])),
]).fit(full[features], y_full)
dummy = DummyClassifier(strategy="prior").fit(full[features], y_full)


def scores(m, X, actual):
    p = m.predict_proba(X)[:, 1]
    pred = (p >= T).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, pred).ravel()
    return {"accuracy": accuracy_score(actual, pred),
            "precision": precision_score(actual, pred, zero_division=0),
            "recall": recall_score(actual, pred), "specificity": tn / (tn + fp),
            "f1": f1_score(actual, pred), "balanced_accuracy": balanced_accuracy_score(actual, pred),
            "roc_auc": roc_auc_score(actual, p), "average_precision": average_precision_score(actual, p),
            "log_loss": log_loss(actual, p), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


results = {"final_model_test": scores(model, test[features], y),
           "final_model_train_plus_validation": scores(model, full[features], y_full),
           "dummy_test": scores(dummy, test[features], y)}
prob = model.predict_proba(test[features])[:, 1]
pred = (prob >= T).astype(int)

# Save the model and check that the reloaded copy predicts the same
joblib.dump(model, f"{MODEL_DIR}/model.joblib", compress=3)
assert np.array_equal(joblib.load(f"{MODEL_DIR}/model.joblib").predict_proba(test[features])[:, 1], prob)

with open(f"{MODEL_DIR}/test_metrics.json", "w") as f:
    json.dump({"threshold": T, "demand_cutoff_reviews_per_month": 0.53,
               "model": sel["chosen_model"], "params": sel["params"], "features": features,
               "training_rows": len(full), "test_rows": len(test),
               "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                            "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
               "results": results}, f, indent=2)
test[["ID", "HIGH_DEMAND", "NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD", "ROOM_TYPE", "HOST_TYPE", "LAT", "LONG"]
     ].rename(columns={"HIGH_DEMAND": "ACTUAL"}).assign(PROBABILITY=prob, PREDICTED=pred
     ).to_csv(f"{MODEL_DIR}/test_predictions.csv", index=False)
test[["ID"] + features].to_csv(f"{MODEL_DIR}/test_features.csv", index=False)
fpr, tpr, roc_t = roc_curve(y, prob)
prec, rec, pr_t = precision_recall_curve(y, prob)
pd.concat([pd.DataFrame({"curve": "roc", "x": fpr, "y": tpr, "threshold": roc_t}),
           pd.DataFrame({"curve": "precision_recall", "x": rec, "y": prec,
                         "threshold": np.append(pr_t, np.nan)})]
          ).to_csv(f"{RESULTS}/curves.csv", index=False)


def finish(fig, name, note=None):
    if note:
        fig.text(0.01, 0.01, note, fontsize=9)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(f"{PLOTS}/{name}.png", dpi=200)
    plt.close(fig)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# Chart 1: model comparison (validation results used for selection)
order = ["dummy", "logistic", "random_forest", "gradient_boosting"]
names = ["Dummy", "Logistic\nregression", "Random\nforest", "Gradient boosting\n(selected)"]
v = pd.read_csv(f"{RESULTS}/validation_metrics.csv").set_index("model").loc[order]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
x, w = np.arange(4), 0.38
for ax, metric, title in [(axes[0], "accuracy", "Accuracy (threshold 0.5)"), (axes[1], "roc_auc", "ROC-AUC")]:
    for off, part, color, label in [(-w / 2, "train", TRAIN, "Training"), (w / 2, "val", VAL, "Validation")]:
        bars = ax.bar(x + off, v[f"{part}_{metric}"], w - 0.02, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    clean(ax)
fig.suptitle("Tree models beat logistic regression; gradient boosting is only slightly ahead of random forest",
             fontsize=13)
finish(fig, "ml1_model_comparison", "Best version of each model from grid and random search. "
       "Trained on 43,230 rows, compared on 10,808 validation rows.")

# Chart 2: loss and accuracy curves
c = pd.read_csv(f"{RESULTS}/curve_boosting_rounds.csv")
rounds = sel["params"]["max_iter"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, metric, title in [(axes[0], "loss", "Log loss (lower is better)"),
                          (axes[1], "accuracy", "Accuracy at 0.5 (higher is better)")]:
    ax.plot(c.rounds, c[f"train_{metric}"], color=TRAIN, lw=2, label="Training")
    ax.plot(c.rounds, c[f"val_{metric}"], color=VAL, lw=2, label="Validation")
    ax.axvline(rounds, color=GREY, ls="--", lw=1, label=f"selected: {rounds} rounds")
    ax.set_xlabel("Boosting round")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    clean(ax)
fig.suptitle("Validation levels off while training keeps improving: extra rounds mainly overfit", fontsize=13)
finish(fig, "ml2_loss_accuracy_curves", "Gradient boosting, training vs validation. Axes are zoomed in. "
       "Lowest validation loss is at round 214, only 0.0008 below round 153.")

# Chart 3: confusion matrix and metrics
r = results["final_model_test"]
cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
share = cm / cm.sum(axis=1, keepdims=True)
fig, (ax, side) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.3, 1]})
ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
tags = [["True negative", "False positive"], ["False negative", "True positive"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{tags[i][j]}\n{cm[i, j]:,}\n{share[i, j]:.1%} of row", ha="center", va="center",
                color="white" if share[i, j] > 0.55 else "black", fontsize=12)
ax.set_xticks([0, 1], ["Predicted low", "Predicted high"])
ax.set_yticks([0, 1], ["Actual low", "Actual high"])
ax.set_title(f"Confusion matrix (threshold {T})")
side.axis("off")
rows = [["Accuracy", r["accuracy"], "All predictions that are correct"],
        ["Precision", r["precision"], "Predicted high that are truly high"],
        ["Recall", r["recall"], "Actual high that are found"],
        ["Specificity", r["specificity"], "Actual low that are found"],
        ["F1 score", r["f1"], "Balance of precision and recall"]]
for k, (name, value, meaning) in enumerate(rows):
    ypos = 0.9 - k * 0.19
    side.text(0, ypos, name, fontsize=13, fontweight="bold", transform=side.transAxes)
    side.text(0.55, ypos, f"{value:.1%}", fontsize=15, transform=side.transAxes)
    side.text(0, ypos - 0.065, meaning, fontsize=10, color=GREY, transform=side.transAxes)
fig.suptitle(f"Final test: the model gets {r['accuracy']:.0%} right, with similar errors in both directions"
             if abs(r["fp"] - r["fn"]) / max(r["fp"], r["fn"]) < 0.15 else
             f"Final test: the model gets {r['accuracy']:.0%} of listings right", fontsize=13)
finish(fig, "ml3_confusion_matrix", f"Test set: {len(test):,} listings. Positive class = high demand.")

# Chart 4: ROC curve
fig, ax = plt.subplots(figsize=(7.5, 6.8))
ax.plot(fpr, tpr, color=TRAIN, lw=2, label=f"Gradient boosting (AUC = {r['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Guessing (AUC = 0.500)")
point = (r["fp"] / (r["fp"] + r["tn"]), r["recall"])
ax.plot(*point, "o", color=VAL, ms=9, label=f"Threshold {T}")
ax.annotate(f"Finds {point[1]:.0%} of high demand\nflags {point[0]:.0%} of low demand by mistake", point,
            xytext=(0.42, 0.48), arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=10)
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curve, final test:\nmuch better than guessing, but classes overlap")
ax.set_aspect("equal")
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="lower right")
clean(ax)
finish(fig, "ml4_roc_curve")

# Chart 5: precision-recall curve
base = y.mean()
fig, ax = plt.subplots(figsize=(7.5, 6.8))
ax.plot(rec, prec, color=TRAIN, lw=2, label=f"Gradient boosting (average precision = {r['average_precision']:.3f})")
ax.axhline(base, color=GREY, ls="--", lw=1, label=f"Baseline: share of high demand = {base:.3f}")
point = (r["recall"], r["precision"])
ax.plot(*point, "o", color=VAL, ms=9, label=f"Threshold {T}")
ax.annotate(f"Recall {point[0]:.0%}, precision {point[1]:.0%}", point, xytext=(0.12, 0.62),
            arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=10)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.03)
ax.set_xlabel("Recall (share of high-demand listings found)")
ax.set_ylabel("Precision (share of flagged listings that are right)")
ax.set_title("Precision-recall curve, final test:\nfinding more high demand brings more false alarms")
ax.grid(alpha=0.25)
ax.legend(frameon=False, loc="lower left")
clean(ax)
finish(fig, "ml5_precision_recall_curve")

print(pd.DataFrame(results).T[["accuracy", "precision", "recall", "specificity", "f1",
                               "balanced_accuracy", "roc_auc", "average_precision", "log_loss"]
                              ].astype(float).round(4).T.to_string())
print({k: r[k] for k in ["tn", "fp", "fn", "tp"]}, "test high-demand share:", round(base, 4))
