"""Feature round F1: add one group at a time (A, B) and remove availability (D).

Same split and model settings as the current selection. Reads training and validation
files only. Changes no selection and saves no model.
Run from the repo root:  python experiments/feature_experiments.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

from features import LOCATION_FEATURES, STAY_FEATURES, add_location_features, add_stay_features

SEED = 42
GAIN = 0.005       # keep rule: AUC gain at least this large, and 95% interval above zero
RESAMPLES = 1000
TRAIN, VAL, GREY = "#2a78d6", "#eb6834", "#555555"

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
params, base_features = sel["params"], sel["features"]
ROUNDS = params["max_iter"]
raw_train = pd.read_csv("data/train.csv")
raw_val = pd.read_csv("data/validation.csv")
CAT = [c for c in base_features if raw_train[c].dtype in ("object", "bool")]
# Nearby counts always come from the training rows
train = add_location_features(add_stay_features(raw_train), raw_train)
val = add_location_features(add_stay_features(raw_val), raw_train)
assert (train.NEARBY_LISTINGS >= 0).all() and (train.NEARBY_SAME_ROOM_TYPE >= 0).all()
assert (val.NEARBY_SAME_ROOM_TYPE <= val.NEARBY_LISTINGS).all()
print(train[STAY_FEATURES + LOCATION_FEATURES].describe().T[["min", "50%", "max"]].round(2).to_string())

EXPERIMENTS = {
    "Baseline (13)": base_features,
    "A: stay rules (+3)": base_features + STAY_FEATURES,
    "B: location (+6)": base_features + LOCATION_FEATURES,
    "D: no availability (-1)": [c for c in base_features if c != "AVAILABILITY_365"],
}

y_tr, y_va = train.HIGH_DEMAND.to_numpy(), val.HIGH_DEMAND.to_numpy()
curves, probs = [], {}
for name, cols in EXPERIMENTS.items():
    num = [c for c in cols if c not in CAT]
    prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
        sparse_threshold=0)
    X_tr, X_va = prep.fit_transform(train[cols]), prep.transform(val[cols])
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED,
                                           **{**params, "max_iter": 600}).fit(X_tr, y_tr)
    for i, (a, b) in enumerate(zip(model.staged_predict_proba(X_tr), model.staged_predict_proba(X_va))):
        row = {"experiment": name, "rounds": i + 1}
        for part, y, p in [("train", y_tr, a[:, 1]), ("val", y_va, b[:, 1])]:
            row[f"{part}_loss"] = log_loss(y, p)
            row[f"{part}_accuracy"] = accuracy_score(y, p >= 0.5)
            row[f"{part}_auc"] = roc_auc_score(y, p)
        curves.append(row)
        if i + 1 == ROUNDS:
            probs[name] = b[:, 1]
    print("done:", name, flush=True)
curves = pd.DataFrame(curves)

base = "Baseline (13)"
at = curves[curves.rounds == ROUNDS].set_index("experiment").loc[list(EXPERIMENTS)]
assert abs(at.val_auc[base] - sel["validation_roc_auc"]) < 1e-6, "baseline does not match Stage A"

# Paired resampling of the validation rows: both models are scored on the same sample
rng = np.random.default_rng(SEED)
diffs = {n: [] for n in EXPERIMENTS if n != base}
for _ in range(RESAMPLES):
    idx = rng.integers(0, len(y_va), len(y_va))
    base_auc = roc_auc_score(y_va[idx], probs[base][idx])
    for n in diffs:
        diffs[n].append(roc_auc_score(y_va[idx], probs[n][idx]) - base_auc)

summary = at.drop(columns="rounds").copy()
summary["auc_change"] = summary.val_auc - summary.val_auc[base]
summary["ci_low"] = [np.percentile(diffs[n], 2.5) if n in diffs else np.nan for n in summary.index]
summary["ci_high"] = [np.percentile(diffs[n], 97.5) if n in diffs else np.nan for n in summary.index]
summary["suggest_keep"] = [
    "" if n == base else "diagnostic only" if n.startswith("D") else
    "yes" if summary.auc_change[n] >= GAIN and summary.ci_low[n] > 0 else "no" for n in summary.index]
for n in summary.index:
    g = curves[curves.experiment == n].reset_index(drop=True)
    i = g.val_auc.idxmax()
    summary.loc[n, "best_round_by_auc"] = g.rounds[i]
    summary.loc[n, "best_round_val_auc"] = g.val_auc[i]
    summary.loc[n, "best_round_val_loss"] = g.val_loss[i]
    summary.loc[n, "best_round_val_accuracy"] = g.val_accuracy[i]
summary.to_csv("experiments/outputs/feature_experiments.csv")
curves.to_csv("experiments/outputs/curve_feature_experiments.csv", index=False)

# Experiment log: replace any earlier F1 rows so reruns do not duplicate them
log = pd.read_csv("experiments/outputs/experiment_log.csv")
log = log[~log.change.str.startswith("F1")]
new = at.drop(index=base).reset_index()
new = new.assign(run=1, model="gradient_boosting", change="F1 " + new.experiment,
                 params=json.dumps(params))[log.columns]
pd.concat([log, new]).to_csv("experiments/outputs/experiment_log.csv", index=False)

names = list(EXPERIMENTS)
labels = [n.replace(": ", ":\n").replace(" (", "\n(") for n in names]
x, w = np.arange(len(names)), 0.38
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ax, metric, title in [(axes[0, 0], "auc", "ROC-AUC (higher is better)"),
                          (axes[0, 1], "loss", "Log loss (lower is better)"),
                          (axes[1, 0], "accuracy", "Accuracy at 0.5 (higher is better)")]:
    for off, part, color, lab in [(-w / 2, "train", TRAIN, "Training"), (w / 2, "val", VAL, "Validation")]:
        bars = ax.bar(x + off, summary[f"{part}_{metric}"], w - 0.02, color=color, label=lab)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
ax = axes[1, 1]
for i, n in enumerate(names[1:]):
    r = summary.loc[n]
    ax.plot([r.ci_low, r.ci_high], [i, i], color=VAL, lw=2)
    ax.plot(r.auc_change, i, "o", color=VAL, ms=9)
    ax.text(r.auc_change, i + 0.16, f"{r.auc_change:+.4f}", ha="center", fontsize=9)
ax.axvline(0, color="black", lw=1)
ax.axvline(GAIN, color=GREY, ls="--", lw=1, label=f"keep rule (+{GAIN})")
ax.set_yticks(range(len(names) - 1), names[1:])
ax.set_ylim(len(names) - 1.5, -0.5)
ax.set_title("Change in validation AUC vs baseline, 95% interval")
ax.margins(x=0.1)
ax.legend(frameon=False, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Feature round F1 at {ROUNDS} rounds")
fig.tight_layout()
fig.savefig("experiments/outputs/5a_feature_f1_scores.png", dpi=150)

# Curves: shared y-axes in each column so rows can be compared
fig, axes = plt.subplots(len(names), 2, figsize=(14, 3.6 * len(names)), sharex=True, sharey="col")
base_curve = curves[curves.experiment == base]
for row, n in zip(axes, names):
    g = curves[curves.experiment == n]
    for ax, metric, title in [(row[0], "loss", "log loss"), (row[1], "accuracy", "accuracy at 0.5")]:
        ax.plot(g.rounds, g[f"train_{metric}"], color=TRAIN, lw=2, label="Training")
        ax.plot(g.rounds, g[f"val_{metric}"], color=VAL, lw=2, label="Validation")
        if n != base:
            ax.plot(base_curve.rounds, base_curve[f"val_{metric}"], color="black", lw=1, ls=":",
                    label="Baseline validation")
        ax.axvline(ROUNDS, color=GREY, ls="--", lw=1)
        ax.set_title(f"{n}: {title}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel(f"Boosting rounds (dashed line = {ROUNDS})")
fig.suptitle("Feature round F1: loss and accuracy curves (y-axes zoomed in)", y=0.995)
fig.tight_layout()
fig.savefig("experiments/outputs/5b_feature_f1_curves.png", dpi=150)

pd.set_option("display.width", 200)
print("\nAT", ROUNDS, "ROUNDS")
print(summary[["train_loss", "val_loss", "train_accuracy", "val_accuracy", "train_auc", "val_auc"]].round(4).to_string())
print(summary[["auc_change", "ci_low", "ci_high", "suggest_keep"]].round(4).to_string())
print(summary[["best_round_by_auc", "best_round_val_auc", "best_round_val_loss", "best_round_val_accuracy"]].round(4).to_string())
