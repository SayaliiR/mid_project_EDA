"""Tuning rounds for gradient boosting on the original 13 features.

Reads training and validation files only. Changes no selection and saves no model.
Run from the repo root:  python experiments/tune.py --round 1
Only round 1 is defined so far.
"""
import argparse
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

SEED = 42
GAIN = 0.005       # replace the current settings only if AUC gains this much, interval above zero
RESAMPLES = 1000
TRAIN, VAL, GREY = "#2a78d6", "#eb6834", "#555555"

parser = argparse.ArgumentParser()
parser.add_argument("--round", type=int, choices=[1], required=True)
ROUND = parser.parse_args().round

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
params, features, current_rounds = sel["params"], sel["features"], sel["params"]["max_iter"]

MAX_ROUNDS = 600
VERSIONS = {f"{n} leaves" + (" (current)" if n == params["max_leaf_nodes"] else ""): {"max_leaf_nodes": n}
            for n in [15, 31, 63, 120]}
CURRENT = next(n for n in VERSIONS if "(current)" in n)

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")
CAT = [c for c in features if train[c].dtype in ("object", "bool")]
NUM = [c for c in features if c not in CAT]
prep = ColumnTransformer([
    ("num", "passthrough", NUM),
    ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
    sparse_threshold=0)
X_tr, X_va = prep.fit_transform(train[features]), prep.transform(val[features])
y_tr, y_va = train.HIGH_DEMAND.to_numpy(), val.HIGH_DEMAND.to_numpy()

curves, best_prob, rows = [], {}, []
for name, change in VERSIONS.items():
    settings = {**params, **change, "max_iter": MAX_ROUNDS}
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **settings).fit(X_tr, y_tr)
    version, probs = [], []
    for i, (a, b) in enumerate(zip(model.staged_predict_proba(X_tr), model.staged_predict_proba(X_va))):
        row = {"version": name, "rounds": i + 1}
        for part, y, p in [("train", y_tr, a[:, 1]), ("val", y_va, b[:, 1])]:
            row[f"{part}_loss"] = log_loss(y, p)
            row[f"{part}_accuracy"] = accuracy_score(y, p >= 0.5)
            row[f"{part}_auc"] = roc_auc_score(y, p)
        version.append(row)
        probs.append(b[:, 1])
    version = pd.DataFrame(version)
    i = int(version.val_auc.idxmax())
    best_prob[name] = probs[i]
    rows.append({**version.iloc[i].to_dict(),
                 "lowest_loss_round": int(version.rounds[version.val_loss.idxmin()]),
                 "lowest_val_loss": version.val_loss.min(),
                 "params": json.dumps({**params, **change, "max_iter": i + 1})})
    if name == CURRENT:
        now_row = version.iloc[current_rounds - 1].to_dict()
        now_prob = probs[current_rounds - 1]
    curves.append(version)
    print("done:", name, flush=True)
curves = pd.concat(curves, ignore_index=True)
assert abs(now_row["val_auc"] - sel["validation_roc_auc"]) < 1e-6, "current settings do not match Stage A"

# Paired resampling of validation rows against the current selection (153 rounds)
rng = np.random.default_rng(SEED)
diffs = {n: [] for n in VERSIONS}
for _ in range(RESAMPLES):
    idx = rng.integers(0, len(y_va), len(y_va))
    base_auc = roc_auc_score(y_va[idx], now_prob[idx])
    for n in diffs:
        diffs[n].append(roc_auc_score(y_va[idx], best_prob[n][idx]) - base_auc)

summary = pd.DataFrame(rows).set_index("version")
summary["auc_change"] = summary.val_auc - now_row["val_auc"]
summary["ci_low"] = [np.percentile(diffs[n], 2.5) for n in summary.index]
summary["ci_high"] = [np.percentile(diffs[n], 97.5) for n in summary.index]
summary["replace_current"] = ["yes" if r.auc_change >= GAIN and r.ci_low > 0 else "no"
                              for r in summary.itertuples()]
summary.to_csv(f"experiments/outputs/tuning_round{ROUND}.csv")
curves.to_csv(f"experiments/outputs/curve_tuning_round{ROUND}.csv", index=False)

log = pd.read_csv("experiments/outputs/experiment_log.csv")
tag = f"T{ROUND} "
log = log[~log.change.str.startswith(tag)]
new = summary.reset_index().assign(run=ROUND + 1, model="gradient_boosting")
new["change"] = tag + new.version
pd.concat([log, new[log.columns]]).to_csv("experiments/outputs/experiment_log.csv", index=False)

# Plot: scores of each version at its best round, next to the current selection
table = pd.concat([pd.DataFrame([now_row], index=[f"Current selection\n{current_rounds} rounds"]), summary])
labels = [table.index[0]] + [f"{n}\nbest round {int(r)}" for n, r in zip(summary.index, summary.rounds)]
x, w = np.arange(len(table)), 0.38
fig, axes = plt.subplots(2, 2, figsize=(17, 10))
for ax, metric, title in [(axes[0, 0], "auc", "ROC-AUC (higher is better)"),
                          (axes[0, 1], "loss", "Log loss (lower is better)"),
                          (axes[1, 0], "accuracy", "Accuracy at 0.5 (higher is better)")]:
    for off, part, color, lab in [(-w / 2, "train", TRAIN, "Training"), (w / 2, "val", VAL, "Validation")]:
        bars = ax.bar(x + off, table[f"{part}_{metric}"].astype(float), w - 0.02, color=color, label=lab)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, [s.replace(" (current)", "\n(current)") for s in labels], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
ax = axes[1, 1]
for i, (n, r) in enumerate(summary.iterrows()):
    ax.plot([r.ci_low, r.ci_high], [i, i], color=VAL, lw=2)
    ax.plot(r.auc_change, i, "o", color=VAL, ms=9)
    ax.text(r.auc_change, i + 0.22, f"{r.auc_change:+.4f}", ha="center", fontsize=9)
ax.axvline(0, color="black", lw=1)
ax.axvline(GAIN, color=GREY, ls="--", lw=1, label=f"replace rule (+{GAIN})")
ax.set_yticks(range(len(summary)), summary.index)
ax.set_ylim(len(summary) - 0.5, -0.5)
ax.set_title("Change in validation AUC vs current selection, 95% interval")
ax.margins(x=0.1)
ax.legend(frameon=False, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Tuning round {ROUND}: maximum leaves per tree, each at its best AUC round")
fig.tight_layout()
fig.savefig(f"experiments/outputs/6a_tuning_round{ROUND}_scores.png", dpi=150)

fig, axes = plt.subplots(len(VERSIONS), 2, figsize=(14, 3.6 * len(VERSIONS)), sharex=True, sharey="col")
for row, n in zip(axes, VERSIONS):
    g, r = curves[curves.version == n], summary.loc[n]
    for ax, metric, title in [(row[0], "loss", "log loss"), (row[1], "accuracy", "accuracy at 0.5")]:
        ax.plot(g.rounds, g[f"train_{metric}"], color=TRAIN, lw=2, label="Training")
        ax.plot(g.rounds, g[f"val_{metric}"], color=VAL, lw=2, label="Validation")
        ax.axvline(r.rounds, color=GREY, ls="--", lw=1, label=f"best AUC round ({int(r.rounds)})")
        if metric == "loss":
            ax.axvline(r.lowest_loss_round, color="black", ls=":", lw=1.2,
                       label=f"lowest loss round ({int(r.lowest_loss_round)})")
        ax.set_title(f"{n}: {title}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("Boosting rounds")
fig.suptitle(f"Tuning round {ROUND}: loss and accuracy curves (y-axes zoomed in)", y=0.995)
fig.tight_layout()
fig.savefig(f"experiments/outputs/6b_tuning_round{ROUND}_curves.png", dpi=150)

pd.set_option("display.width", 200)
print("\nCURRENT SELECTION", {k: round(v, 4) for k, v in now_row.items() if k != "version"})
print("\nEACH VERSION AT ITS BEST AUC ROUND")
print(summary[["rounds", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "train_auc", "val_auc"]].round(4).to_string())
print(summary[["auc_change", "ci_low", "ci_high", "replace_current", "lowest_loss_round", "lowest_val_loss"]].round(4).to_string())
