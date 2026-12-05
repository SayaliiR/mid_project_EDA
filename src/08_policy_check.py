"""Backup evidence: do instant booking, cancellation policy and host ID verification matter?

Supporting analysis only. Uses training and validation data, never the test set.
It tunes nothing, saves no model and does not change the final model.
Run from the repo root:  python src/08_policy_check.py
"""
import json
import os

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
BLUE, ORANGE, GREY, DARK = "#2a78d6", "#eb6834", "#555555", "#14213d"
POLICIES = {"INSTANT_BOOKABLE": "Instant booking", "CANCELLATION_POLICY": "Cancellation policy",
            "HOST_IDENTITY_VERIFIED": "Host ID verification"}
OPTION_NAMES = {True: "Yes", False: "No", "flexible": "Flexible", "moderate": "Moderate", "strict": "Strict",
                "verified": "Verified", "unconfirmed": "Unconfirmed"}

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
features, params, T, ROUNDS = sel["features"], sel["params"], sel["threshold"], sel["params"]["max_iter"]
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")
CAT = [c for c in features if train[c].dtype in ("object", "bool")]


def fit(columns):
    num = [c for c in columns if c not in CAT]
    cat = [c for c in columns if c in CAT]
    prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), cat)],
        sparse_threshold=0)
    X_tr, X_va = prep.fit_transform(train[columns]), prep.transform(val[columns])
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED,
                                           **{**params, "max_iter": 600}).fit(X_tr, train.HIGH_DEMAND)
    rows, at_selected = [], None
    for i, (a, b) in enumerate(zip(model.staged_predict_proba(X_tr), model.staged_predict_proba(X_va))):
        row = {"rounds": i + 1}
        for part, y, p in [("train", train.HIGH_DEMAND, a[:, 1]), ("val", val.HIGH_DEMAND, b[:, 1])]:
            row[f"{part}_loss"] = log_loss(y, p)
            row[f"{part}_accuracy"] = accuracy_score(y, p >= 0.5)
            row[f"{part}_auc"] = roc_auc_score(y, p)
        rows.append(row)
        if i + 1 == ROUNDS:
            at_selected = row
    return prep, pd.DataFrame(rows), at_selected


results = []

# Part 1: actual high-demand share for each option (training data)
shares = []
for column, label in POLICIES.items():
    g = train.groupby(column).HIGH_DEMAND.agg(["mean", "size"])
    for option, r in g.iterrows():
        shares.append((label, OPTION_NAMES[option], r["mean"] * 100, int(r["size"])))
        results.append({"part": "1 actual share", "setting": label, "option": OPTION_NAMES[option],
                        "high_demand_pct": r["mean"] * 100, "listings": int(r["size"])})

# Part 3 models (all 13 features, and without the three settings)
prep13, curve13, all13 = fit(features)
assert abs(all13["val_auc"] - sel["validation_roc_auc"]) < 1e-6, "13-feature model does not match Stage A"
without = [c for c in features if c not in POLICIES]
_, curve10, no3 = fit(without)

# Part 2: how much does the score move? Temporary 13-feature model, selected rounds, validation listings
final_like = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **params).fit(
    prep13.transform(train[features]), train.HIGH_DEMAND)


def score(frame):
    return final_like.predict_proba(prep13.transform(frame[features]))[:, 1]


base = score(val)
assert abs(roc_auc_score(val.HIGH_DEMAND, base) - sel["validation_roc_auc"]) < 1e-6


def summarise(name, before, after):
    change = np.abs(after - before) * 100
    out = {"part": "2 score change", "setting": name, "comparisons": len(change),
           "median_points": float(np.median(change)), "p90_points": float(np.percentile(change, 90)),
           "label_changes_pct": float(np.mean((before >= T) != (after >= T)) * 100)}
    results.append(out)
    return out


moves = []
for column, label in POLICIES.items():
    options = sorted(train[column].unique())
    before, after = [], []
    for option in options:                      # every OTHER option for each listing
        other = (val[column] != option).to_numpy()
        changed = val.loc[other].assign(**{column: option})
        before.append(base[other])
        after.append(score(changed))
    moves.append(summarise(label, np.concatenate(before), np.concatenate(after)))
moves.append(summarise("Minimum nights: 3 vs 30", score(val.assign(MINIMUM_NIGHTS=3)),
                       score(val.assign(MINIMUM_NIGHTS=30))))

for name, row in [("All 13 features", all13), ("Without the 3 settings", no3)]:
    results.append({"part": "3 remove all three", "setting": name, **{k: v for k, v in row.items() if k != "rounds"}})
os.makedirs("artifacts/results", exist_ok=True)
os.makedirs("artifacts/figures/backup", exist_ok=True)
pd.DataFrame(results).to_csv("artifacts/results/policy_check.csv", index=False)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---- backup slide (16:9) ----
auc_change = no3["val_auc"] - all13["val_auc"]
acc_change = (no3["val_accuracy"] - all13["val_accuracy"]) * 100
fig = plt.figure(figsize=(16, 9), facecolor="#fbfbf8")
fig.text(0.035, 0.945, "Backup: do booking policies and ID verification matter?", fontsize=25,
         fontweight="bold", color=DARK)
medians = [m["median_points"] for m in moves[:3]]
fig.text(0.035, 0.893, "In our data they add little to predicting review-based demand. "
         "This does not show they have no effect on real bookings.", fontsize=15, color="#3d4a63")
grid = fig.add_gridspec(1, 3, left=0.105, right=0.955, top=0.76, bottom=0.2, wspace=0.62,
                        width_ratios=[1, 1.05, 0.95])

ax = fig.add_subplot(grid[0])
ys, labels, y = [], [], 0
previous = None
for setting, option, share, n in shares:
    if previous and setting != previous:
        y += 0.7
    previous = setting
    ax.barh(y, share, color=BLUE, height=0.75)
    ax.text(share + 1.5, y, f"{share:.1f}%", va="center", fontsize=11)
    ys.append(y)
    short = {"Instant booking": "Instant", "Cancellation policy": "Cancel", "Host ID verification": "ID"}[setting]
    labels.append(f"{short}: {option}\n{n:,}")
    y += 1
ax.set_yticks(ys, labels, fontsize=10.5)
ax.invert_yaxis()
ax.set_xlim(0, 68)
ax.axvline(train.HIGH_DEMAND.mean() * 100, color=GREY, ls="--", lw=1)
ax.set_xlabel("High-demand listings (%)")
ax.set_title("1. Actual demand is about the same\nfor every option", fontsize=13, loc="left", color=DARK)
clean(ax)

ax = fig.add_subplot(grid[1])
names = ["Instant\nbooking", "Cancellation\npolicy", "Host ID\nverification", "Min. nights\n3 vs 30"]
pos = np.arange(4)
for off, key, color, label in [(-0.19, "median_points", BLUE, "Typical (median)"),
                               (0.19, "p90_points", ORANGE, "Larger (90th percentile)")]:
    values = [m[key] for m in moves]
    ax.barh(pos + off, values, height=0.36, color=color, label=label)
    for p, v in zip(pos + off, values):
        ax.text(v + 0.4, p, f"{v:.1f}", va="center", fontsize=11)
ax.set_yticks(pos, [f"{n}" for n in names], fontsize=10.5)
for p, m in zip(pos, moves):
    ax.text(0.4, p + 0.55, f"high/low label changes: {m['label_changes_pct']:.1f}%", fontsize=10, color=GREY)
ax.set_ylim(3.8, -1.15)
ax.set_xlim(0, max(m["p90_points"] for m in moves) * 1.18)
ax.set_xlabel("Change in score (points out of 100)")
ax.set_title("2. How far does the model's score move\nwhen one input changes?", fontsize=13, loc="left", color=DARK)
ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=1)
clean(ax)

ax = fig.add_subplot(grid[2])
x = np.arange(2)
for off, row, color, label in [(-0.2, all13, BLUE, "All 13 features"), (0.2, no3, ORANGE, "Without the 3")]:
    values = [row["val_accuracy"], row["val_auc"]]
    bars = ax.bar(x + off, values, 0.38, color=color, label=label)
    ax.bar_label(bars, fmt="%.3f", fontsize=11, padding=2)
ax.set_xticks(x, ["Accuracy", "ROC AUC"], fontsize=12)
ax.set_ylim(0, 1.3)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_title("3. Remove all three and retrain:\nvalidation scores", fontsize=13, loc="left", color=DARK)
ax.legend(frameon=False, fontsize=10, loc="upper center", ncol=2, columnspacing=1.2)
ax.text(0.5, 0.86, f"Without them:\naccuracy {acc_change:+.2f} points\nAUC {auc_change:+.4f}\n"
        f"log loss {all13['val_loss']:.4f} to {no3['val_loss']:.4f}\n(lower loss is better)",
        transform=ax.transAxes, ha="center", va="top", fontsize=11, color=DARK, linespacing=1.4)
clean(ax)

fig.text(0.035, 0.04,
         f"Part 1: training data ({len(train):,} listings). Parts 2 and 3: temporary model trained on training data "
         f"only, {len(val):,} validation listings, {ROUNDS} rounds, same settings. Accuracy at 0.5; label changes "
         f"at {T}.\nChanged inputs may form unusual listings. Supporting check only: the final 13-feature model is "
         "unchanged and test data was not used. Values of these settings often differ between repeated records.",
         fontsize=10, color=GREY, linespacing=1.6)
fig.savefig("artifacts/figures/backup/backup_policy_slide.png", dpi=150, facecolor=fig.get_facecolor())
plt.close(fig)

# ---- loss and accuracy curves, with and without the three settings ----
fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True, sharey="col")
for row, (name, curve) in zip(axes, [("All 13 features", curve13), ("Without the 3 settings", curve10)]):
    for ax, metric, title in [(row[0], "loss", "log loss"), (row[1], "accuracy", "accuracy at 0.5")]:
        ax.plot(curve.rounds, curve[f"train_{metric}"], color=BLUE, lw=2, label="Training")
        ax.plot(curve.rounds, curve[f"val_{metric}"], color=ORANGE, lw=2, label="Validation")
        ax.axvline(ROUNDS, color=GREY, ls="--", lw=1, label=f"{ROUNDS} rounds")
        ax.set_title(f"{name}: {title}", fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
        clean(ax)
for ax in axes[1]:
    ax.set_xlabel("Boosting round")
fig.suptitle("Policy check: loss and accuracy curves (y-axes zoomed in)")
fig.tight_layout()
fig.savefig("artifacts/figures/backup/policy_check_curves.png", dpi=150)

pd.set_option("display.width", 200)
print(pd.DataFrame(shares, columns=["setting", "option", "high %", "n"]).round(2).to_string(index=False))
print(pd.DataFrame(moves).drop(columns="part").round(2).to_string(index=False))
for name, row in [("all 13", all13), ("without 3", no3)]:
    print(name, {k: round(v, 4) for k, v in row.items() if k != "rounds"})
print(f"change without: accuracy {acc_change:+.3f} points, AUC {auc_change:+.5f}")
