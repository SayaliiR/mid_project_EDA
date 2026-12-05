"""Step 3: loss, accuracy and learning curves for the CURRENT settings (diagnosis only).

Reads the training and validation files only. Changes no selection and saves no model.
Run from the repo root:  python src/04_learning_curves.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
TRAIN, VAL, GREY = "#2a78d6", "#eb6834", "#555555"
OUT = "experiments/outputs"  # these three charts are diagnostics; the presentation version is made by 06
os.makedirs(OUT, exist_ok=True)
os.makedirs("artifacts/results", exist_ok=True)

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
trials = pd.read_csv("artifacts/results/search_results.csv")
rf_row = trials[trials.model == "random_forest"].sort_values("val_roc_auc", ascending=False).iloc[0]
rf_params, gb_params = json.loads(rf_row.params), sel["params"]
FEATURES = sel["features"]
CAT = [c for c in FEATURES if pd.read_csv("data/train.csv", nrows=50)[c].dtype in ("object", "bool")]
NUM = [c for c in FEATURES if c not in CAT]
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")


def prepare(tr):
    """Same preprocessing as Stage A, fitted on the given training rows only."""
    prep = ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
        sparse_threshold=0)
    return prep.fit_transform(tr[FEATURES]), prep.transform(val[FEATURES])


def measure(y_tr, p_tr, p_va):
    out = {}
    for name, y, p in [("train", y_tr, p_tr), ("val", val.HIGH_DEMAND, p_va)]:
        out[f"{name}_loss"] = log_loss(y, p)
        out[f"{name}_accuracy"] = accuracy_score(y, p >= 0.5)
        out[f"{name}_auc"] = roc_auc_score(y, p)
    return out


def booster(**changes):
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **{**gb_params, **changes})


X_tr, X_va = prepare(train)
y_tr = train.HIGH_DEMAND

# 1) Gradient boosting, round by round, extended to 600 rounds
gb = booster(max_iter=600).fit(X_tr, y_tr)
gb_curve = pd.DataFrame([
    {"rounds": i + 1, **measure(y_tr, a[:, 1], b[:, 1])}
    for i, (a, b) in enumerate(zip(gb.staged_predict_proba(X_tr), gb.staged_predict_proba(X_va)))])

# 2) Random forest, adding trees
rf = RandomForestClassifier(random_state=SEED, n_jobs=-1, warm_start=True,
                            **{k: v for k, v in rf_params.items() if k != "n_estimators"})
rows = []
for n in sorted(set(range(50, 501, 50)) | {rf_params["n_estimators"]}):
    rf.set_params(n_estimators=n).fit(X_tr, y_tr)
    rows.append({"trees": n, **measure(y_tr, rf.predict_proba(X_tr)[:, 1], rf.predict_proba(X_va)[:, 1])})
rf_curve = pd.DataFrame(rows)

# 3) Learning curve: how much does more training data help?
rows = []
for share in [0.10, 0.25, 0.50, 0.75, 1.00]:
    part = train if share == 1 else train_test_split(
        train, train_size=share, random_state=SEED, stratify=train.HIGH_DEMAND)[0]
    a, b = prepare(part)
    m = booster().fit(a, part.HIGH_DEMAND)
    rows.append({"training_rows": len(part),
                 **measure(part.HIGH_DEMAND, m.predict_proba(a)[:, 1], m.predict_proba(b)[:, 1])})
learn = pd.DataFrame(rows)

# The curves must reproduce Stage A at the chosen settings
gb_now = gb_curve.set_index("rounds").loc[gb_params["max_iter"]]
rf_now = rf_curve.set_index("trees").loc[rf_params["n_estimators"]]
assert abs(gb_now.val_auc - sel["validation_roc_auc"]) < 1e-6, "boosting does not match Stage A"
assert abs(rf_now.val_auc - rf_row.val_roc_auc) < 1e-6, "forest does not match Stage A"
assert abs(learn.val_auc.iloc[-1] - sel["validation_roc_auc"]) < 1e-6

gb_curve.to_csv("artifacts/results/curve_boosting_rounds.csv", index=False)
rf_curve.to_csv("artifacts/results/curve_forest_trees.csv", index=False)
learn.to_csv("artifacts/results/curve_training_size.csv", index=False)
pd.DataFrame([
    {"run": 0, "model": "gradient_boosting", "change": "none (current selection)",
     "params": json.dumps(gb_params), **gb_now.to_dict()},
    {"run": 0, "model": "random_forest", "change": "none (best forest, reference)",
     "params": rf_row.params, **rf_now.to_dict()},
]).to_csv("experiments/outputs/experiment_log.csv", index=False)


def plot(data, x, xlabel, title, path, mark=None, marker=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, name in [(axes[0], "loss", "Log loss (lower is better)"),
                             (axes[1], "accuracy", "Accuracy at 0.5 (higher is better)")]:
        for key, color, label in [("train", TRAIN, "Training"), ("val", VAL, "Validation")]:
            ax.plot(data[x], data[f"{key}_{metric}"], color=color, lw=2, label=label, marker=marker, ms=6)
        if mark:
            ax.axvline(mark, color=GREY, ls="--", lw=1, label=f"current setting ({mark})")
        ax.set_xlabel(xlabel)
        ax.set_title(name)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title + "  (y-axes are zoomed in)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


plot(gb_curve, "rounds", "Boosting rounds", "Gradient boosting: loss and accuracy by round",
     f"{OUT}/3a_boosting_curves.png", gb_params["max_iter"])
plot(rf_curve, "trees", "Number of trees", "Random forest: effect of adding trees",
     f"{OUT}/3b_forest_curves.png", rf_params["n_estimators"], "o")
plot(learn, "training_rows", "Training rows used", "Gradient boosting learning curve",
     f"{OUT}/3c_learning_curve.png", marker="o")

show = ["train_loss", "val_loss", "train_accuracy", "val_accuracy", "train_auc", "val_auc"]
print("BOOSTING at selected rounds")
print(gb_curve.set_index("rounds").loc[[1, 25, 50, 100, 153, 200, 300, 400, 500, 600], show].round(4).to_string())
for col, best in [("val_loss", gb_curve.val_loss.idxmin()), ("val_accuracy", gb_curve.val_accuracy.idxmax()),
                  ("val_auc", gb_curve.val_auc.idxmax())]:
    print(f"best {col}: {gb_curve[col][best]:.4f} at round {gb_curve.rounds[best]}")
print("\nFOREST\n", rf_curve.set_index("trees")[show].round(4).to_string())
print("\nLEARNING CURVE\n", learn.set_index("training_rows")[show].round(4).to_string())
