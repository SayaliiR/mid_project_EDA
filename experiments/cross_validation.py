"""5-fold cross-validation on the training rows: model ranking and category encoding.

Each model keeps its best settings from the earlier search (nothing is retuned here).
Reads the training file only. Changes no selection and saves no model.
Run from the repo root:  python experiments/cross_validation.py
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
GAIN = 0.005  # fixed before running: mean AUC gain at least this large AND higher in all 5 folds
MAX_ROUNDS = 600
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baa7a", "#555555"
OUT = "experiments/outputs"
os.makedirs(OUT, exist_ok=True)

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
FEATURES = sel["features"]
trials = pd.read_csv("artifacts/results/search_results.csv")
best = {m: json.loads(g.loc[g.val_roc_auc.idxmax(), "params"]) for m, g in trials.groupby("model")}
assert best["gradient_boosting"] == sel["params"]
GB_ROUNDS = best["gradient_boosting"]["max_iter"]
RF_TREES = best["random_forest"]["n_estimators"]

train = pd.read_csv("data/train.csv")
CAT = [c for c in FEATURES if train[c].dtype in ("object", "bool")]
NUM = [c for c in FEATURES if c not in CAT]
X, y = train[FEATURES], train.HIGH_DEMAND.to_numpy()
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))


def encode(kind, fit_rows, new_rows):
    """Fit the encoder on the training folds only, then apply it to the held-out fold."""
    enc = (OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist") if kind == "onehot" else
           OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1))
    num = StandardScaler() if kind == "onehot_scaled" else "passthrough"
    if kind == "onehot_scaled":
        enc = OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist")
    prep = ColumnTransformer([("num", num, NUM), ("cat", enc, CAT)], sparse_threshold=0)
    return prep.fit_transform(fit_rows), prep.transform(new_rows)


def measure(y_fit, p_fit, y_held, p_held):
    out = {}
    for part, actual, p in [("train", y_fit, p_fit), ("val", y_held, p_held)]:
        out[f"{part}_loss"] = log_loss(actual, p, labels=[0, 1])
        out[f"{part}_accuracy"] = accuracy_score(actual, p >= 0.5)
        out[f"{part}_auc"] = roc_auc_score(actual, p)
    return out


# (model, encoding, label, is the encoding currently used?)
CONFIGS = [
    ("dummy", "ordinal", "Dummy baseline", True),
    ("logistic", "onehot_scaled", "Logistic regression, one-hot", True),
    ("random_forest", "ordinal", "Random forest, current (ordinal)", True),
    ("random_forest", "onehot", "Random forest, one-hot", False),
    ("gradient_boosting", "ordinal", "Gradient boosting, current (ordinal)", True),
    ("gradient_boosting", "onehot", "Gradient boosting, one-hot", False),
    ("gradient_boosting", "native", "Gradient boosting, built-in categories", False),
]

scores, curves = [], []
for model_name, encoding, label, current in CONFIGS:
    start = time.time()
    for k, (fit_idx, held_idx) in enumerate(folds, 1):
        a, b = encode("ordinal" if encoding == "native" else encoding, X.iloc[fit_idx], X.iloc[held_idx])
        y_a, y_b = y[fit_idx], y[held_idx]
        tag = {"model": model_name, "encoding": encoding, "label": label, "fold": k}
        if model_name == "gradient_boosting":
            extra = {}
            if encoding == "native":  # category columns come after the number columns
                extra["categorical_features"] = [False] * len(NUM) + [True] * len(CAT)
            m = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **extra,
                                               **{**best[model_name], "max_iter": MAX_ROUNDS}).fit(a, y_a)
            for i, (p_a, p_b) in enumerate(zip(m.staged_predict_proba(a), m.staged_predict_proba(b)), 1):
                row = {**tag, "step": i, **measure(y_a, p_a[:, 1], y_b, p_b[:, 1])}
                curves.append(row)
                if i == GB_ROUNDS:
                    scores.append({**row, "current": current, "columns": a.shape[1]})
        elif model_name == "random_forest":
            m = RandomForestClassifier(random_state=SEED, n_jobs=-1, warm_start=True,
                                       **{p: v for p, v in best[model_name].items() if p != "n_estimators"})
            for n in sorted(set(range(50, 501, 50)) | {RF_TREES}):
                m.set_params(n_estimators=n).fit(a, y_a)
                row = {**tag, "step": n,
                       **measure(y_a, m.predict_proba(a)[:, 1], y_b, m.predict_proba(b)[:, 1])}
                curves.append(row)
                if n == RF_TREES:
                    scores.append({**row, "current": current, "columns": a.shape[1]})
        else:
            m = (DummyClassifier(strategy="prior") if model_name == "dummy"
                 else LogisticRegression(max_iter=5000, **best["logistic"])).fit(a, y_a)
            scores.append({**tag, "step": np.nan, "current": current, "columns": a.shape[1],
                           **measure(y_a, m.predict_proba(a)[:, 1], y_b, m.predict_proba(b)[:, 1])})
    print(f"done: {label} ({time.time() - start:.0f}s)", flush=True)

scores = pd.DataFrame(scores)
curves = pd.DataFrame(curves)
scores.to_csv(f"{OUT}/cv_fold_scores.csv", index=False)
curves.to_csv(f"{OUT}/cv_curves.csv", index=False)

METRICS = ["train_loss", "val_loss", "train_accuracy", "val_accuracy", "train_auc", "val_auc"]
labels = [c[2] for c in CONFIGS]
summary = scores.groupby("label")[METRICS].mean().loc[labels]
summary["val_auc_std"] = scores.groupby("label").val_auc.std().loc[labels]
summary["val_accuracy_std"] = scores.groupby("label").val_accuracy.std().loc[labels]
summary["columns"] = scores.groupby("label")["columns"].max().loc[labels]
# compare each alternative encoding with the current encoding of the same model, fold by fold
by_fold = scores.pivot(index="fold", columns="label", values="val_auc")
for model_name, encoding, label, current in CONFIGS:
    if not current:
        reference = next(c[2] for c in CONFIGS if c[0] == model_name and c[3])
        d = by_fold[label] - by_fold[reference]
        summary.loc[label, "auc_change_vs_current"] = d.mean()
        summary.loc[label, "folds_better"] = int((d > 0).sum())
        summary.loc[label, "useful_by_rule"] = "yes" if d.mean() >= GAIN and (d > 0).all() else "no"
summary.to_csv(f"{OUT}/cv_summary.csv")

# Chart 7a: every fold as a dot, mean as a bar
shown = [l for l in labels if l != "Dummy baseline"]
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, metric, title in [(axes[0], "val_auc", "ROC-AUC"), (axes[1], "val_accuracy", "Accuracy at 0.5")]:
    for i, label in enumerate(shown):
        g = scores[scores.label == label]
        color = BLUE if g.current.iloc[0] else ORANGE
        ax.scatter(g[metric], np.full(len(g), i), s=45, color=color, alpha=0.75, edgecolor="white", lw=0.8)
        mean = g[metric].mean()
        ax.plot([mean, mean], [i - 0.3, i + 0.3], color="black", lw=2)
        ax.text(mean, i - 0.36, f"{mean:.4f}" if metric == "val_auc" else f"{mean:.2%}", ha="center",
                va="bottom", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Held-out fold score (higher is better; axis zoomed in)")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.08)
axes[0].set_yticks(range(len(shown)), shown)
axes[0].set_ylim(len(shown) - 0.5, -0.8)
fig.suptitle("5-fold cross-validation on the training rows: each dot is one fold, black line is the mean")
fig.text(0.01, 0.015, f"{len(train):,} training rows, same 5 folds for every model. Blue = encoding used now, "
         "orange = alternative. Settings kept from the earlier search. Dummy baseline (about 0.50) not drawn.",
         fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT}/7a_cv_comparison.png", dpi=150)
plt.close(fig)


# Charts 7b and 7c: training and held-out loss and accuracy, averaged over the 5 folds
def curve_chart(model_name, encodings, xlabel, mark, title, path, marker=None):
    fig, axes = plt.subplots(2, len(encodings), figsize=(5.2 * len(encodings), 8), sharex=True, sharey="row",
                             squeeze=False)
    for col, (encoding, name) in enumerate(encodings):
        g = curves[(curves.model == model_name) & (curves.encoding == encoding)].groupby("step")[METRICS].mean()
        for row, (metric, ylabel) in enumerate([("loss", "Log loss (lower is better)"),
                                                ("accuracy", "Accuracy at 0.5 (higher is better)")]):
            ax = axes[row, col]
            ax.plot(g.index, g[f"train_{metric}"], color=BLUE, lw=2, label="Training folds", marker=marker, ms=5)
            ax.plot(g.index, g[f"val_{metric}"], color=ORANGE, lw=2, label="Held-out fold", marker=marker, ms=5)
            ax.axvline(mark, color=GREY, ls="--", lw=1, label=f"setting used ({mark})")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(name)
            else:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(title + " (mean of 5 folds; axes zoomed in)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


curve_chart("gradient_boosting", [("ordinal", "Current (ordinal)"), ("onehot", "One-hot"),
                                  ("native", "Built-in categories")],
            "Boosting round", GB_ROUNDS, "Gradient boosting loss and accuracy by round",
            f"{OUT}/7b_cv_boosting_curves.png")
curve_chart("random_forest", [("ordinal", "Current (ordinal)"), ("onehot", "One-hot")],
            "Number of trees", RF_TREES, "Random forest loss and accuracy by number of trees",
            f"{OUT}/7c_cv_forest_curves.png", "o")

pd.set_option("display.width", 220)
print("\nMEAN OF 5 FOLDS")
print(summary.round(4).to_string())
print("\nVALIDATION AUC BY FOLD")
print(by_fold[labels].round(4).T.to_string())
low = curves.groupby(["model", "encoding", "step"])[["val_loss", "val_accuracy", "val_auc"]].mean()
print("\nLOWEST MEAN HELD-OUT LOSS")
for key in [("gradient_boosting", e) for e in ["ordinal", "onehot", "native"]] + \
           [("random_forest", e) for e in ["ordinal", "onehot"]]:
    g = low.loc[key]
    s = g.val_loss.idxmin()
    print(key, "step", s, g.loc[s].round(4).to_dict())
