"""Stage A: tune on the training set, compare on the validation set, pick one model.

Does not read data/test.csv, does not retrain on the combined data and saves no model.
Run from the repo root:  python src/03_train_validate.py
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, PredefinedSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
TARGET = "HIGH_DEMAND"
TIE = 0.005  # logistic regression wins if it is this close to the best validation ROC-AUC
# PRICE is left out (see the price tests). SERVICE_FEE, review fields, IDs and names are never inputs.
NUM = ["LAT", "LONG", "CONSTRUCTION_YEAR", "MINIMUM_NIGHTS",
       "CALCULATED_HOST_LISTINGS_COUNT", "AVAILABILITY_365"]
CAT = ["NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD", "HOST_IDENTITY_VERIFIED",
       "INSTANT_BOOKABLE", "CANCELLATION_POLICY", "ROOM_TYPE", "HOST_TYPE"]
FEATURES = NUM + CAT

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")
assert not set(train.ID) & set(val.ID)
X = pd.concat([train[FEATURES], val[FEATURES]], ignore_index=True)
y = pd.concat([train[TARGET], val[TARGET]], ignore_index=True)
# -1 = always used for training, 0 = the single validation fold
split = PredefinedSplit(np.r_[np.full(len(train), -1), np.zeros(len(val), dtype=int)])
(tr_idx, va_idx), = split.split()
assert len(tr_idx) == len(train) and len(va_idx) == len(val)


def pipeline(estimator, scale=False):
    """Preprocessing sits inside the pipeline, so it is fitted on the training rows only."""
    enc = (OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist") if scale else
           OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1))
    prep = ColumnTransformer([("num", StandardScaler() if scale else "passthrough", NUM),
                              ("cat", enc, CAT)], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", estimator)])


SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "accuracy": "accuracy",
           "precision": make_scorer(precision_score, zero_division=0)}
COMMON = dict(cv=split, scoring=SCORING, refit=False, return_train_score=True,
              n_jobs=-1, error_score="raise")

searches = {
    "dummy": GridSearchCV(pipeline(DummyClassifier(strategy="prior")),
                          {"model__strategy": ["prior"]}, **COMMON),
    "logistic": GridSearchCV(pipeline(LogisticRegression(max_iter=5000), scale=True),
                             {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]}, **COMMON),
    "random_forest": RandomizedSearchCV(
        pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1)),
        {"model__n_estimators": randint(200, 501),
         "model__max_depth": [10, 20, 30, None],
         "model__min_samples_leaf": randint(2, 31),
         "model__max_features": ["sqrt", 0.3, 0.5, 0.8]},
        n_iter=25, random_state=SEED, **COMMON),
    "gradient_boosting": RandomizedSearchCV(
        pipeline(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)),
        {"model__learning_rate": loguniform(0.01, 0.2),
         "model__max_iter": randint(100, 601),
         "model__max_leaf_nodes": randint(15, 128),
         "model__min_samples_leaf": randint(20, 201),
         "model__l2_regularization": loguniform(1e-4, 10)},
        n_iter=25, random_state=SEED, **COMMON),
}

rows, best = [], {}
for name, search in searches.items():
    start = time.time()
    search.fit(X, y)
    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        row = {"model": name, "trial": i + 1,
               "params": json.dumps({k.replace("model__", ""): v for k, v in params.items()},
                                    default=lambda v: v.item())}
        for metric in SCORING:
            row[f"val_{metric}"] = res[f"split0_test_{metric}"][i]
            row[f"train_{metric}"] = res[f"split0_train_{metric}"][i]
        rows.append(row)
    i = int(np.argmax(res["split0_test_roc_auc"]))
    best[name] = {"params": res["params"][i], "row": rows[-len(res["params"]) + i]}
    print(f"{name}: {len(res['params'])} versions in {time.time() - start:.0f}s", flush=True)

os.makedirs("artifacts/model", exist_ok=True)
os.makedirs("artifacts/results", exist_ok=True)
results = pd.DataFrame(rows)
results.to_csv("artifacts/results/search_results.csv", index=False)
metrics = pd.DataFrame([b["row"] for b in best.values()]).drop(columns="trial")
metrics.to_csv("artifacts/results/validation_metrics.csv", index=False)
print("\nBest version of each model (validation ROC-AUC decides)")
print(metrics[["model", "train_roc_auc", "val_roc_auc", "val_f1", "val_precision",
               "val_recall", "val_accuracy"]].round(4).to_string(index=False))
for name, b in best.items():
    print(name, b["row"]["params"])

# Selection rule, fixed before the run
top = max(best, key=lambda n: best[n]["row"]["val_roc_auc"])
top_auc = best[top]["row"]["val_roc_auc"]
chosen = "logistic" if top_auc - best["logistic"]["row"]["val_roc_auc"] <= TIE else top

# Decision threshold for the chosen model only, on validation
model = searches[chosen].estimator.set_params(**best[chosen]["params"])
if chosen == "random_forest":
    model.set_params(model__n_jobs=-1)
model.fit(train[FEATURES], train[TARGET])
prob = model.predict_proba(val[FEATURES])[:, 1]
assert abs(roc_auc_score(val[TARGET], prob) - best[chosen]["row"]["val_roc_auc"]) < 1e-6
thresholds = [round(t / 100, 2) for t in range(30, 71)]
scores = [balanced_accuracy_score(val[TARGET], prob >= t) for t in thresholds]
threshold = max(zip(scores, thresholds), key=lambda p: (p[0], -abs(p[1] - 0.5)))[1]

at = {}
for t in [0.5, threshold]:
    pred = (prob >= t).astype(int)
    at[str(t)] = {"balanced_accuracy": balanced_accuracy_score(val[TARGET], pred),
                  "f1": f1_score(val[TARGET], pred), "precision": precision_score(val[TARGET], pred),
                  "recall": recall_score(val[TARGET], pred), "accuracy": accuracy_score(val[TARGET], pred),
                  "confusion_matrix_tn_fp_fn_tp": confusion_matrix(val[TARGET], pred).ravel().tolist()}

selection = {"chosen_model": chosen, "highest_scoring_model": top,
             "params": json.loads(best[chosen]["row"]["params"]), "threshold": threshold,
             "validation_roc_auc": best[chosen]["row"]["val_roc_auc"],
             "features": FEATURES, "validation_at_threshold": at}
with open("artifacts/model/selection.json", "w") as f:
    json.dump(selection, f, indent=2)
print("\n" + json.dumps({k: v for k, v in selection.items() if k != "features"}, indent=2))
print(f"Size of the chosen model fitted on training rows: {len(pickle.dumps(model)) / 1e6:.1f} MB")
