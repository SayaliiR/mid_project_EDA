"""Permutation feature importance on the validation set (Lecture 12, slide 22).

Importance = baseline accuracy - accuracy after shuffling one feature.
Fits the current model on the training set only. Does not read the test file and saves no model.
Run from the repo root:  python src/05_feature_importance.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
REPEATS = 10
LABELS = {"MINIMUM_NIGHTS": "Minimum nights", "AVAILABILITY_365": "Availability (days a year)",
          "CALCULATED_HOST_LISTINGS_COUNT": "Host's number of listings", "LONG": "Longitude",
          "LAT": "Latitude", "ROOM_TYPE": "Room type", "NEIGHBOURHOOD": "Neighbourhood",
          "NEIGHBOURHOOD_GROUP": "Borough", "HOST_TYPE": "Host type",
          "CONSTRUCTION_YEAR": "Construction year", "INSTANT_BOOKABLE": "Instant bookable",
          "CANCELLATION_POLICY": "Cancellation policy", "HOST_IDENTITY_VERIFIED": "Host ID verified"}

with open("artifacts/model/selection.json") as f:
    sel = json.load(f)
features = sel["features"]
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")
CAT = [c for c in features if train[c].dtype in ("object", "bool")]
NUM = [c for c in features if c not in CAT]
model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", "passthrough", NUM),
        ("cat", OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1), CAT)],
        sparse_threshold=0)),
    ("model", HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **sel["params"])),
]).fit(train[features], train.HIGH_DEMAND)

baseline = accuracy_score(val.HIGH_DEMAND, model.predict(val[features]))  # threshold 0.5
result = permutation_importance(model, val[features], val.HIGH_DEMAND, scoring="accuracy",
                                n_repeats=REPEATS, random_state=SEED, n_jobs=-1)
table = pd.DataFrame({"feature": features, "accuracy_drop": result.importances_mean,
                      "std_over_shuffles": result.importances_std}
                     ).sort_values("accuracy_drop", ascending=False)
os.makedirs("artifacts/results", exist_ok=True)
table.to_csv("artifacts/results/permutation_importance.csv", index=False)

d = table.iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 6.5))
y = range(len(d))
ax.barh(y, d.accuracy_drop * 100, xerr=d.std_over_shuffles * 100, color="#2a78d6", height=0.7,
        error_kw={"ecolor": "#555555", "capsize": 3, "lw": 1})
for i, (v, s) in enumerate(zip(d.accuracy_drop * 100, d.std_over_shuffles * 100)):
    ax.text(max(v + s, 0) + 0.15, i, f"{v:.2f}", va="center", fontsize=9)
ax.set_yticks(y, [LABELS[f] for f in d.feature])
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Drop in validation accuracy after shuffling (percentage points)")
fig.suptitle("Feature importance", fontsize=18, fontweight="bold")
ax.set_title(f"Permutation importance, gradient boosting. Baseline validation accuracy = {baseline:.1%}")
ax.margins(x=0.1)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, f"Mean of {REPEATS} shuffles; error bars = 1 standard deviation across shuffles. "
         "Threshold 0.5. Related features can share importance.", fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
os.makedirs("artifacts/figures/presentation", exist_ok=True)
fig.savefig("artifacts/figures/presentation/ml6_permutation_importance.png", dpi=200)

print(f"Baseline validation accuracy: {baseline:.4f}")
print((table.assign(drop_points=table.accuracy_drop * 100, std_points=table.std_over_shuffles * 100)
       [["feature", "drop_points", "std_points"]]).round(3).to_string(index=False))
