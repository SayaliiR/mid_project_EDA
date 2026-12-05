"""Does price help predict demand? Compare it with every other candidate feature.

Uses data/train.csv only, so validation and test rows play no part in this feature decision.
Run from the repo root:  python src/02_price_test.py         (tests 1 and 2)
                         python src/02_price_test.py --all   (also backup tests 3-5)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
MARGIN = 0.005  # fixed before running: an AUC gain smaller than this is not practically useful

os.makedirs("artifacts/results", exist_ok=True)
df = pd.read_csv("data/train.csv")
print(f"Training rows: {len(df):,}")
y = df.HIGH_DEMAND.to_numpy()
y_log = df.LOG_REVIEWS_PER_MONTH.to_numpy()

NUM = ["PRICE", "LAT", "LONG", "CONSTRUCTION_YEAR", "MINIMUM_NIGHTS",
       "CALCULATED_HOST_LISTINGS_COUNT", "AVAILABILITY_365"]
CAT = ["NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD", "HOST_IDENTITY_VERIFIED",
       "INSTANT_BOOKABLE", "CANCELLATION_POLICY", "ROOM_TYPE", "HOST_TYPE"]
rng = np.random.default_rng(SEED)
df["RANDOM_NOISE"] = rng.random(len(df))  # reference: a column known to be useless
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(df, y))


def prep(cols, scale=False):
    """Encoders are fitted inside each training fold. Rare categories are pooled."""
    num = [c for c in cols if c not in CAT]
    cat = [c for c in cols if c in CAT]
    enc = (OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist") if scale else
           OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1))
    return ColumnTransformer([("num", StandardScaler() if scale else "passthrough", num),
                              ("cat", enc, cat)], sparse_threshold=0)


def model(name, cols):
    if name == "logistic":
        return make_pipeline(prep(cols, True), LogisticRegression(max_iter=3000))
    if name == "random_forest":
        return make_pipeline(prep(cols), RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED))
    return make_pipeline(prep(cols), HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, min_samples_leaf=50, random_state=SEED))


def fold_auc(name, cols, folds=cv):
    return np.array([roc_auc_score(y[te], model(name, cols).fit(df.iloc[tr][cols], y[tr])
                                   .predict_proba(df.iloc[te][cols])[:, 1]) for tr, te in folds])


# Test 1: each feature alone (non-linear model, 5 folds)
alone = pd.DataFrame([{"feature": c, "auc_alone": fold_auc("boosting", [c], cv[:5]).mean()}
                      for c in NUM + CAT + ["RANDOM_NOISE"]]).sort_values("auc_alone", ascending=False)
alone.to_csv("artifacts/results/price_1_each_feature_alone.csv", index=False)
print("\nTEST 1: each feature alone\n", alone.round(4).to_string(index=False))

# Test 2: remove PRICE from the full model (15 paired folds, 3 model families)
full = NUM + CAT
without = [c for c in full if c != "PRICE"]
rows = []
for name in ["logistic", "random_forest", "boosting"]:
    a, b = fold_auc(name, full), fold_auc(name, without)
    d = a - b
    # Corrected resampled t interval (Nadeau-Bengio): folds share data, so a plain interval is too narrow.
    se = np.sqrt((1 / len(d) + 1 / 4) * d.var(ddof=1))
    t = 2.145  # t critical value, 95%, 14 degrees of freedom
    rows.append({"model": name, "auc_with_price": a.mean(), "auc_without_price": b.mean(),
                 "gain_from_price": d.mean(), "ci_low": d.mean() - t * se, "ci_high": d.mean() + t * se})
abl = pd.DataFrame(rows)
abl["gain_below_margin"] = abl.ci_high < MARGIN
abl.to_csv("artifacts/results/price_2_remove_price.csv", index=False)
print("\nTEST 2: remove price\n", abl.round(4).to_string(index=False))

if "--all" not in sys.argv:
    sys.exit()

# Test 3: permutation importance of every feature next to random noise (held-out folds)
cols = full + ["RANDOM_NOISE"]
imps = []
for tr, te in cv[:5]:
    m = model("boosting", cols).fit(df.iloc[tr][cols], y[tr])
    r = permutation_importance(m, df.iloc[te][cols], y[te], scoring="roc_auc",
                               n_repeats=5, random_state=SEED, n_jobs=-1)
    imps.append(r.importances_mean)
imp = pd.DataFrame({"feature": cols, "auc_drop": np.mean(imps, axis=0),
                    "fold_std": np.std(imps, axis=0)}).sort_values("auc_drop", ascending=False)
imp.to_csv("artifacts/results/price_3_permutation_importance.csv", index=False)
print("\nTEST 3: permutation importance\n", imp.round(4).to_string(index=False))

# Test 4: does price matter inside any borough or room type? (price alone, 5 folds)
seg = []
for group in ["NEIGHBOURHOOD_GROUP", "ROOM_TYPE"]:
    for value, g in df.groupby(group):
        if len(g) < 500:
            seg.append({"segment": value, "rows": len(g), "auc_price_alone": np.nan,
                        "spearman_price_demand": np.nan})
            continue
        scores = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED).split(g, g.HIGH_DEMAND):
            m = model("boosting", ["PRICE"]).fit(g.iloc[tr][["PRICE"]], g.HIGH_DEMAND.iloc[tr])
            scores.append(roc_auc_score(g.HIGH_DEMAND.iloc[te], m.predict_proba(g.iloc[te][["PRICE"]])[:, 1]))
        seg.append({"segment": value, "rows": len(g), "auc_price_alone": np.mean(scores),
                    "spearman_price_demand": g.PRICE.corr(g.REVIEWS_PER_MONTH, method="spearman")})
seg = pd.DataFrame(seg)
seg.to_csv("artifacts/results/price_4_within_segments.csv", index=False)
print("\nTEST 4: price within segments\n", seg.round(4).to_string(index=False))

# Test 5: same removal test for the continuous target (not dependent on the median cut-off)
def fold_r2(cols):
    out = []
    for tr, te in cv:
        m = make_pipeline(prep(cols), HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=200, min_samples_leaf=50, random_state=SEED))
        out.append(r2_score(y_log[te], m.fit(df.iloc[tr][cols], y_log[tr]).predict(df.iloc[te][cols])))
    return np.array(out)

a, b = fold_r2(full), fold_r2(without)
reg = pd.DataFrame([{"r2_with_price": a.mean(), "r2_without_price": b.mean(),
                     "gain_from_price": (a - b).mean()}])
reg.to_csv("artifacts/results/price_5_regression.csv", index=False)
print("\nTEST 5: log reviews/month\n", reg.round(4).to_string(index=False))
