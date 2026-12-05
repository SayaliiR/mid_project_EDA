"""Remove repeated listings, split into train/validation/test, then label demand.

Run from the repo root:  python src/01_dedupe_split.py
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

# The same listing appears under different IDs and host IDs, so IDs cannot detect it.
KEY = ["NAME", "LAT", "LONG", "ROOM_TYPE"]
SEED = 42

df = pd.read_csv("data/airbnb_cleaned.csv")
# Keep the lowest ID in each group: deterministic and independent of the target.
dedup = df.sort_values("ID").drop_duplicates(KEY, keep="first").reset_index(drop=True)

# Both splits are balanced on the original label (cut-off 0.48 from the cleaned file),
# because the new cut-off can only be computed after the training rows are chosen.
# 1) 80% development / 20% test
dev_id, test_id = train_test_split(
    dedup["ID"], test_size=0.2, random_state=SEED, stratify=dedup["HIGH_DEMAND"])
# 2) 20% of the development rows become validation
dev = dedup[dedup["ID"].isin(set(dev_id))]
train_id, val_id = train_test_split(
    dev["ID"], test_size=0.2, random_state=SEED, stratify=dev["HIGH_DEMAND"])

split = pd.DataFrame({"ID": dedup["ID"], "SPLIT": "train"})
split.loc[split.ID.isin(set(val_id)), "SPLIT"] = "validation"
split.loc[split.ID.isin(set(test_id)), "SPLIT"] = "test"

# High-demand cut-off: median of the TRAINING rows only, applied to every split.
cutoff = dedup.loc[split.SPLIT == "train", "REVIEWS_PER_MONTH"].median()
dedup["HIGH_DEMAND"] = (dedup["REVIEWS_PER_MONTH"] >= cutoff).astype(int)

assert not dedup.duplicated(KEY).any()
assert split.ID.is_unique
os.makedirs("artifacts/results", exist_ok=True)
os.makedirs("data", exist_ok=True)
dedup.to_csv("data/airbnb_dedup.csv", index=False)
split.to_csv("artifacts/results/split.csv", index=False)
for name in ["train", "validation", "test"]:
    dedup[split.SPLIT == name].to_csv(f"data/{name}.csv", index=False)

# How the key EDA numbers move after removing repeats
def summary(d):
    out = {"rows": len(d),
           "median_reviews_per_month": d.REVIEWS_PER_MONTH.median(),
           "high_demand_share": d.HIGH_DEMAND.mean(),
           "zero_review_share": (d.REVIEWS_PER_MONTH == 0).mean()}
    for c in ["PRICE", "MINIMUM_NIGHTS", "AVAILABILITY_365",
              "CALCULATED_HOST_LISTINGS_COUNT", "NUMBER_OF_REVIEWS"]:
        out[f"spearman_{c}"] = d[c].corr(d.REVIEWS_PER_MONTH, method="spearman")
    for b, g in d.groupby("NEIGHBOURHOOD_GROUP"):
        out[f"median_rpm_{b}"] = g.REVIEWS_PER_MONTH.median()
    return pd.Series(out)

check = pd.DataFrame({"before": summary(df), "after": summary(dedup)})
check.to_csv("artifacts/results/dedupe_eda_check.csv")
print(check.round(3).to_string())
print(f"\nTraining median reviews/month (cut-off): {cutoff}")
print(dedup.groupby(split.SPLIT).HIGH_DEMAND.agg(rows="size", high_demand="sum", share="mean").to_string())
