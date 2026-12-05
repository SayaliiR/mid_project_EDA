"""Does price relate to any of the other columns? Training rows only, no models.

For each other measurable column: how strongly does it relate to price, compared with the level a
shuffled price would show by chance. A made-up random column is added as a control.
These are associations, not causes.
Run from the repo root:  python experiments/price_relationships.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
SHUFFLES = 20
BLUE, ORANGE, BLACK, GREY = "#2a78d6", "#eb6834", "#222222", "#777777"
OUT = "experiments/outputs"
os.makedirs(OUT, exist_ok=True)

LABELS = {"SERVICE_FEE": "Service fee", "NEIGHBOURHOOD": "Neighbourhood", "NEIGHBOURHOOD_GROUP": "Borough",
          "LAT": "Latitude", "LONG": "Longitude", "MINIMUM_NIGHTS": "Minimum nights",
          "AVAILABILITY_365": "Availability", "CALCULATED_HOST_LISTINGS_COUNT": "Host listing count",
          "HOST_TYPE": "Host type", "ROOM_TYPE": "Room type", "CONSTRUCTION_YEAR": "Construction year",
          "INSTANT_BOOKABLE": "Instant bookable", "CANCELLATION_POLICY": "Cancellation policy",
          "HOST_IDENTITY_VERIFIED": "Host ID verified", "NUMBER_OF_REVIEWS": "Number of reviews",
          "REVIEWS_PER_MONTH": "Reviews per month", "LOG_REVIEWS_PER_MONTH": "Log reviews per month",
          "HIGH_DEMAND": "High demand", "RANDOM_NOISE": "Random noise (made-up column)"}
CATEGORY = ["NEIGHBOURHOOD", "NEIGHBOURHOOD_GROUP", "HOST_TYPE", "ROOM_TYPE", "INSTANT_BOOKABLE",
            "CANCELLATION_POLICY", "HOST_IDENTITY_VERIFIED"]

df = pd.read_csv("data/train.csv", low_memory=False)
rng = np.random.default_rng(SEED)
df["RANDOM_NOISE"] = rng.random(len(df))
price_rank = df.PRICE.rank().to_numpy()


def correlation_ratio(groups, values):
    """Share of the spread in the (ranked) numbers explained by the category, square-rooted."""
    codes = pd.factorize(groups.astype(str))[0]
    counts = np.bincount(codes)
    means = np.bincount(codes, weights=values) / counts
    between = (counts * (means - values.mean()) ** 2).sum()
    return float(np.sqrt(between / ((values - values.mean()) ** 2).sum()))


def relation(col, price_values):
    """Signed Spearman for number columns, correlation ratio on ranks for category columns."""
    if col in CATEGORY:
        return correlation_ratio(df[col], price_values)
    return float(np.corrcoef(df[col].rank().to_numpy(), price_values)[0, 1])


rows = []
shuffled = [rng.permutation(price_rank) for _ in range(SHUFFLES)]
for col in LABELS:
    value = relation(col, price_rank)
    chance = float(np.mean([abs(relation(col, s)) for s in shuffled]))
    rows.append({"column": col, "label": LABELS[col],
                 "measure": "correlation ratio on ranks" if col in CATEGORY else "Spearman",
                 "value": value, "strength": abs(value), "chance_level": chance})
table = pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)
table.to_csv(f"{OUT}/9_price_relationships.csv", index=False)

d = table.iloc[::-1].reset_index(drop=True)
colors = ["#222222" if c == "RANDOM_NOISE" else ORANGE if c == "SERVICE_FEE" else BLUE for c in d.column]
fig, ax = plt.subplots(figsize=(15, 9))
ax.barh(d.label, d.strength, color=colors, height=0.68)
ax.scatter(d.chance_level, range(len(d)), marker="D", s=46, color="white", edgecolor=GREY, lw=1.5, zorder=3)
for i, r in d.iterrows():
    text = f"{r.value:+.3f}" if r.measure == "Spearman" else f"{r.value:.3f}"
    ax.text(max(r.strength, r.chance_level) + 0.012, i, text, va="center", fontsize=11)
ax.set_xlim(0, 1.12)
ax.set_xlabel("Relationship strength with price (0 = none, 1 = strongest)", fontsize=12)
ax.tick_params(axis="y", labelsize=12)
ax.grid(axis="x", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[plt.Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=GREY,
                              markeredgewidth=1.5, markersize=8, label="Level expected by chance (price shuffled)")],
          loc="lower right", frameon=False, fontsize=11)
ax.set_title("How strongly price relates to each other column (training data)", fontsize=16, pad=14)
fig.text(0.01, 0.012, f"{len(df):,} training rows. Number columns: Spearman (printed with + or − sign, bar shows size). "
         "Category columns: correlation ratio on ranked prices.\nThe correlation ratio is not chance-corrected, so the "
         "diamond shows what shuffled prices score. The 4 ID and name columns are not measured. "
         "Associations, not causes.", fontsize=10.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/9_price_relationships.png", dpi=150)
plt.close(fig)

pd.set_option("display.width", 200)
print(table.round(4).to_string(index=False))
excess = (table.strength - table.chance_level)
print("\nabove chance by more than 0.05:", table[excess > 0.05].label.tolist())
