"""Step 2: how do the features relate to demand? Training rows only, no models.

These are associations, not causes.
Run from the repo root:  python experiments/nonlinear.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.metrics import mutual_info_score

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#555555"
# Diverging scale: red below 50% high demand, grey at 50%, blue above
DIV = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
OUT = "experiments/outputs"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("data/train.csv")
y = df.HIGH_DEMAND
overall = y.mean()


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# Plot 2a: high-demand rate across ranges of the numeric features
inf = np.inf
nights = pd.cut(df.MINIMUM_NIGHTS, [0, 1, 2, 3, 6, 14, 29, 30, inf],
                labels=["1", "2", "3", "4-6", "7-14", "15-29", "30", "31+"])
avail = pd.cut(df.AVAILABILITY_365, [-1, 0, 30, 90, 180, 270, 364, 365],
               labels=["0", "1-30", "31-90", "91-180", "181-270", "271-364", "365"])
hosts = pd.cut(df.CALCULATED_HOST_LISTINGS_COUNT, [0, 1, 2, 5, 20, 100, inf],
               labels=["1", "2", "3-5", "6-20", "21-100", "101+"])
year = df.CONSTRUCTION_YEAR.astype(int).astype(str)
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for ax, (series, title) in zip(axes.flat, [
        (nights, "Minimum nights"), (avail, "Available days in the next 365"),
        (hosts, "Host's number of listings"), (year, "Construction year")]):
    g = y.groupby(series, observed=True).agg(["mean", "size"])
    ax.plot(range(len(g)), g["mean"] * 100, color=BLUE, lw=2, marker="o", ms=7)
    ax.axhline(overall * 100, color=GREY, ls="--", lw=1)
    small = len(g) > 10
    ax.set_xticks(range(len(g)), [str(i) if small else f"{i}\nn={n:,}" for i, n in zip(g.index, g["size"])],
                  rotation=90 if small else 0, fontsize=8)
    if small:
        title += f" (n = {g['size'].min():,} to {g['size'].max():,} per year)"
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.set_ylabel("High-demand listings (%)")
    clean(ax)
fig.suptitle(f"High-demand rate by range, training data (dashed line = overall {overall:.0%}). "
             "Ranges are not equally wide.")
fig.tight_layout()
fig.savefig(f"{OUT}/2a_numeric_patterns.png", dpi=150)

# Plot 2b: minimum nights x availability
rate = y.groupby([nights, avail], observed=False).mean().unstack() * 100
count = y.groupby([nights, avail], observed=False).size().unstack()
shown = rate.where(count >= 30)
fig, ax = plt.subplots(figsize=(11, 7))
im = ax.imshow(shown, cmap=DIV, norm=TwoSlopeNorm(vcenter=overall * 100, vmin=0, vmax=100), aspect="auto")
for i in range(shown.shape[0]):
    for j in range(shown.shape[1]):
        v, n = shown.iat[i, j], int(count.iat[i, j])
        text = f"too few\nn={n}" if np.isnan(v) else f"{v:.0f}%\nn={n:,}"
        dark = not np.isnan(v) and (v < 18 or v > 82)
        ax.text(j, i, text, ha="center", va="center", fontsize=8.5, color="white" if dark else "black")
ax.set_xticks(range(shown.shape[1]), shown.columns)
ax.set_yticks(range(shown.shape[0]), shown.index)
ax.set_xlabel("Available days in the next 365")
ax.set_ylabel("Minimum nights")
ax.set_title("High-demand rate by minimum nights and availability (training data)")
fig.colorbar(im, label="High-demand listings (%)")
fig.tight_layout()
fig.savefig(f"{OUT}/2b_nights_by_availability.png", dpi=150)

# Plot 2c: map
fig, ax = plt.subplots(figsize=(9, 8))
hb = ax.hexbin(df.LONG, df.LAT, C=y * 100, reduce_C_function=np.mean, gridsize=55, mincnt=20,
               cmap=DIV, norm=TwoSlopeNorm(vcenter=overall * 100, vmin=0, vmax=100))
ax.set_aspect(1 / np.cos(np.radians(40.7)))
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("High-demand rate by location\n(training data; areas with under 20 listings hidden)")
fig.colorbar(hb, label="High-demand listings (%)", shrink=0.8)
fig.tight_layout()
fig.savefig(f"{OUT}/2c_location_map.png", dpi=150)

# Plot 2d: categories
cats = ["NEIGHBOURHOOD_GROUP", "ROOM_TYPE", "HOST_TYPE", "HOST_IDENTITY_VERIFIED",
        "INSTANT_BOOKABLE", "CANCELLATION_POLICY", "NEIGHBOURHOOD"]
fig = plt.figure(figsize=(18, 10))
grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.15])
for k, col in enumerate(cats):
    ax = fig.add_subplot(grid[:, 2]) if col == "NEIGHBOURHOOD" else fig.add_subplot(grid[k // 2, k % 2])
    g = y.groupby(df[col].astype(str)).agg(["mean", "size"]).sort_values("mean")
    title = col.replace("_", " ").title()
    if col == "NEIGHBOURHOOD":
        g = g[g["size"] >= 100]
        title = f"Neighbourhood: 10 lowest and 10 highest\nof {len(g)} with at least 100 listings"
        g = pd.concat([g.head(10), g.tail(10)])
    ax.barh([f"{i} (n={n:,})" for i, n in zip(g.index, g["size"])], g["mean"] * 100, color=BLUE, height=0.7)
    ax.axvline(overall * 100, color=GREY, ls="--", lw=1)
    ax.set_xlim(0, 100)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    clean(ax)
fig.supxlabel(f"High-demand listings (%), training data. Dashed line = overall {overall:.0%}.")
fig.tight_layout()
fig.savefig(f"{OUT}/2d_categories.png", dpi=150)

# Plot 2e: Spearman (one-direction trends) beside mutual information (any pattern)
num = ["PRICE", "LAT", "LONG", "CONSTRUCTION_YEAR", "MINIMUM_NIGHTS",
       "CALCULATED_HOST_LISTINGS_COUNT", "AVAILABILITY_365", "RANDOM_NOISE"]
rng = np.random.default_rng(42)
df["RANDOM_NOISE"] = rng.random(len(df))
shuffles = [rng.permutation(y.to_numpy()) for _ in range(20)]
rows = []
for col in num + cats:
    if col in num:
        codes = pd.qcut(df[col], 20, duplicates="drop").cat.codes
    else:
        codes = df[col].astype(str)
    raw = mutual_info_score(codes, y)
    chance = np.mean([mutual_info_score(codes, s) for s in shuffles])
    rows.append({"feature": col, "groups": codes.nunique(), "mi_raw": raw, "mi_from_chance": chance,
                 "mi_above_chance": raw - chance,
                 "spearman": df[col].corr(y, method="spearman") if col in num else np.nan})
rel = pd.DataFrame(rows).sort_values("mi_above_chance", ascending=False)
rel.to_csv("experiments/outputs/nonlinear_scores.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
r = rel.iloc[::-1]
color = r.feature.map({"PRICE": ORANGE, "RANDOM_NOISE": "#222222"}).fillna(BLUE)
axes[0].barh(r.feature, r.spearman.abs().fillna(0), color=color)
for i, (v, signed) in enumerate(zip(r.spearman.abs(), r.spearman)):
    axes[0].text(0 if np.isnan(v) else v, i, " not applicable (category)" if np.isnan(v) else f" {signed:+.3f}",
                 va="center", fontsize=8)
axes[0].set_title("Spearman: strength of a one-direction trend\n(bar = size, label keeps the sign)")
axes[1].barh(r.feature, r.mi_above_chance.clip(lower=0), color=color)
for i, v in enumerate(r.mi_above_chance):
    axes[1].text(max(v, 0), i, f" {v:.4f}", va="center", fontsize=8)
axes[1].set_title("Mutual information above chance: any kind of pattern\n(each feature on its own)")
for ax in axes:
    ax.margins(x=0.18)
    clean(ax)
fig.suptitle("Relationship with high demand, training data. Orange = price, black = random noise. "
             "The two panels use different units.")
fig.tight_layout()
fig.savefig(f"{OUT}/2e_spearman_vs_mutual_info.png", dpi=150)
print(rel.round(4).to_string(index=False))
print("\nnights rates:\n", y.groupby(nights, observed=True).agg(["mean", "size"]).round(3))
print("\navailability rates:\n", y.groupby(avail, observed=True).agg(["mean", "size"]).round(3))
print("\nhost rates:\n", y.groupby(hosts, observed=True).agg(["mean", "size"]).round(3))
