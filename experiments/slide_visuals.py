"""Slide charts: transformations, training workflow and why tree models fit the data.

Reads training rows only; split sizes and final scores are typed in from the saved results.
Run from the repo root:  python experiments/slide_visuals.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, ORANGE, GREY, INK, PALE = "#2a78d6", "#eb6834", "#a9b4c2", "#14213d", "#d3e2f6"
OUT = "experiments/outputs"
plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.titleweight": "bold", "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

train = pd.read_csv("data/train.csv", low_memory=False)
y = train.HIGH_DEMAND


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=110)
    plt.close(fig)


# ---------- 11a: transformations, before and after ----------
fig = plt.figure(figsize=(15.5, 6.6))
grid = fig.add_gridspec(2, 3, height_ratios=[1, 1], left=0.055, right=0.985, top=0.87, bottom=0.09,
                        wspace=0.28, hspace=0.55)
for x, title in zip([0.03, 0.375, 0.715], ["1. Demand → two classes", "2. Text → numbers",
                                           "3. Rare → one group"]):
    fig.text(x, 0.94, title, fontsize=19, fontweight="bold")

cut = train.REVIEWS_PER_MONTH.median()
ax = fig.add_subplot(grid[0, 0])
v = train.REVIEWS_PER_MONTH[train.REVIEWS_PER_MONTH < 6]
_, _, bars = ax.hist(v, bins=np.arange(0, 6.01, 0.2), color=GREY)
ax.axvline(cut, color=INK, ls="--", lw=2)
ax.text(cut + 0.1, ax.get_ylim()[1] * 0.8, f"cut at {cut:.2f}", fontweight="bold")
ax.set_xlabel("Before: reviews per month")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax = fig.add_subplot(grid[1, 0])
counts = [int((y == 0).sum()), int((y == 1).sum())]
ax.bar(["Low (0)", "High (1)"], counts, color=[GREY, BLUE], width=0.6)
for i, c in enumerate(counts):
    ax.text(i, c / 2, f"{c:,}", ha="center", va="center", fontsize=18, fontweight="bold")
ax.set_xlabel("After: demand class")
ax.set_yticks([])
ax.spines["left"].set_visible(False)

rooms = sorted(train.ROOM_TYPE.unique())  # ordinal codes follow sorted order
ax = fig.add_subplot(grid[:, 1])
ax.set_xlim(0, 10.2)
ax.set_ylim(0, 10)
ax.axis("off")
ax.text(0, 9.9, "Trees: one number code", fontweight="bold")
for i, r in enumerate(rooms):
    yy = 9.1 - i * 0.82
    ax.text(5.6, yy, r, ha="right", va="center")
    ax.annotate("", (7.3, yy), (5.9, yy), arrowprops={"arrowstyle": "->", "color": INK})
    ax.add_patch(Rectangle((7.5, yy - 0.34), 1.1, 0.68, color=PALE))
    ax.text(8.05, yy, str(i), ha="center", va="center", fontweight="bold")
ax.text(0, 5.5, "Logistic regression: one-hot columns", fontweight="bold")
short = ["Entire", "Hotel", "Private", "Shared"]
assert [r.split()[0] for r in rooms] == short
for j, s in enumerate(short):
    ax.text(3.9 + j * 1.6, 4.7, s, ha="center", fontsize=14)
for i, r in enumerate(rooms):
    yy = 3.9 - i * 0.75
    ax.text(3.0, yy, r.split("/")[0].replace(" room", ""), ha="right", va="center")
    for j in range(len(rooms)):
        ax.add_patch(Rectangle((3.25 + j * 1.6, yy - 0.33), 1.3, 0.66, color=BLUE if i == j else "#eceff4"))
        ax.text(3.9 + j * 1.6, yy, "1" if i == j else "0", ha="center", va="center",
                color="white" if i == j else INK, fontweight="bold")
ax.text(0, 0.0, "Logistic regression also scales numbers;\ntrees use them unchanged.", fontsize=14)

sizes = train.NEIGHBOURHOOD.value_counts()
rare = sizes[sizes < 30]
ax = fig.add_subplot(grid[0, 2])
ax.bar(range(len(sizes)), sizes.values, width=1, color=[ORANGE if s < 30 else GREY for s in sizes.values])
ax.set_yscale("log")
ax.axhline(30, color=INK, ls="--", lw=1.5)
ax.set_xticks([])
ax.set_ylabel("Rows (log)")
ax.set_xlabel(f"Before: {len(sizes)} neighbourhoods")
ax.text(len(sizes) * 0.98, 400, f"{len(rare)} have under 30 rows", ha="right", color=INK, fontweight="bold")
ax = fig.add_subplot(grid[1, 2])
ax.bar(["Kept as is", "One rare group"], [len(sizes) - len(rare), 1], color=[GREY, ORANGE], width=0.6)
ax.text(0, (len(sizes) - len(rare)) / 2, f"{len(sizes) - len(rare)}", ha="center", va="center", fontsize=20,
        fontweight="bold")
ax.text(1, 6, f"1 group\n{rare.sum():,} rows", ha="center", va="bottom", fontweight="bold")
ax.set_xlabel("After: categories the model sees")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
save(fig, "11a_transforms")
print("neighbourhoods", len(sizes), "rare", len(rare), "rare rows", int(rare.sum()), "rooms", rooms)

# ---------- 11b: data funnel and training steps ----------
parts = {"Train": len(train), "Validation": 10808, "Test": 13510}
total = sum(parts.values())
assert total == 67548
fig, ax = plt.subplots(figsize=(15.5, 6.6))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")
ax.text(1, 57, f"{total:,} listings, split once (repeats removed first)", fontsize=22, fontweight="bold")
left = 1
for (name, n), color in zip(parts.items(), [BLUE, "#86b4ea", ORANGE]):
    w = 98 * n / total
    ax.add_patch(Rectangle((left, 42), w - 0.4, 12, color=color))
    ax.text(left + w / 2, 50, name, ha="center", va="center", fontsize=21, color=INK if name != "Train" else "white")
    ax.text(left + w / 2, 45.5, f"{n:,}", ha="center", va="center", fontsize=28, fontweight="bold",
            color=INK if name != "Train" else "white")
    left += w
steps = [("1  Train", "57", "model versions\ntuned on training", BLUE),
         ("2  Pick", "0.781", "best validation AUC:\ngradient boosting", BLUE),
         ("3  Retrain", "54,038", "training + validation,\nsame settings", BLUE),
         ("4  Test", "71.1%", "accuracy on\n13,510 unused rows", ORANGE)]
for i, (head, big, small, color) in enumerate(steps):
    x = 1 + i * 25
    ax.add_patch(FancyBboxPatch((x + 0.5, 4), 21, 30, boxstyle="round,pad=0,rounding_size=1.5", fc="white",
                                ec=color, lw=3))
    ax.text(x + 11, 29, head, ha="center", va="center", fontsize=22, fontweight="bold")
    ax.text(x + 11, 19.5, big, ha="center", va="center", fontsize=52, fontweight="bold", color=color)
    ax.text(x + 11, 9.5, small, ha="center", va="center", fontsize=17, linespacing=1.4)
    if i < 3:
        ax.annotate("", (x + 25.4, 19), (x + 21.8, 19), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2.5})
save(fig, "11b_workflow")

# ---------- 11c: why tree models ----------
fig = plt.figure(figsize=(16, 7.4))
grid = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.93, bottom=0.085, wspace=0.27, hspace=0.62)


def rate_axis(ax):
    ax.set_ylim(0, 85)
    ax.set_ylabel("% high demand")
    ax.axhline(100 * y.mean(), color=GREY, ls=":", lw=1.5)


def label_points(ax, xs, values, color=INK, below=False):
    for x, v in zip(xs, values):
        ax.annotate(f"{v:.0f}%", (x, v), textcoords="offset points", xytext=(0, -20 if below else 9),
                    ha="center", fontsize=14, fontweight="bold", color=color)


host = pd.cut(train.CALCULATED_HOST_LISTINGS_COUNT, [0, 1, 2, 5, 20, np.inf], labels=["1", "2", "3–5", "6–20", "21+"])
rates = 100 * y.groupby(host, observed=True).mean()
ax = fig.add_subplot(grid[0, 0])
ax.plot(range(len(rates)), rates, "o-", color=BLUE, lw=3, ms=9)
label_points(ax, range(len(rates)), rates)
ax.set_xticks(range(len(rates)), rates.index)
ax.set_xlim(-0.4, len(rates) - 0.6)
ax.set_title("Rises, then falls")
ax.set_xlabel("Host's number of listings")
rate_axis(ax)
print(rates.round(1).to_dict())

avail = pd.cut(train.AVAILABILITY_365, [-1, 0, 30, 90, 180, 365], labels=["0", "1–30", "31–90", "91–180", "181+"])
rates = 100 * y.groupby(avail, observed=True).mean()
ax = fig.add_subplot(grid[0, 1])
ax.bar(range(len(rates)), rates, color=[ORANGE] + [BLUE] * 4, width=0.7)
label_points(ax, range(len(rates)), rates)
ax.set_xticks(range(len(rates)), rates.index)
ax.set_title("Sharp jump")
ax.set_xlabel("Available days a year")
rate_axis(ax)
print(rates.round(1).to_dict())

some = pd.cut(train.AVAILABILITY_365, [-1, 0, 30], labels=["0", "1–30"])
ax = fig.add_subplot(grid[0, 2])
for name, mask, color, below in [("1–3 nights", train.MINIMUM_NIGHTS <= 3, BLUE, False),
                                 ("30 nights", train.MINIMUM_NIGHTS == 30, ORANGE, True)]:
    rates = 100 * y[mask].groupby(some[mask], observed=True).mean()
    ax.plot([0, 1], rates, "o-", color=color, lw=3, ms=9)
    label_points(ax, [0, 1], rates, below=below)
    ax.text(1.12, rates.iloc[1], name, va="center", fontweight="bold")
    print(name, rates.round(1).to_dict())
ax.set_xticks([0, 1], ["0", "1–30"])
ax.set_xlim(-0.25, 1.75)
ax.set_title("Features work together")
ax.set_xlabel("Available days a year, by minimum stay")
rate_axis(ax)

ax = fig.add_axes([0.02, 0.04, 0.27, 0.37])
cmap = LinearSegmentedColormap.from_list("demand", [ORANGE, "#e4e4e4", BLUE])
with open("data/nyc_borough_boundaries.geojson") as f:
    shapes = json.load(f)["features"]
for feature in shapes:
    geom = feature["geometry"]
    polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for polygon in polygons:
        for points in polygon:  # this file lists separate land pieces as extra rings
            ring = np.array(points)
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#eef0f3", edgecolor="#6b7686", lw=0.7, zorder=1)
hexes = ax.hexbin(train.LONG, train.LAT, C=100 * y, reduce_C_function=np.mean, gridsize=38, mincnt=30, cmap=cmap,
                  norm=TwoSlopeNorm(vcenter=50, vmin=25, vmax=75), zorder=2)
ax.set_aspect(1.31)
ax.set_xlim(-74.27, -73.69)
ax.set_ylim(40.49, 40.92)
ax.axis("off")
ax.set_title("Patchy location")
bar = fig.colorbar(hexes, ax=ax, fraction=0.04, pad=0.0)
bar.set_label("% high demand", fontsize=13)

cv = {"Logistic\nregression": 0.710, "Random\nforest": 0.781, "Gradient\nboosting": 0.783}
ax = fig.add_axes([0.465, 0.085, 0.51, 0.325])
ax.barh(list(cv)[::-1], list(cv.values())[::-1], color=[BLUE, "#86b4ea", GREY], height=0.65)
for i, v in enumerate(list(cv.values())[::-1]):
    ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=20, fontweight="bold")
ax.set_xlim(0.5, 0.84)
ax.set_title("Result: tree models score higher")
ax.set_xlabel("Cross-validation AUC on training rows (axis starts at 0.5 = guessing)")
save(fig, "11c_why_trees")

# ---------- 11d: the split on its own ----------
fig, ax = plt.subplots(figsize=(15.5, 5.2))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")
left = 1
for (name, n), color, text, use in zip(parts.items(), [BLUE, "#86b4ea", ORANGE], ["white", INK, INK],
                                       ["fit the models", "choose the model", "final score"]):
    w = 98 * n / total
    ax.add_patch(Rectangle((left, 11), w - 0.4, 26, color=color))
    ax.text(left + w / 2, 31, name, ha="center", va="center", fontsize=28, color=text)
    ax.text(left + w / 2, 23.5, f"{n:,}", ha="center", va="center", fontsize=40, fontweight="bold", color=text)
    ax.text(left + w / 2, 16, f"{n / total:.0%}", ha="center", va="center", fontsize=26, color=text)
    ax.text(left + w / 2, 5, use, ha="center", va="center", fontsize=24)
    left += w
save(fig, "11d_split")

# ---------- 11e: clean, remove repeats, then split ----------
fig, ax = plt.subplots(figsize=(15.5, 6.4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")
for x, n, label in [(1, "102,599", "raw rows"), (36, "101,845", "after cleaning"),
                    (71, f"{total:,}", "after removing repeats")]:
    ax.add_patch(Rectangle((x, 42), 28, 18, color="#eef1f6"))
    ax.text(x + 14, 53.5, n, ha="center", va="center", fontsize=36, fontweight="bold", color=INK)
    ax.text(x + 14, 46, label, ha="center", va="center", fontsize=21, color=INK)
for x in (29.8, 64.8):
    ax.annotate("", xy=(x + 5.6, 51), xytext=(x, 51), arrowprops=dict(arrowstyle="-|>", lw=3, color=INK))
ax.text(1, 35.5, "Split", fontsize=22, fontweight="bold", color=INK)
left = 1
for (name, n), color, text, use in zip(parts.items(), [BLUE, "#86b4ea", "#0b2d6b"], ["white", INK, "white"],
                                       ["fit the models", "choose the model", "final score"]):
    w = 98 * n / total
    ax.add_patch(Rectangle((left, 8), w - 0.4, 24, color=color))
    ax.text(left + w / 2, 27, f"{name} {n / total:.0%}", ha="center", va="center", fontsize=23, color=text)
    ax.text(left + w / 2, 16, f"{n:,}", ha="center", va="center", fontsize=36, fontweight="bold", color=text)
    ax.text(left + w / 2, 3, use, ha="center", va="center", fontsize=21, color=INK)
    left += w
save(fig, "11e_split_with_cleaning")

# ---------- 11f: the models, from simplest to most flexible (schematic) ----------
rng = np.random.default_rng(3)
fig, axes = plt.subplots(1, 4, figsize=(15.5, 6.4))
fig.subplots_adjust(0.01, 0.2, 0.99, 0.78, wspace=0.12)
x = np.linspace(0, 10, 200)
curve = 5 + 3 * np.sin(x / 1.8)
px = rng.uniform(0, 10, 45)
py = 5 + 3 * np.sin(px / 1.8) + rng.normal(0, 0.8, 45)
steps = lambda k: 5 + 3 * np.sin((np.floor(x / 10 * k).clip(0, k - 1) + 0.5) * 10 / k / 1.8)
cards = [("Dummy", "the benchmark", "Same answer\nfor every listing"),
         ("Logistic regression", "linear", "One straight-line\nrule"),
         ("Random forest", "trees side by side", "Many trees,\naveraged"),
         ("Gradient boosting", "trees in sequence", "Each tree fixes\nearlier errors")]
for i, (a, (name, kind, how)) in enumerate(zip(axes, cards)):
    a.scatter(px, py, s=26, color=GREY)
    if i == 0:
        a.axhline(5, color=INK, lw=4)
    elif i == 1:
        a.plot(x, np.polyval(np.polyfit(px, py, 1), x), color=INK, lw=4)
    elif i == 2:
        for shift in (-0.7, 0, 0.7):
            a.step(x, steps(6) + shift, color=BLUE, lw=1.3, alpha=0.4)
        a.step(x, steps(6), color=BLUE, lw=4)
    else:
        for k, alpha in [(2, 0.25), (4, 0.5)]:
            a.step(x, steps(k), color=ORANGE, lw=2, alpha=alpha)
        a.step(x, steps(10), color=ORANGE, lw=4)
    a.set_xticks([]); a.set_yticks([]); a.set_ylim(0, 10)
    for s in a.spines.values():
        s.set_color("#c9cfda")
    a.text(0.5, 1.24, name, transform=a.transAxes, ha="center", fontsize=22, fontweight="bold", color=INK)
    a.text(0.5, 1.09, kind, transform=a.transAxes, ha="center", fontsize=18, color=INK)
    a.text(0.5, -0.09, how, transform=a.transAxes, ha="center", va="top", fontsize=20, color=INK)
fig.text(0.99, 0.005, "Sketches of how each method works, not our data.", ha="right", fontsize=14, color="#5b6579")
save(fig, "11f_models")
