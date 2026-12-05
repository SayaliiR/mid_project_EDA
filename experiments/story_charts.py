"""Charts that tell the story before the model: data, gaps, outliers, balance, features, PCA, price, workflow.

Reads training and validation data and saved result files. Does not read the test file, and trains no model.
Missing-value counts are the ones recorded by notebooks/EDA_Project_Data_Cleaning.ipynb on the raw file.
Run from the repo root:  python experiments/story_charts.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BLUE, ORANGE, GREEN, VIOLET, GREY, INK = "#2a78d6", "#eb6834", "#1baa7a", "#4a3aa7", "#a9b4c2", "#222222"
OUT = "experiments/outputs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.spines.top": False, "axes.spines.right": False})

train = pd.read_csv("data/train.csv", low_memory=False)
val = pd.read_csv("data/validation.csv", low_memory=False)
y = train.HIGH_DEMAND
with open("artifacts/model/selection.json") as f:
    FEATURES = json.load(f)["features"]


def save(fig, name, note, bottom=0.06):
    fig.text(0.008, 0.012, note, fontsize=10.5, color="#3d4a63")
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(f"{OUT}/{name}.png", dpi=150)
    plt.close(fig)


# ---------- 10a: what the data looks like ----------
fig, axes = plt.subplots(2, 3, figsize=(14, 6.6))
for ax, (col, title, upper, step) in zip(axes[0], [
        ("REVIEWS_PER_MONTH", "Reviews per month (our demand measure)", 8, 0.25),
        ("MINIMUM_NIGHTS", "Minimum nights", 40, 1),
        ("AVAILABILITY_365", "Available days in the next 365", 366, 10)]):
    values = train[col]
    ax.hist(values[values < upper], bins=np.arange(0, upper + step, step), color=BLUE)
    cut = (values >= upper).mean()
    ax.set_title(title + (f"\n{cut:.1%} are {upper} or more, not shown" if cut and upper < 366 else ""))
    ax.set_ylabel("Listings")
axes[1, 0].hist(train.PRICE, bins=24, color=BLUE)
axes[1, 0].set_title("Price ($)")
axes[1, 0].set_ylabel("Listings")
for ax, col, title in [(axes[1, 1], "ROOM_TYPE", "Room type"), (axes[1, 2], "NEIGHBOURHOOD_GROUP", "Borough")]:
    counts = train[col].value_counts().iloc[::-1]
    ax.barh(counts.index, counts.values, color=BLUE, height=0.7)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=11)
    ax.set_title(title)
    ax.set_xlim(0, counts.max() * 1.22)
save(fig, "10a_data_overview", f"{len(train):,} training rows, after cleaning and removing repeated listings.")

# ---------- 10b: missing values in the raw file ----------
with open("notebooks/EDA_Project_Data_Cleaning.ipynb") as f:
    cells = json.load(f)["cells"]
source = next(c for c in cells if c["cell_type"] == "code" and "check for missing values" in "".join(c["source"]))
text = "".join("".join(o.get("data", {}).get("text/plain", "")) for o in source["outputs"])
gaps = {}
for line in text.splitlines():
    parts = line.rsplit(None, 1)
    if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
        gaps[parts[0].strip()] = int(parts[1])
assert len(gaps) == 23, len(gaps)
RAW_ROWS = 102599
HANDLING = {"Column dropped": (GREY, ["license", "house_rules", "last review", "country", "country code",
                                      "review rate number"]),
            "Filled: median or most common": (BLUE, ["availability 365", "minimum nights", "Construction year",
                                                     "calculated host listings count", "neighbourhood",
                                                     "cancellation_policy", "host_identity_verified",
                                                     "instant_bookable"]),
            "Recovered from another column": (GREEN, ["price", "service fee", "neighbourhood group"]),
            "Rule or label (0 or 'Unknown')": (VIOLET, ["reviews per month", "NAME", "host name"]),
            "Rows dropped": (ORANGE, ["number of reviews", "lat", "long"])}
colour = {c: col for col, names in HANDLING.values() for c in names}
assert set(colour) == set(gaps)
NOTES = {"reviews per month": "0 if no reviews", "price": "from service fee, then median",
         "service fee": "from price, then median", "neighbourhood group": "from neighbourhood"}
order = sorted(gaps, key=gaps.get)
fig, ax = plt.subplots(figsize=(14, 7.4))
share = [gaps[c] / RAW_ROWS * 100 for c in order]
ax.barh(order, share, color=[colour[c] for c in order], height=0.72)
for i, c in enumerate(order):
    extra = f"  ({NOTES[c]})" if c in NOTES else ""
    pct = f"{share[i]:.1f}%" if share[i] >= 0.1 else "<0.1%"
    ax.text(share[i] + 0.6, i, f"{gaps[c]:,} · {pct}{extra}", va="center", fontsize=10.5)
ax.set_xlim(0, 128)
ax.set_xlabel("Share of raw rows with no value (%)")
ax.tick_params(axis="y", labelsize=11)
ax.legend(handles=[Patch(color=c, label=n) for n, (c, _) in HANDLING.items()], loc="lower right", frameon=False,
          fontsize=12, title="What we did")
ax.set_title("23 of 26 raw columns had gaps")
save(fig, "10b_missing", f"Counts from the raw file ({RAW_ROWS:,} rows), recorded in our cleaning notebook. \nImpossible "
     "minimum nights and availability were also cleared, then filled with the median. No 'was missing' flag columns.", 0.08)

# ---------- 10c: outliers ----------
fig, axes = plt.subplots(1, 4, figsize=(14, 5.6))
for ax, (col, title, log) in zip(axes, [("MINIMUM_NIGHTS", "Minimum nights", True),
                                       ("CALCULATED_HOST_LISTINGS_COUNT", "Host's listing count", True),
                                       ("AVAILABILITY_365", "Availability (days)", False),
                                       ("PRICE", "Price ($)", False)]):
    v = train[col]
    q1, q3 = v.quantile([.25, .75])
    flagged = ((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).mean()
    ax.boxplot(v, widths=0.5, patch_artist=True, boxprops={"facecolor": "#cfe0f6"}, medianprops={"color": INK, "lw": 2},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": ORANGE, "markeredgecolor": "none"})
    if log:
        ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_title(f"{title}\n{flagged:.1%} flagged" + (" (log scale)" if log else ""))
save(fig, "10c_outliers", "Training rows. Orange dots fall outside 1.5 times the box height (the usual box-plot rule). "
     "\nWe removed only impossible values and kept plausible long tails; tree splits depend on order, not size.", 0.09)

# ---------- 10d: class balance ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
parts = [("Training", train), ("Validation", val)]
for i, (name, d) in enumerate(parts):
    for offset, label, colr, value in [(-0.2, "Low demand", GREY, 0), (0.2, "High demand", BLUE, 1)]:
        n = int((d.HIGH_DEMAND == value).sum())
        ax.bar(i + offset, n / len(d) * 100, width=0.38, color=colr, label=label if i == 0 else None)
        ax.text(i + offset, n / len(d) * 100 + 1, f"{n / len(d):.1%}\n{n:,}", ha="center", fontsize=11)
ax.set_xticks(range(len(parts)), [p[0] for p in parts])
ax.set_ylim(0, 72)
ax.set_ylabel("Share of listings (%)")
ax.legend(frameon=False, ncol=2, loc="upper left")
ax.set_title("The two classes are balanced")
cutoff = train.REVIEWS_PER_MONTH.median()
ax = axes[1]
bins = np.arange(0, 6.01, 0.1)
v = train.REVIEWS_PER_MONTH
ax.hist(v[(v < 6) & (y == 0)], bins=bins, color=GREY, label="Low demand")
ax.hist(v[(v < 6) & (y == 1)], bins=bins, color=BLUE, label="High demand")
ax.axvline(cutoff, color=INK, ls="--", lw=1.5)
ax.text(cutoff + 0.08, ax.get_ylim()[1] * 0.9, f"cut-off {cutoff:.2f} = training median", fontsize=12)
ax.set_xlabel("Reviews per month")
ax.set_ylabel("Listings")
ax.legend(frameon=False, loc="center right")
ax.set_title("Where we cut demand into two classes")
save(fig, "10d_class_balance", f"{(v >= 6).mean():.1%} of training listings have 6 or more reviews a month and are not "
     "shown on the right. Balanced classes, so no resampling.")

# ---------- 10e: redundant columns and new features ----------
pairs = pd.read_csv(f"{OUT}/8_relationship_values.csv")
wanted = [("NEIGHBOURHOOD", "NEIGHBOURHOOD_GROUP", "Neighbourhood ~ borough"),
          ("LAT", "NEIGHBOURHOOD", "Neighbourhood ~ latitude"),
          ("CALCULATED_HOST_LISTINGS_COUNT", "HOST_TYPE", "Host type ~ listing count"),
          ("LONG", "NEIGHBOURHOOD", "Neighbourhood ~ longitude"),
          ("PRICE", "SERVICE_FEE", "Price ~ service fee")]
values = []
for a, b, label in wanted:
    m = pairs[((pairs.column_a == a) & (pairs.column_b == b)) | ((pairs.column_a == b) & (pairs.column_b == a))]
    values.append((label, float(m.strength.iloc[0])))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
labels, strength = zip(*values[::-1])
ax.barh(labels, strength, color=[ORANGE if "Price" in lab else BLUE for lab in labels], height=0.65)
for i, s in enumerate(strength):
    ax.text(s + 0.01, i, f"{s:.3f}", va="center", fontsize=11)
ax.set_xlim(0, 1.18)
ax.set_xlabel("Relationship strength (1 = same information)")
ax.set_title("Overlapping columns\nblue: kept both · orange: dropped both")
exp = pd.read_csv(f"{OUT}/feature_experiments.csv").set_index("experiment")
ax = axes[1]
names = [("A: stay rules (+3)", "Stay-rule features (+3)"), ("B: location (+6)", "Location features (+6)")]
for i, (key, label) in enumerate(names[::-1]):
    r = exp.loc[key]
    ax.plot([r.ci_low, r.ci_high], [i, i], color=BLUE, lw=3)
    ax.plot(r.auc_change, i, "o", color=BLUE, ms=11)
    ax.text(r.auc_change, i + 0.17, f"{r.auc_change:+.4f}", ha="center", fontsize=12)
ax.set_yticks([0, 1], [n[1] for n in names[::-1]])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(-0.002, 0.0065)
ax.axvline(0, color=INK, lw=1)
ax.axvline(0.005, color="#555555", ls="--", lw=1.2)
ax.text(0.00495, -0.45, "needed to keep (+0.005)", fontsize=11, ha="right")
ax.set_xlabel("Change in validation AUC (line = 95% interval)")
ax.set_title("New combined features added little\nneither reached the bar set in advance")
save(fig, "10e_features", "Left: training rows; the measure differs by column type. Right: gradient boosting, "
     "validation set. We did not test removing the overlapping location or host columns.")

# ---------- 10f: PCA ----------
CAT = [c for c in FEATURES if train[c].dtype in ("object", "bool")]
NUM = [c for c in FEATURES if c not in CAT]
numbers = StandardScaler().fit_transform(train[NUM])
everything = ColumnTransformer([("n", StandardScaler(), NUM),
                                ("c", OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist"), CAT)],
                               sparse_threshold=0).fit_transform(train[FEATURES])
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
ax = axes[0]
for X, label, colr, marker in [(numbers, f"{len(NUM)} number features", BLUE, "o"),
                               (everything, f"All {len(FEATURES)}, one-hot ({everything.shape[1]} columns)", ORANGE, "s")]:
    cum = np.cumsum(PCA().fit(X).explained_variance_ratio_)[:15] * 100
    ax.plot(range(1, len(cum) + 1), cum, marker=marker, color=colr, lw=2, label=label)
ax.axhline(90, color="#555555", ls="--", lw=1)
ax.text(10.5, 91.5, "90% of variation", fontsize=11)
ax.set_xlabel("Components kept")
ax.set_ylabel("Variation kept (%)")
ax.set_ylim(0, 104)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Hard to compress")
pca = PCA(2).fit(numbers)
Z = pca.transform(numbers)
pick = np.random.default_rng(42).choice(len(train), 4000, replace=False)
ax = axes[1]
for value, label, colr, marker in [(0, "Low demand", ORANGE, "x"), (1, "High demand", BLUE, "o")]:
    sel = pick[y.to_numpy()[pick] == value]
    ax.scatter(Z[sel, 0], Z[sel, 1], s=12, alpha=0.35, color=colr, marker=marker, label=label)
ax.set_xlim(*np.percentile(Z[:, 0], [0.5, 99.5]))
ax.set_ylim(*np.percentile(Z[:, 1], [0.5, 99.5]))
ax.set_xlabel(f"Component 1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"Component 2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.legend(frameon=False, markerscale=2)
ax.set_title("Classes overlap in two components")
save(fig, "10f_pca", "Training rows, standardised. Right: 6 number features, random sample of 4,000, extreme 1% of "
     "each axis cut off. PCA ignores the demand label.")

# ---------- 10g: why not price ----------
alone = pd.read_csv("artifacts/results/price_1_each_feature_alone.csv")
removal = pd.read_csv("artifacts/results/price_2_remove_price.csv")
NICE = {"MINIMUM_NIGHTS": "Minimum nights", "AVAILABILITY_365": "Availability",
        "CALCULATED_HOST_LISTINGS_COUNT": "Host listing count", "NEIGHBOURHOOD": "Neighbourhood", "LONG": "Longitude",
        "HOST_TYPE": "Host type", "LAT": "Latitude", "NEIGHBOURHOOD_GROUP": "Borough", "ROOM_TYPE": "Room type",
        "CONSTRUCTION_YEAR": "Construction year", "PRICE": "PRICE", "CANCELLATION_POLICY": "Cancellation policy",
        "RANDOM_NOISE": "Random noise", "HOST_IDENTITY_VERIFIED": "Host ID verified",
        "INSTANT_BOOKABLE": "Instant bookable"}
fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1.1, 1.25, 0.95]})
ax = axes[0]
decile = pd.qcut(train.PRICE, 10, labels=False)
rate = y.groupby(decile).mean() * 100
price_mid = train.PRICE.groupby(decile).median()
bands = pd.cut(train.MINIMUM_NIGHTS, [0, 1, 2, 3, 6, 14, 29, 30, np.inf])
night_rate = y.groupby(bands, observed=True).mean() * 100
ax.axhspan(night_rate.min(), night_rate.max(), color="#cfe0f6", zorder=0)
ax.text(4.5, night_rate.max() - 3.5, f"for comparison, minimum nights\nspans {night_rate.min():.0f}% to {night_rate.max():.0f}%",
        ha="center", va="top", fontsize=11)
ax.plot(range(10), rate, color=ORANGE, marker="s", lw=2.5)
ax.set_xticks([0, 9], [f"cheapest tenth\n~${price_mid.iloc[0]:,.0f}", f"dearest tenth\n~${price_mid.iloc[-1]:,.0f}"], fontsize=11)
ax.set_ylim(0, 80)
ax.set_ylabel("High-demand listings (%)")
ax.set_title(f"1. Demand stays flat as price rises\n{rate.min():.0f}% to {rate.max():.0f}% across price tenths")
ax = axes[1]
a = alone.sort_values("auc_alone")
ax.barh([NICE[f] for f in a.feature], a.auc_alone - 0.5, left=0.5, height=0.72,
        color=[ORANGE if f == "PRICE" else INK if f == "RANDOM_NOISE" else GREY for f in a.feature])
for i, v in enumerate(a.auc_alone):
    ax.text(max(v, 0.5) + 0.003, i, f"{v:.3f}", va="center", fontsize=10)
ax.axvline(0.5, color=INK, ls="--", lw=1)
ax.set_xlim(0.48, 0.70)
ax.tick_params(axis="y", labelsize=11)
ax.set_xlabel("AUC using only this feature (0.5 = guessing)")
ax.set_title("2. Alone, price is like random noise\ncompared with all 13 other features")
ax = axes[2]
x = np.arange(len(removal))
for offset, col, label, colr in [(-0.19, "auc_with_price", "With price", ORANGE),
                                 (0.19, "auc_without_price", "Without price", BLUE)]:
    ax.bar(x + offset, removal[col], width=0.36, color=colr, label=label)
    for i, v in enumerate(removal[col]):
        ax.text(i + offset, v + 0.01, f"{v:.3f}", ha="center", fontsize=10, rotation=90, va="bottom")
ax.set_xticks(x, ["Logistic", "Random\nforest", "Gradient\nboosting"], fontsize=11)
ax.set_ylim(0, 1.05)
ax.set_ylabel("AUC")
ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
ax.set_title("3. Removing price loses nothing\nthree models")
save(fig, "10g_why_not_price", "Training rows only. Tests 2 and 3 are cross-validated; test 2 uses gradient boosting and "
     "its axis starts near 0.5. Price also relates to no other column except service fee. Associations, not causes.")

# ---------- 10h: training workflow ----------
fig, ax = plt.subplots(figsize=(14, 5.6))
ax.set_xlim(0, 14)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, yy, w, h, title, body, colr):
    ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=colr, lw=2.5))
    ax.text(x + w / 2, yy + h - 0.3, title, ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(x + w / 2, yy + (h - 0.5) / 2, body, ha="center", va="center", fontsize=12, linespacing=1.5)


def arrow(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.8})


box(0.1, 3.3, 3.2, 2.0, "Split", "Repeats removed first\n67,548 listings\n20% test set aside\nthen 20% validation", GREY)
box(3.85, 3.3, 3.0, 2.0, "1. Train", f"{len(train):,} training rows\ngrid search (logistic)\nrandom search (trees)\n57 versions", BLUE)
box(7.4, 3.3, 3.0, 2.0, "2. Pick the best", f"{len(val):,} validation rows\ncompare AUC and gap\nthreshold 0.51\n→ gradient boosting", BLUE)
box(10.95, 3.3, 2.95, 2.0, "3. Retrain", "training + validation\n54,038 rows\nsame settings", BLUE)
box(10.95, 0.5, 2.95, 1.8, "Test", "13,510 rows\nnot used to fit or pick\nfinal scores", ORANGE)
box(3.85, 0.5, 3.0, 1.8, "Extra check", "5-fold cross-validation\non training rows\n(run after the test)", GREY)
for a, b in [((3.32, 4.3), (3.82, 4.3)), ((6.87, 4.3), (7.37, 4.3)), ((10.42, 4.3), (10.92, 4.3)),
             ((12.42, 3.27), (12.42, 2.33)), ((5.35, 3.27), (5.35, 2.33))]:
    arrow(a, b)
fig.tight_layout()
fig.savefig(f"{OUT}/10h_workflow.png", dpi=150)
plt.close(fig)

print("price tenth rates:", rate.round(1).tolist())
print("price tenth median prices:", price_mid.tolist())
print("nights band rates:", night_rate.round(1).tolist())
print("validation high share:", round(val.HIGH_DEMAND.mean(), 4))
