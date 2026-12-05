"""How do all 23 columns relate to each other? Training rows only, no models.

Chart 8a: one feature map (each dot is a column; closer = more strongly related).
Chart 8b: one relationship matrix with the actual values.
These are associations, not causes.
Run from the repo root:  python experiments/correlation_all.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.manifold import MDS

SEED = 42
LINE_MIN = 0.30   # display cut-off for lines on the map (not a significance test)
PRINT_MIN = 0.10  # print matrix values of at least this strength
OUT = "experiments/outputs"
os.makedirs(OUT, exist_ok=True)

# column: (label, group, type). Order here is the order in the matrix.
COLUMNS = {
    "MINIMUM_NIGHTS": ("Minimum nights", "model", "number"),
    "AVAILABILITY_365": ("Availability", "model", "number"),
    "CALCULATED_HOST_LISTINGS_COUNT": ("Host listing count", "model", "number"),
    "HOST_TYPE": ("Host type", "model", "category"),
    "LAT": ("Latitude", "model", "number"),
    "LONG": ("Longitude", "model", "number"),
    "NEIGHBOURHOOD": ("Neighbourhood", "model", "category"),
    "NEIGHBOURHOOD_GROUP": ("Borough", "model", "category"),
    "ROOM_TYPE": ("Room type", "model", "category"),
    "CONSTRUCTION_YEAR": ("Construction year", "model", "number"),
    "INSTANT_BOOKABLE": ("Instant bookable", "model", "category"),
    "CANCELLATION_POLICY": ("Cancellation policy", "model", "category"),
    "HOST_IDENTITY_VERIFIED": ("Host ID verified", "model", "category"),
    "HIGH_DEMAND": ("High demand", "target", "number"),
    "REVIEWS_PER_MONTH": ("Reviews per month", "target", "number"),
    "LOG_REVIEWS_PER_MONTH": ("Log reviews per month", "target", "number"),
    "NUMBER_OF_REVIEWS": ("Number of reviews", "leakage", "number"),
    "PRICE": ("Price", "left_out", "number"),
    "SERVICE_FEE": ("Service fee", "left_out", "number"),
    "ID": ("Listing ID", "id", "id"),
    "HOST_ID": ("Host ID", "id", "id"),
    "NAME": ("Listing name", "id", "id"),
    "HOST_NAME": ("Host name", "id", "id"),
}
GROUPS = {"model": ("Model feature (13) ★", "#2a78d6", "o"),
          "target": ("Target-related (3)", "#eb6834", "D"),
          "leakage": ("Leakage (1)", "#4a3aa7", "X"),
          "left_out": ("Price columns, left out (2)", "#1baa7a", "s")}

df = pd.read_csv("data/train.csv", low_memory=False)
assert set(df.columns) == set(COLUMNS), set(df.columns) ^ set(COLUMNS)
cols = list(COLUMNS)
used = [c for c in cols if COLUMNS[c][2] != "id"]
ranks = {c: df[c].rank().to_numpy() for c in used if COLUMNS[c][2] == "number"}


def correlation_ratio(groups, values):
    """Share of the spread in the (ranked) numbers explained by the category, square-rooted."""
    codes = pd.factorize(groups.astype(str))[0]
    counts = np.bincount(codes)
    means = np.bincount(codes, weights=values) / counts
    between = (counts * (means - values.mean()) ** 2).sum()
    return float(np.sqrt(between / ((values - values.mean()) ** 2).sum()))


def cramers_v(a, b):
    """Cramer's V with the Bergsma correction for chance."""
    table = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(float)
    n = table.sum()
    expected = np.outer(table.sum(1), table.sum(0)) / n
    phi2 = ((table - expected) ** 2 / expected).sum() / n
    r, k = table.shape
    phi2 = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    r, k = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(r - 1, k - 1)))


def relation(a, b):
    ta, tb = COLUMNS[a][2], COLUMNS[b][2]
    # high demand is a yes/no label: treated as a category when paired with a category
    if ta == "number" and tb == "number":
        return "Spearman", float(np.corrcoef(ranks[a], ranks[b])[0, 1])
    if ta == "category" and tb == "category" or "HIGH_DEMAND" in (a, b):
        return "Cramer's V (corrected)", cramers_v(df[a], df[b])
    cat, num = (a, b) if ta == "category" else (b, a)
    return "Correlation ratio on ranks", correlation_ratio(df[cat], ranks[num])


strength = pd.DataFrame(np.nan, index=cols, columns=cols)
value = strength.copy()
rows = []
for i, a in enumerate(used):
    strength.loc[a, a] = value.loc[a, a] = 1.0
    for b in used[i + 1:]:
        measure, v = relation(a, b)
        value.loc[a, b] = value.loc[b, a] = v
        strength.loc[a, b] = strength.loc[b, a] = min(abs(v), 1.0)
        rows.append({"column_a": a, "column_b": b, "measure": measure, "value": v, "strength": min(abs(v), 1.0)})
pairs = pd.DataFrame(rows).sort_values("strength", ascending=False)
pairs.to_csv(f"{OUT}/8_relationship_values.csv", index=False)

# The correlation ratio is not corrected for chance: measure what shuffled data scores
rng = np.random.default_rng(SEED)
chance = np.mean([correlation_ratio(df.NEIGHBOURHOOD, rng.permutation(ranks["MINIMUM_NIGHTS"])) for _ in range(20)])

# ---------------- 8b: relationship matrix ----------------
blues = LinearSegmentedColormap.from_list("blues", ["#f7f9fc", "#86b6ef", "#2a78d6", "#0d366b"])
n = len(cols)
fig, ax = plt.subplots(figsize=(17, 15.5))
im = ax.imshow(np.ma.masked_invalid(strength.to_numpy(float)), cmap=blues, vmin=0, vmax=1)
for i, a in enumerate(cols):
    for j, b in enumerate(cols):
        s = strength.loc[a, b]
        if np.isnan(s):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#d4d4d1", edgecolor="none"))
        elif i != j and s >= PRINT_MIN:
            signed = (COLUMNS[a][2] == COLUMNS[b][2] == "number")
            v = value.loc[a, b]
            text = f"{v:+.2f}" if signed else f"{v:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color="white" if s > 0.55 else "#0b0b0b")
labels = [COLUMNS[c][0] + (" ★" if COLUMNS[c][1] == "model" else "") for c in cols]
ax.set_xticks(range(n), labels, rotation=55, ha="right", fontsize=11)
ax.set_yticks(range(n), labels, fontsize=11)
ax.set_xticks(np.arange(-0.5, n), minor=True)
ax.set_yticks(np.arange(-0.5, n), minor=True)
ax.grid(which="minor", color="white", lw=1.5)
ax.tick_params(which="both", length=0)
# separators between column groups
start = 0
for group, name in [("model", "Model features"), ("target", "Target-related"), ("leakage", "Leakage"),
                    ("left_out", "Left out"), ("id", "IDs, names")]:
    size = sum(COLUMNS[c][1] == group for c in cols)
    if start:
        ax.axhline(start - 0.5, color="#0b0b0b", lw=1.4)
        ax.axvline(start - 0.5, color="#0b0b0b", lw=1.4)
    ax.text(start + size / 2 - 0.5, -0.8, name.replace(" ", "\n") if size < 3 else name,
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    start += size
fig.suptitle("Relationship matrix: all 23 columns, training data", fontsize=18, y=0.985)
bar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.015)
bar.set_label("Relationship strength (0 = none, 1 = strongest)", fontsize=11)
fig.text(0.01, 0.01, f"{len(df):,} training rows. ★ = model feature. Number pairs: Spearman (value keeps + or − sign). "
         "Number with category: correlation ratio on ranks.\nCategory with category (and high demand with "
         "category): Cramér's V corrected for chance. Different measures are not directly comparable. "
         f"The correlation ratio is not chance-corrected\n(neighbourhood scores about {chance:.2f} even on shuffled "
         f"numbers). Values of {PRINT_MIN:.2f} or more are printed. Grey = ID or name, not measured. "
         "Not evidence of cause.", fontsize=11)
fig.tight_layout(rect=(0, 0.075, 1, 0.95))
fig.savefig(f"{OUT}/8b_relationship_matrix.png", dpi=150)
plt.close(fig)

# ---------------- 8a: feature map ----------------
dist = 1 - strength.loc[used, used].to_numpy(float)
np.fill_diagonal(dist, 0)
xy = MDS(n_components=2, dissimilarity="precomputed", random_state=SEED, n_init=50,
         max_iter=2000, eps=1e-9).fit_transform(dist)
upper = np.triu_indices(len(used), 1)
drawn = np.linalg.norm(xy[:, None] - xy[None], axis=2)[upper]
true = dist[upper]
rank_match = float(pd.Series(true).rank().corr(pd.Series(drawn).rank()))
typical_error = float(np.median(np.abs(drawn - true)))
pos = {c: xy[i] for i, c in enumerate(used)}

fig = plt.figure(figsize=(17, 11))
ax = fig.add_axes([0.02, 0.08, 0.72, 0.82])
for _, p in pairs[pairs.strength >= LINE_MIN].iloc[::-1].iterrows():
    a, b = pos[p.column_a], pos[p.column_b]
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#8a8a86", lw=0.8 + 6 * (p.strength - LINE_MIN),
            alpha=0.55, zorder=1, solid_capstyle="round")
for group, (name, color, marker) in GROUPS.items():
    pts = np.array([pos[c] for c in used if COLUMNS[c][1] == group])
    ax.scatter(pts[:, 0], pts[:, 1], s=230, color=color, marker=marker, edgecolor="white", lw=2, zorder=3)
ax.set_aspect("equal", adjustable="datalim")
ax.margins(0.12)
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_color("#d4d4d1")

# place each label in the first free spot around its dot
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
px = fig.dpi / 72
taken = []
for c in used:
    x, y = ax.transData.transform(pos[c])
    taken.append(matplotlib.transforms.Bbox.from_bounds(x - 9 * px, y - 9 * px, 18 * px, 18 * px))
placed_far = []
SHARED = {"REVIEWS_PER_MONTH": "Reviews per month + its log\n(2 columns, same spot)",
          "PRICE": "Price + service fee\n(2 columns, same spot)"}
HIDDEN = {"LOG_REVIEWS_PER_MONTH": "REVIEWS_PER_MONTH", "SERVICE_FEE": "PRICE"}
for twin, kept in HIDDEN.items():  # only merge labels if the two really coincide
    assert np.linalg.norm(pos[twin] - pos[kept]) < 0.02, (twin, kept)
for c in used:
    if c in HIDDEN:
        continue
    label = SHARED.get(c, COLUMNS[c][0] + (" ★" if COLUMNS[c][1] == "model" else ""))
    done = False
    for radius in (13, 24, 38, 56, 78):
        for dx, dy, ha, va in [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"),
                               (0, -1, "center", "top"), (.75, .75, "left", "bottom"),
                               (-.75, .75, "right", "bottom"), (.75, -.75, "left", "top"),
                               (-.75, -.75, "right", "top")]:
            t = ax.annotate(label, pos[c], xytext=(dx * radius, dy * radius), textcoords="offset points",
                            ha=ha, va=va, fontsize=12.5, zorder=4,
                            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7) if radius > 24 else None,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            fig.canvas.draw()
            box = t.get_window_extent(renderer) if radius <= 24 else \
                matplotlib.text.Text.get_window_extent(t, renderer)
            inside = ax.get_window_extent().contains(box.x0, box.y0) and ax.get_window_extent().contains(box.x1, box.y1)
            if inside and not any(box.overlaps(other) for other in taken):
                taken.append(box)
                done = True
                break
            t.remove()
        if done:
            break
    assert done, f"no free spot for label {label}"

fig.suptitle("Feature map: which columns are related to each other? (training data)", fontsize=18, y=0.965)
handles = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor="white", markersize=14,
                  label=name) for name, c, m in GROUPS.values()]
handles += [Line2D([], [], color="#8a8a86", lw=0.8 + 6 * (s - LINE_MIN), label=f"Line: strength {s:.2f}")
            for s in (0.30, 0.60, 1.00)]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.755, 0.9), frameon=False, fontsize=12.5,
           labelspacing=1.1)
fig.text(0.765, 0.28, "Not measured (4 of 23)\n\nListing ID\nHost ID\nListing name\nHost name\n\n"
         "IDs and names only identify rows,\nso they get no position.", fontsize=12.5, va="center",
         bbox=dict(boxstyle="round,pad=0.8", fc="#f0efec", ec="#d4d4d1"))
fig.text(0.02, 0.015, f"Each dot is a column, not a listing. Closer usually means more strongly related; the axes "
         f"have no meaning. Lines show pairs with strength {LINE_MIN:.2f} or more (a display cut-off).\n"
         "Flattening to 2D distorts distances: two dots can sit close without being related, so trust the lines "
         f"and the matrix, not closeness alone.\nAgreement between the order of map distances and matrix distances: "
         f"{rank_match:.2f} (1 = same order). Associations, not causes.", fontsize=11.5)
fig.savefig(f"{OUT}/8a_feature_map.png", dpi=150)
plt.close(fig)

print(f"pairs measured: {len(pairs)}")
print(f"2D map vs true distances: rank agreement {rank_match:.3f}, typical (median) distance error "
      f"{typical_error:.3f} on a 0-1 scale")
print(f"neighbourhood correlation ratio on shuffled numbers: {chance:.3f}")
print(f"\nPAIRS WITH STRENGTH >= {LINE_MIN}")
print(pairs[pairs.strength >= LINE_MIN].round(3).to_string(index=False))
print("\nWITH HIGH_DEMAND")
print(pairs[(pairs.column_a == "HIGH_DEMAND") | (pairs.column_b == "HIGH_DEMAND")].round(3).to_string(index=False))
print("\nCLOSE ON THE MAP BUT WEAK (drawn distance < 0.35, strength < 0.1)")
for i, a in enumerate(used):
    for b in used[i + 1:]:
        d = np.linalg.norm(pos[a] - pos[b])
        if d < 0.35 and strength.loc[a, b] < 0.1:
            print(f"  {a} - {b}: drawn {d:.2f}, strength {strength.loc[a, b]:.3f}")
