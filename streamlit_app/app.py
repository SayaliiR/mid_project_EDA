"""Streamlit app: what makes an NYC Airbnb listing high-demand?

Run from the repo root:  streamlit run streamlit_app/app.py
Loads saved files only. Nothing is trained here.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

ROOT = Path(__file__).resolve().parents[1]
MIN_HEAT = 30         # smaller groups get no percentage: it would be unreliable
MIN_NEIGH = 50        # neighbourhoods need this many matching listings to be ranked
MIN_SIMILAR = 30      # warn when fewer training listings share the neighbourhood and room type
# Borough shapes: NYC Department of City Planning, clipped to shoreline (see streamlit_app/README.md)
BOUNDARY_FILE = ROOT / "data" / "nyc_borough_boundaries.geojson"
NOT_SHOWN = "#d9d9d6"
FEATURE_NAMES = {"MINIMUM_NIGHTS": "Minimum nights", "AVAILABILITY_365": "Availability (days a year)",
                 "CALCULATED_HOST_LISTINGS_COUNT": "Host's number of listings", "LONG": "Longitude",
                 "LAT": "Latitude", "ROOM_TYPE": "Room type", "NEIGHBOURHOOD": "Neighbourhood",
                 "NEIGHBOURHOOD_GROUP": "Borough", "HOST_TYPE": "Host type",
                 "CONSTRUCTION_YEAR": "Construction year", "INSTANT_BOOKABLE": "Instant bookable",
                 "CANCELLATION_POLICY": "Cancellation policy", "HOST_IDENTITY_VERIFIED": "Host ID verified"}
# where each borough label sits, as an offset in pixels from the centre of its largest shape
LABEL_OFFSET = {"Manhattan": (-135, -35), "Bronx": (105, -30), "Queens": (95, -5), "Brooklyn": (105, 75),
                "Staten Island": (-45, -95)}
# five ranges each way keeps the heatmap readable; 0 available days stays separate
NIGHT_BINS = [0, 1, 3, 6, 29, np.inf]
NIGHT_LABELS = ["1 night", "2–3 nights", "4–6 nights", "7–29 nights", "30+ nights"]
AVAIL_BINS = [-1, 0, 90, 180, 270, 365]
AVAIL_LABELS = ["0 days", "1–90 days", "91–180 days", "181–270 days", "271–365 days"]
HEAT_SCALE = [[0.0, "#b2182b"], [0.25, "#e8806b"], [0.5, "#f2f1ed"], [0.75, "#6aa3d8"], [1.0, "#14529c"]]
HEAT_SPAN = 40  # colour range: overall share plus or minus this many points
FILTERS = {"NEIGHBOURHOOD_GROUP": ("Borough", "All boroughs"), "ROOM_TYPE": ("Room type", "All room types"),
           "HOST_TYPE": ("Host type", "All host types")}


@st.cache_data
def load_listings():
    return pd.read_csv(ROOT / "data" / "airbnb_dedup.csv")


def apply_filters(df, chosen):
    """A filter with nothing selected means "all"."""
    for column, values in chosen.items():
        if values:
            df = df[df[column].isin(values)]
    return df


@st.cache_data
def load_boroughs():
    """Borough name -> list of outline rings (arrays of longitude, latitude)."""
    shapes = {}
    for feature in json.loads(BOUNDARY_FILE.read_text())["features"]:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        shapes[feature["properties"]["BoroName"]] = [np.array(ring)[:, :2] for poly in polygons for ring in poly]
    return shapes


def borough_stats(df):
    return df.groupby("NEIGHBOURHOOD_GROUP").HIGH_DEMAND.agg(share="mean", listings="size")


def neighbourhood_ranking(df):
    """Neighbourhoods with enough listings, highest high-demand share first."""
    stats = (df.groupby(["NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD"]).HIGH_DEMAND
             .agg(share="mean", listings="size").reset_index())
    stats = stats[stats.listings >= MIN_NEIGH]
    return stats.sort_values(["share", "listings", "NEIGHBOURHOOD"], ascending=[False, False, True])


@st.cache_data
def load_test_results():
    return json.loads((ROOT / "artifacts" / "model" / "test_metrics.json").read_text())


@st.cache_data
def load_importance():
    return pd.read_csv(ROOT / "artifacts" / "results" / "permutation_importance.csv")


def confusion_figure(result):
    labels_x, labels_y = ["Predicted low", "Predicted high"], ["Actual low", "Actual high"]
    counts = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
    shares = counts / counts.sum(axis=1, keepdims=True)
    names = [["Correct", "False alarm"], ["Missed", "Correct"]]
    fig = go.Figure(go.Heatmap(z=shares, x=labels_x, y=labels_y, zmin=0, zmax=1, xgap=4, ygap=4,
                               colorscale=[[0, "#eef3f9"], [1, "#14529c"]], showscale=False, hoverinfo="skip"))
    for i, actual in enumerate(labels_y):
        for j, predicted in enumerate(labels_x):
            colour = "white" if shares[i, j] > 0.5 else "#111111"
            # three separate labels, so the large number never crowds the words around it
            for text, shift, size in [(names[i][j], 36, 15), (f"<b>{counts[i, j]:,}</b>", 2, 30),
                                      (f"{shares[i, j]:.1%} of {actual.lower()}", -34, 14)]:
                fig.add_annotation(x=predicted, y=actual, yshift=shift, showarrow=False, text=text,
                                   font=dict(size=size, color=colour))
    fig.update_layout(height=390, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)", dragmode=False)
    fig.update_xaxes(side="top", tickfont=dict(size=15), showgrid=False, fixedrange=True)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=15), showgrid=False, fixedrange=True)
    return fig


def importance_figure(table, top):
    rows = table.sort_values("accuracy_drop", ascending=False).head(top)
    drop, spread = rows.accuracy_drop * 100, rows.std_over_shuffles * 100
    labels = [FEATURE_NAMES[f] for f in rows.feature]
    fig = go.Figure(go.Bar(
        x=drop, y=labels, orientation="h", marker=dict(color="#2a78d6"), hoverinfo="skip",
        error_x=dict(type="data", array=spread, color="#444444", thickness=1, width=4)))
    for label, value, error in zip(labels, drop, spread):
        fig.add_annotation(x=max(value + error, 0) + 0.2, y=label, xanchor="left", showarrow=False,
                           text=f"<b>{value:.2f}</b>", font=dict(size=13))
    fig.update_layout(height=max(300, 40 + 30 * len(rows)), margin=dict(l=10, r=10, t=10, b=10), bargap=0.25,
                      plot_bgcolor="rgba(0,0,0,0)", dragmode=False)
    fig.update_xaxes(title="Drop in accuracy after shuffling (percentage points)", range=[-0.5, 14],
                     fixedrange=True)
    fig.update_yaxes(autorange="reversed", automargin=True, tickfont=dict(size=14), fixedrange=True)
    return fig


@st.cache_resource
def load_model():
    # our own saved file (src/06_final_test.py); only load model files you trust
    return joblib.load(ROOT / "artifacts" / "model" / "model.joblib")


@st.cache_data
def load_training_rows():
    """The rows the final model was fitted on (training + validation)."""
    return pd.concat([pd.read_csv(ROOT / "data" / f"{name}.csv") for name in ["train", "validation"]],
                     ignore_index=True)


def host_type(listing_count):
    """Same groups as the cleaning notebook: 1, 2 to 5, 6 or more."""
    return "Single" if listing_count <= 1 else "Small (2-5)" if listing_count <= 5 else "Multi (6+)"


def typical_location(training, borough, neighbourhood):
    here = training[(training.NEIGHBOURHOOD_GROUP == borough) & (training.NEIGHBOURHOOD == neighbourhood)]
    return float(here.LAT.median()), float(here.LONG.median())


def build_row(features, values):
    """One-row table in the model's column order. Host type always follows the listing count."""
    values = {**values, "HOST_TYPE": host_type(values["CALCULATED_HOST_LISTINGS_COUNT"])}
    return pd.DataFrame([values])[features]


def score_figure(score, threshold):
    fig = go.Figure(go.Bar(x=[score * 100], y=[""], orientation="h", width=0.6, hoverinfo="skip",
                           marker=dict(color="#14529c" if score >= threshold else "#b2182b")))
    fig.add_vline(x=threshold * 100, line=dict(color="#111111", width=2, dash="dash"),
                  annotation_text=f"cut-off {threshold * 100:.0f}", annotation_position="top")
    fig.update_layout(height=110, margin=dict(l=10, r=10, t=28, b=24), plot_bgcolor="#efeee9", dragmode=False)
    fig.update_xaxes(range=[0, 100], dtick=25, showgrid=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True)
    return fig


def share_colour(value, middle):
    position = float(np.clip((value - middle + HEAT_SPAN) / (2 * HEAT_SPAN), 0, 1))
    return sample_colorscale(HEAT_SCALE, [position])[0]


def ring_centre(ring):
    x, y = ring[:, 0], ring[:, 1]
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cross.sum() / 2
    return (((x[:-1] + x[1:]) * cross).sum() / (6 * area), ((y[:-1] + y[1:]) * cross).sum() / (6 * area)), abs(area)


def heat_tables(df):
    # ranges are computed here, not cached, so they always match the labels in use
    bands = [pd.cut(df.MINIMUM_NIGHTS, NIGHT_BINS, labels=NIGHT_LABELS),
             pd.cut(df.AVAILABILITY_365, AVAIL_BINS, labels=AVAIL_LABELS)]
    grouped = df.HIGH_DEMAND.groupby(bands, observed=False)
    count = grouped.size().unstack()
    rate = (grouped.mean().unstack() * 100).where(count >= MIN_HEAT)
    return rate, count


def borough_figure(shapes, stats, selected, middle):
    fig = go.Figure()
    for name, rings in shapes.items():
        listings = int(stats.listings.get(name, 0))
        if selected and name not in selected:
            fill, note = NOT_SHOWN, "not selected"
        elif listings < MIN_HEAT:
            fill, note = NOT_SHOWN, "no listings" if listings == 0 else f"too few ({listings:,} listings)"
        else:
            value = stats.share[name] * 100
            fill, note = share_colour(value, middle), f"<b>{value:.0f}%</b> high demand<br>{listings:,} listings"
        xs, ys = [], []
        for ring in rings:
            xs += ring[:, 0].tolist() + [None]
            ys += ring[:, 1].tolist() + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=fill,
                                 line=dict(color="#333333", width=0.8), hoverinfo="skip", showlegend=False))
        (cx, cy), _ = max((ring_centre(r) for r in rings), key=lambda c: c[1])
        dx, dy = LABEL_OFFSET[name]
        fig.add_annotation(x=cx, y=cy, text=f"<b>{name}</b><br>{note}", ax=dx, ay=dy,
                           showarrow=(dx, dy) != (0, 0), arrowhead=0, arrowcolor="#333333", arrowwidth=1,
                           font=dict(size=13, color="#111111"), bgcolor="rgba(255,255,255,0.92)",
                           bordercolor="#888888", borderpad=4)
    # invisible point that only draws the colour key
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=HEAT_SCALE, cmin=middle - HEAT_SPAN, cmax=middle + HEAT_SPAN,
                                         color=[middle], showscale=True,
                                         colorbar=dict(orientation="h", thickness=12, len=0.7, y=-0.02,
                                                       ticksuffix="%", title=dict(text="% high demand", side="top")))))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=40), plot_bgcolor="rgba(0,0,0,0)", dragmode=False)
    fig.update_xaxes(visible=False, range=[-74.30, -73.64], fixedrange=True)
    fig.update_yaxes(visible=False, range=[40.48, 40.93], scaleanchor="x",
                     scaleratio=1 / np.cos(np.radians(40.7)), fixedrange=True)
    return fig


def neighbourhood_figure(rows, middle):
    labels = [f"{r.NEIGHBOURHOOD} ({r.NEIGHBOURHOOD_GROUP})" for r in rows.itertuples()]
    values = rows.share * 100
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", hoverinfo="skip",
        marker=dict(color=[share_colour(v, middle) for v in values], line=dict(color="#555555", width=0.6))))
    # percentages sit in their own column to the right of 100%, so the dashed line never crosses them
    for label, value, n in zip(labels, values, rows.listings):
        fig.add_annotation(x=103, y=label, xanchor="left", showarrow=False, font=dict(size=13),
                           text=f"<b>{value:.0f}%</b>  ({n:,})")
    fig.add_vline(x=middle, line=dict(color="#333333", width=1, dash="dash"))
    fig.update_layout(height=40 + 25 * len(rows), margin=dict(l=10, r=10, t=4, b=4), bargap=0.25,
                      plot_bgcolor="rgba(0,0,0,0)", dragmode=False)
    fig.update_xaxes(range=[0, 132], visible=False, fixedrange=True)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=13), automargin=True, fixedrange=True)
    return fig


def heat_figure(rate, count, middle):
    # select by label, never by position; a missing label raises an error instead of mislabelling boxes
    rate, count = rate.loc[NIGHT_LABELS, AVAIL_LABELS], count.loc[NIGHT_LABELS, AVAIL_LABELS]
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=AVAIL_LABELS, y=NIGHT_LABELS, colorscale=HEAT_SCALE,
        zmin=middle - HEAT_SPAN, zmid=middle, zmax=middle + HEAT_SPAN, xgap=4, ygap=4,
        colorbar=dict(title="% high<br>demand", ticksuffix="%", tickfont=dict(size=14)), hoverinfo="skip"))
    # one label per box: large percentage, smaller listing count, white text on dark boxes
    for nights in NIGHT_LABELS:
        for days in AVAIL_LABELS:
            value, n = rate.loc[nights, days], int(count.loc[nights, days])
            if np.isnan(value):
                text, colour = ("no listings" if n == 0 else f"too few<br>{n:,} listings"), "#555555"
            else:
                text = f"<span style='font-size:24px'><b>{value:.0f}%</b></span><br>{n:,} listings"
                colour = "white" if abs(value - middle) > HEAT_SPAN * 0.5 else "#111111"
            fig.add_annotation(x=days, y=nights, text=text, showarrow=False, font=dict(size=13, color=colour))
    fig.update_layout(height=385, margin=dict(l=10, r=10, t=50, b=0), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title=dict(text="Available days in the next 365", font=dict(size=16)), side="top",
                     type="category", showgrid=False, tickfont=dict(size=15))
    fig.update_yaxes(title=dict(text="Minimum stay required", font=dict(size=16)), type="category",
                     autorange="reversed", showgrid=False, tickfont=dict(size=15))
    return fig


st.set_page_config(page_title="NYC Airbnb Demand", layout="wide")
# less empty space at the top, so the filters, summary and heatmap fit on one screen
st.markdown("<style>.block-container{padding-top:2.2rem}</style>", unsafe_allow_html=True)
st.title("What makes an NYC Airbnb listing high-demand?")
data = load_listings()
overall = data.HIGH_DEMAND.mean() * 100

explore, understand, predict = st.tabs(["1. Explore demand", "2. Understand the model", "3. Try a prediction"])

with explore:
    chosen = {}
    for box, (column, (label, placeholder)) in zip(st.columns(3), FILTERS.items()):
        chosen[column] = box.multiselect(label, sorted(data[column].unique()), key=column,
                                         placeholder=placeholder)
    st.caption("Patterns in the cleaned listings (actual labels, not model predictions). "
               "High demand = at least 0.53 reviews a month. These are associations, not causes.")
    view = apply_filters(data, chosen)
    if view.empty:
        st.info("No listings match this combination. Remove or change a filter.")
    else:
        share = view.HIGH_DEMAND.mean() * 100
        a, b, c = st.columns(3)
        a.metric("Listings", f"{len(view):,}", help=f"Out of {len(data):,} cleaned listings")
        b.metric("High-demand share", f"{share:.1f}%",
                 delta=f"{share - overall:+.1f} points vs all listings" if len(view) < len(data) else None,
                 delta_color="off")
        c.metric("Median reviews a month", f"{view.REVIEWS_PER_MONTH.median():.2f}")

        st.subheader("How do minimum stay and availability relate to demand?")
        rate, count = heat_tables(view)
        st.plotly_chart(heat_figure(rate, count, overall), width="stretch")
        st.caption(f"Each box shows the share of listings that are high-demand. Blue is above and red is below "
                   f"the {overall:.0f}% share across all listings. Boxes with fewer than {MIN_HEAT} listings "
                   f"are not coloured. Ranges are not equally wide.")

        st.subheader("Where is demand higher?")
        st.caption(f"Share of listings that are high-demand. Blue is above and red is below the {overall:.0f}% "
                   f"share across all listings.")
        left, right = st.columns([11, 9])
        with left:
            st.markdown("**By borough**")
            if BOUNDARY_FILE.exists():
                st.plotly_chart(borough_figure(load_boroughs(), borough_stats(view),
                                               chosen["NEIGHBOURHOOD_GROUP"], overall),
                                width="stretch", config={"displayModeBar": False})
                st.caption(f"Grey means not selected or fewer than {MIN_HEAT} listings. Borough boundaries: "
                           "NYC Department of City Planning (DCP), clipped to shoreline. Informational only; "
                           "DCP gives no warranty of accuracy or fitness for use.")
            else:
                st.info("The borough boundary file is missing. See streamlit_app/README.md to download it.")
        with right:
            ranked = neighbourhood_ranking(view)
            if ranked.empty:
                st.info(f"No neighbourhood has at least {MIN_NEIGH} listings for this selection.")
            else:
                if len(ranked) > 20:
                    groups = [("Highest 10 neighbourhoods", ranked.head(10)), ("Lowest 10 neighbourhoods", ranked.tail(10))]
                else:
                    groups = [("All ranked neighbourhoods", ranked)]
                for title, rows in groups:
                    st.markdown(f"**{title}**")
                    st.plotly_chart(neighbourhood_figure(rows, overall), width="stretch",
                                    config={"displayModeBar": False})
                st.caption(f"Number in brackets = listings. Only the {len(ranked)} neighbourhoods with at least "
                           f"{MIN_NEIGH} matching listings are ranked. Dashed line = {overall:.0f}% overall.")

with understand:
    saved = load_test_results()
    result, dummy = saved["results"]["final_model_test"], saved["results"]["dummy_test"]
    st.caption("Gradient boosting model, 13 features. These are saved results and do not change with the "
               "filters on the Explore demand tab.")
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{result['accuracy']:.1%}",
             help=f"Share of test listings classified correctly. Dummy benchmark: {dummy['accuracy']:.1%}")
    b.metric("Test ROC AUC", f"{result['roc_auc']:.3f}",
             help="How well the model ranks high-demand above low-demand listings. 0.5 = guessing. Not accuracy.")
    c.metric("Test listings", f"{saved['test_rows']:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("What mistakes does it make?")
        st.plotly_chart(confusion_figure(result), width="stretch", config={"displayModeBar": False})
        wrong = result["fp"] + result["fn"]
        st.markdown(f"About **{wrong / saved['test_rows']:.0%}** of predictions are wrong: "
                    f"**{result['fp']:,} false alarms** and **{result['fn']:,} missed** high-demand listings.")
        st.caption(f"Final test results. A listing is predicted high-demand when its score is at least "
                   f"{saved['threshold']}.")
    with right:
        st.subheader("What does it rely on?")
        importance = load_importance()
        top = st.slider("Number of top features", min_value=3, max_value=len(importance), value=7, key="top_features")
        st.plotly_chart(importance_figure(importance, top), width="stretch", config={"displayModeBar": False})
        st.caption("Validation results, using the model trained on training data only. Accuracy at threshold 0.5; "
                   "lines show variation across 10 shuffles. Related features, such as the location fields, can "
                   "share importance. This shows what the model uses, not what causes demand.")

with predict:
    model, training = load_model(), load_training_rows()
    saved = load_test_results()
    threshold = saved["threshold"]
    st.caption("Describe a listing and the saved final model scores it. The result updates as you change inputs. "
               "The Explore demand filters do not apply here.")

    place, stay, policy = st.columns(3)
    with place:
        st.markdown("**Location and listing**")
        boroughs = sorted(training.NEIGHBOURHOOD_GROUP.unique())
        borough = st.selectbox("Borough", boroughs, index=boroughs.index("Brooklyn"), key="p_borough")
        in_borough = training[training.NEIGHBOURHOOD_GROUP == borough]
        neighbourhoods = sorted(in_borough.NEIGHBOURHOOD.unique())
        most_common = in_borough.NEIGHBOURHOOD.value_counts().index[0]
        neighbourhood = st.selectbox("Neighbourhood", neighbourhoods, index=neighbourhoods.index(most_common),
                                     key=f"p_neighbourhood_{borough}")
        rooms = sorted(training.ROOM_TYPE.unique())
        room = st.selectbox("Room type", rooms, index=rooms.index("Entire home/apt"), key="p_room")
        year = st.slider("Construction year", int(training.CONSTRUCTION_YEAR.min()),
                         int(training.CONSTRUCTION_YEAR.max()), int(training.CONSTRUCTION_YEAR.median()),
                         key="p_year")
    with stay:
        st.markdown("**Stay and host**")
        nights = st.number_input("Minimum nights", 1, 365, int(training.MINIMUM_NIGHTS.median()), key="p_nights")
        available = st.slider("Available days in the next 365", 0, 365,
                              int(training.AVAILABILITY_365.median()), key="p_available")
        most = int(training.CALCULATED_HOST_LISTINGS_COUNT.max())
        count = st.number_input("Host's number of listings", 1, most, 1, key="p_count")
        st.caption(f"Host type (filled in automatically): **{host_type(count)}**")
    with policy:
        st.markdown("**Policies**")
        instant = st.selectbox("Instant booking", [False, True], format_func=lambda v: "Yes" if v else "No",
                               key="p_instant")
        policies = sorted(training.CANCELLATION_POLICY.unique())
        cancel = st.selectbox("Cancellation policy", policies, index=policies.index("moderate"),
                              format_func=str.capitalize, key="p_cancel")
        checks = sorted(training.HOST_IDENTITY_VERIFIED.unique(), reverse=True)
        verified = st.selectbox("Host ID verification", checks, format_func=str.capitalize, key="p_verified")

    latitude, longitude = typical_location(training, borough, neighbourhood)
    row = build_row(saved["features"], {
        "NEIGHBOURHOOD_GROUP": borough, "NEIGHBOURHOOD": neighbourhood, "LAT": latitude, "LONG": longitude,
        "ROOM_TYPE": room, "CONSTRUCTION_YEAR": year, "MINIMUM_NIGHTS": nights, "AVAILABILITY_365": available,
        "CALCULATED_HOST_LISTINGS_COUNT": count, "INSTANT_BOOKABLE": instant, "CANCELLATION_POLICY": cancel,
        "HOST_IDENTITY_VERIFIED": verified})
    score = float(model.predict_proba(row)[0, 1])

    verdict, bar = st.columns([4, 6])
    with verdict:
        st.metric("Model's high-demand score (0 to 100)", f"{score * 100:.0f}")
        if score >= threshold:
            st.success("Classed as **HIGH demand**")
        else:
            st.error("Classed as **LOW demand**")
    with bar:
        st.plotly_chart(score_figure(score, threshold), width="stretch", config={"displayModeBar": False})
        st.caption(f"Score {score * 100:.1f}; classed as high at {threshold * 100:.0f} or more. "
                   f"Typical location used: latitude {latitude:.4f}, longitude {longitude:.4f}.")

    similar = int(((training.NEIGHBOURHOOD_GROUP == borough) & (training.NEIGHBOURHOOD == neighbourhood)
                   & (training.ROOM_TYPE == room)).sum())
    if similar < MIN_SIMILAR:
        st.warning(f"Few similar training listings: {similar} in {neighbourhood} with room type '{room}'. "
                   "Treat this result with extra caution.")
    else:
        st.caption(f"Similar training listings (same neighbourhood and room type): {similar:,}.")
    st.caption(f"This is a model estimate, not a guarantee; about 29% of test predictions were wrong. We have not "
               "checked whether a score of 70 means 70% of similar listings are high-demand. Changing an input "
               "shows how the prediction changes, not what would happen to real demand. Availability may itself "
               "reflect bookings. Unusual combinations may be less reliable, even without a warning.")
