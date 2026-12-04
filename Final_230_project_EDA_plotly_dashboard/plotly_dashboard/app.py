"""Interactive Plotly Dash dashboard for the NYC Airbnb demand model.

This is the Plotly dashboard deliverable. It is separate from the repository's
existing Streamlit app and loads the saved model outputs only; it does not train
anything when the dashboard starts.

Run from the repository root:
    python plotly_dashboard/app.py

Then open http://127.0.0.1:8050.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
EXPLAINABILITY_DIR = ROOT / "artifacts" / "explainability"

NIGHT_BINS = [0, 1, 3, 6, 29, np.inf]
NIGHT_LABELS = ["1 night", "2–3 nights", "4–6 nights", "7–29 nights", "30+ nights"]
AVAIL_BINS = [-1, 0, 90, 180, 270, 365]
AVAIL_LABELS = ["0 days", "1–90 days", "91–180 days", "181–270 days", "271–365 days"]
MIN_CELL_COUNT = 30
RED = "#b2182b"
BLUE = "#14529c"
ORANGE = "#eb6834"
GREY = "#555555"


def require_artifacts() -> None:
    required = [
        EXPLAINABILITY_DIR / "shap_summary.csv",
        EXPLAINABILITY_DIR / "shap_points.csv",
        EXPLAINABILITY_DIR / "dashboard_listings.csv",
        EXPLAINABILITY_DIR / "dashboard_metrics.json",
        EXPLAINABILITY_DIR / "dashboard_curves.csv",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing dashboard artifacts: " + ", ".join(missing) +
            ". Run `python src/07_model_explainability.py` first."
        )


require_artifacts()
LISTINGS = pd.read_csv(EXPLAINABILITY_DIR / "dashboard_listings.csv")
SHAP_SUMMARY = pd.read_csv(EXPLAINABILITY_DIR / "shap_summary.csv")
SHAP_POINTS = pd.read_csv(EXPLAINABILITY_DIR / "shap_points.csv")
CURVES = pd.read_csv(EXPLAINABILITY_DIR / "dashboard_curves.csv")
with (EXPLAINABILITY_DIR / "dashboard_metrics.json").open() as metrics_file:
    METRICS = json.load(metrics_file)


def filtered_listings(boroughs: list[str] | None, rooms: list[str] | None, host_types: list[str] | None) -> pd.DataFrame:
    """Apply the dashboard filters; an empty selection means all values."""
    view = LISTINGS
    if boroughs:
        view = view[view["NEIGHBOURHOOD_GROUP"].isin(boroughs)]
    if rooms:
        view = view[view["ROOM_TYPE"].isin(rooms)]
    if host_types:
        view = view[view["HOST_TYPE"].isin(host_types)]
    return view


def heatmap_figure(view: pd.DataFrame) -> go.Figure:
    if view.empty:
        figure = go.Figure()
        figure.update_layout(title="No listings match the selected filters")
        return figure

    nights = pd.cut(view["MINIMUM_NIGHTS"], NIGHT_BINS, labels=NIGHT_LABELS)
    availability = pd.cut(view["AVAILABILITY_365"], AVAIL_BINS, labels=AVAIL_LABELS)
    grouped = view["HIGH_DEMAND"].groupby([nights, availability], observed=False)
    counts = grouped.size().unstack().reindex(index=NIGHT_LABELS, columns=AVAIL_LABELS)
    rates = (grouped.mean().unstack() * 100).reindex(index=NIGHT_LABELS, columns=AVAIL_LABELS)
    rates = rates.where(counts >= MIN_CELL_COUNT)
    overall = float(view["HIGH_DEMAND"].mean() * 100)

    text = []
    for night in NIGHT_LABELS:
        row = []
        for days in AVAIL_LABELS:
            value = rates.loc[night, days]
            count = int(counts.loc[night, days])
            if count == 0:
                row.append("no listings")
            elif pd.isna(value):
                row.append(f"n={count:,}")
            else:
                row.append(f"{value:.1f}%<br>n={count:,}")
        text.append(row)

    numeric_rates = rates.to_numpy(dtype=float)
    finite = np.isfinite(numeric_rates)
    span = max(10.0, float(np.max(np.abs(numeric_rates[finite] - overall)))) if finite.any() else 25.0
    figure = go.Figure(go.Heatmap(
        z=numeric_rates,
        x=AVAIL_LABELS,
        y=NIGHT_LABELS,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=13),
        colorscale=[[0, RED], [0.5, "#f2f1ed"], [1, BLUE]],
        zmid=overall,
        zmin=overall - span,
        zmax=overall + span,
        xgap=4,
        ygap=4,
        colorbar=dict(title="% high demand", ticksuffix="%"),
        hovertemplate=("Minimum nights: %{y}<br>Availability: %{x}<br>"
                       "% high demand: %{z:.1f}%<extra></extra>"),
    ))
    figure.update_layout(
        title="Chart 2 — Minimum nights × availability",
        height=500,
        margin=dict(l=20, r=25, t=70, b=45),
        xaxis_title="Available days in the next 365",
        yaxis_title="Minimum stay required",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def shap_figure(top_features: int) -> go.Figure:
    """Interactive SHAP beeswarm-style summary for the saved test sample."""
    selected = SHAP_SUMMARY.head(int(top_features))
    labels = selected["feature_label"].tolist()
    positions = {label: len(labels) - 1 - index for index, label in enumerate(labels)}
    figure = go.Figure()
    for label in labels:
        part = SHAP_POINTS[SHAP_POINTS["feature_label"] == label]
        rng = np.random.default_rng(42 + positions[label])
        y = np.full(len(part), positions[label], dtype=float) + rng.uniform(-0.24, 0.24, len(part))
        figure.add_trace(go.Scattergl(
            x=part["shap_value"],
            y=y,
            mode="markers",
            showlegend=False,
            marker=dict(
                size=6,
                opacity=0.68,
                color=part["value_rank"],
                colorscale="RdBu_r",
                cmin=0,
                cmax=1,
                colorbar=(dict(title="Relative feature value", len=0.75, thickness=14)
                          if label == labels[0] else None),
            ),
            customdata=np.column_stack([part["feature_value"], part["probability"], part["ID"]]),
            hovertemplate=(f"<b>{label}</b><br>Feature value: %{{customdata[0]}}<br>"
                           "SHAP value: %{x:.4f}<br>High-demand probability: %{customdata[1]:.1%}<br>"
                           "Listing ID: %{customdata[2]}<extra></extra>"),
        ))
    figure.add_vline(x=0, line=dict(color="#333333", width=1))
    figure.update_layout(
        title="Chart 1 — SHAP summary",
        height=max(520, 38 * len(labels) + 150),
        margin=dict(l=15, r=20, t=70, b=60),
        xaxis_title="SHAP value (negative lowers, positive raises high-demand probability)",
        yaxis=dict(tickmode="array", tickvals=list(range(len(labels))), ticktext=list(reversed(labels)),
                   showgrid=False, zeroline=False),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def performance_figure() -> go.Figure:
    result = METRICS["results"]["final_model_test"]
    roc = CURVES[CURVES["curve"] == "roc"]
    precision_recall = CURVES[CURVES["curve"] == "precision_recall"]
    figure = make_subplots(rows=1, cols=2, subplot_titles=("ROC curve", "Precision–recall curve"),
                           horizontal_spacing=0.12)
    figure.add_trace(go.Scatter(x=roc["x"], y=roc["y"], mode="lines",
                                name=f"ROC AUC = {result['roc_auc']:.3f}", line=dict(color=BLUE, width=3)), row=1, col=1)
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                                line=dict(color=GREY, dash="dash")), row=1, col=1)
    figure.add_trace(go.Scatter(x=precision_recall["x"], y=precision_recall["y"], mode="lines",
                                name=f"Average precision = {result['average_precision']:.3f}",
                                line=dict(color=ORANGE, width=3)), row=1, col=2)
    base_rate = float(METRICS["test_high_demand_share"])
    figure.add_hline(y=base_rate, line=dict(color=GREY, dash="dash"), row=1, col=2)
    figure.add_trace(go.Scatter(
        x=[result["fp"] / (result["fp"] + result["tn"])], y=[result["recall"]],
        mode="markers", name=f"Threshold {METRICS['threshold']}", marker=dict(color="#111111", size=10),
    ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=[result["recall"]], y=[result["precision"]], mode="markers", name="Operating point",
        marker=dict(color="#111111", size=10),
    ), row=1, col=2)
    figure.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    figure.update_yaxes(title_text="True positive rate", range=[0, 1], row=1, col=1)
    figure.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    figure.update_yaxes(title_text="Precision", range=[0, 1.03], row=1, col=2)
    figure.update_layout(
        title="Chart 3 — Final test model performance",
        height=480,
        margin=dict(l=50, r=25, t=90, b=65),
        legend=dict(orientation="h", y=-0.22),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def local_shap_figure(listing_id: int | str) -> go.Figure:
    part = SHAP_POINTS[SHAP_POINTS["ID"] == listing_id].copy()
    part["absolute_shap"] = part["shap_value"].abs()
    part = part.sort_values("absolute_shap", ascending=False).head(10).sort_values("shap_value")
    figure = go.Figure(go.Bar(
        x=part["shap_value"],
        y=part["feature_label"],
        orientation="h",
        marker_color=[BLUE if value > 0 else RED for value in part["shap_value"]],
        customdata=np.column_stack([part["feature_value"], part["probability"]]),
        hovertemplate=("<b>%{y}</b><br>Feature value: %{customdata[0]}<br>"
                       "SHAP value: %{x:.4f}<br>Probability: %{customdata[1]:.1%}<extra></extra>"),
    ))
    figure.add_vline(x=0, line=dict(color="#333333", width=1))
    figure.update_layout(
        title=f"Individual explanation — listing {listing_id}",
        height=390,
        margin=dict(l=15, r=20, t=60, b=50),
        xaxis_title="SHAP value",
        yaxis_title=None,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def option_values(column: str) -> list[dict[str, str]]:
    return [{"label": str(value), "value": str(value)} for value in sorted(LISTINGS[column].dropna().unique())]


def card(title: str, component_id: str, initial: str = "—") -> html.Div:
    return html.Div([
        html.Div(title, style={"fontSize": "13px", "color": "#555", "marginBottom": "6px"}),
        html.Div(initial, id=component_id, style={"fontSize": "25px", "fontWeight": "700", "color": "#111"}),
    ], style={
        "backgroundColor": "#f6f7f9", "border": "1px solid #e3e6eb", "borderRadius": "10px",
        "padding": "14px 16px", "minWidth": "170px", "flex": "1",
    })


app = Dash(__name__, title="NYC Airbnb Demand Explainability")
app.layout = html.Div([
    html.Div([
        html.H1("NYC Airbnb demand — Plotly dashboard", style={"marginBottom": "4px"}),
        html.P("Model explainability, demand patterns, and final test performance. Built with Plotly Dash.",
               style={"color": "#555", "marginTop": 0}),

        html.Div([
            html.Div([html.Label("Borough"), dcc.Dropdown(id="borough-filter", options=option_values("NEIGHBOURHOOD_GROUP"),
                                                          multi=True, placeholder="All boroughs")], style={"flex": 1}),
            html.Div([html.Label("Room type"), dcc.Dropdown(id="room-filter", options=option_values("ROOM_TYPE"),
                                                             multi=True, placeholder="All room types")], style={"flex": 1}),
            html.Div([html.Label("Host type"), dcc.Dropdown(id="host-filter", options=option_values("HOST_TYPE"),
                                                             multi=True, placeholder="All host types")], style={"flex": 1}),
            html.Div([html.Label("SHAP features"), dcc.Slider(id="top-features", min=5, max=len(SHAP_SUMMARY),
                                                               value=min(13, len(SHAP_SUMMARY)), step=1,
                                                               marks={i: str(i) for i in range(5, len(SHAP_SUMMARY) + 1, 2)})],
                     style={"flex": 1, "padding": "0 12px"}),
        ], style={"display": "flex", "gap": "18px", "alignItems": "end", "flexWrap": "wrap", "marginBottom": "18px"}),

        html.Div([
            card("Filtered listings", "metric-listings", f"{len(LISTINGS):,}"),
            card("Filtered high-demand share", "metric-share", f"{LISTINGS.HIGH_DEMAND.mean():.1%}"),
            card("Test accuracy", "metric-accuracy", f"{METRICS['results']['final_model_test']['accuracy']:.1%}"),
            card("Test ROC-AUC", "metric-auc", f"{METRICS['results']['final_model_test']['roc_auc']:.3f}"),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "22px", "flexWrap": "wrap"}),

        html.Div(id="filter-caption", style={"color": "#555", "marginBottom": "8px"}),
        html.H2("Global model explainability", style={"marginBottom": "4px"}),
        html.P("Positive SHAP values raise the model's high-demand probability; negative values lower it. "
               "SHAP describes model behaviour, not causation.", style={"color": "#555", "marginTop": 0}),
        dcc.Graph(id="shap-summary", figure=shap_figure(len(SHAP_SUMMARY)), config={"displayModeBar": True}),

        html.H2("Demand pattern", style={"marginBottom": "4px"}),
        html.P("Heatmap percentages are observed associations in the filtered cleaned listings. Cells with fewer "
               f"than {MIN_CELL_COUNT} listings are suppressed.", style={"color": "#555", "marginTop": 0}),
        dcc.Graph(id="minimum-availability", figure=heatmap_figure(LISTINGS), config={"displayModeBar": True}),

        html.H2("Individual listing explanation", style={"marginBottom": "4px"}),
        html.P("Choose a sampled test listing to see which features moved its prediction.", style={"color": "#555", "marginTop": 0}),
        dcc.Dropdown(id="listing-id", options=[{"label": str(value), "value": value} for value in sorted(SHAP_POINTS.ID.unique())],
                     value=sorted(SHAP_POINTS.ID.unique())[0], clearable=False, style={"maxWidth": "460px", "marginBottom": "8px"}),
        dcc.Graph(id="local-shap", figure=local_shap_figure(sorted(SHAP_POINTS.ID.unique())[0]), config={"displayModeBar": True}),

        html.H2("Model performance", style={"marginBottom": "4px"}),
        html.P("These curves use the untouched test set and the saved gradient-boosting model.", style={"color": "#555", "marginTop": 0}),
        dcc.Graph(id="model-performance", figure=performance_figure(), config={"displayModeBar": True}),
        html.P("High demand = at least 0.53 reviews per month. Observational patterns should not be interpreted as causal effects.",
               style={"fontSize": "13px", "color": "#666", "borderTop": "1px solid #e3e6eb", "paddingTop": "14px"}),
    ], style={"maxWidth": "1420px", "margin": "0 auto", "padding": "26px 32px", "fontFamily": "Arial, sans-serif"}),
], style={"backgroundColor": "white", "minHeight": "100vh"})


@app.callback(
    Output("minimum-availability", "figure"),
    Output("metric-listings", "children"),
    Output("metric-share", "children"),
    Output("filter-caption", "children"),
    Input("borough-filter", "value"),
    Input("room-filter", "value"),
    Input("host-filter", "value"),
)
def update_filtered_view(boroughs, rooms, host_types):
    view = filtered_listings(boroughs, rooms, host_types)
    if view.empty:
        return heatmap_figure(view), "0", "—", "No listings match these filters."
    share = float(view["HIGH_DEMAND"].mean())
    selected = []
    if boroughs:
        selected.append("borough: " + ", ".join(boroughs))
    if rooms:
        selected.append("room: " + ", ".join(rooms))
    if host_types:
        selected.append("host: " + ", ".join(host_types))
    caption = "Showing " + ("; ".join(selected) if selected else "all listings") + "."
    return heatmap_figure(view), f"{len(view):,}", f"{share:.1%}", caption


@app.callback(Output("shap-summary", "figure"), Input("top-features", "value"))
def update_shap_summary(top_features):
    return shap_figure(top_features or len(SHAP_SUMMARY))


@app.callback(Output("local-shap", "figure"), Input("listing-id", "value"))
def update_local_explanation(listing_id):
    return local_shap_figure(listing_id)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
