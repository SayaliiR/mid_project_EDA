"""Create model-explainability and presentation-ready Plotly artifacts.

This script uses the already selected and saved model from ``artifacts/model``.
It does not retrain the model and it never reads the test labels to tune it.

Outputs
-------
artifacts/explainability/
    shap_summary.csv
    shap_points.csv
    minimum_nights_availability.csv
    chart_1_shap_summary.html / .png
    chart_2_minimum_nights_availability.html / .png
    chart_3_model_performance.html / .png
    dashboard_listings.csv
    dashboard_metrics.json
    dashboard_curves.csv
    model_explainability_report.md

Run from the repository root:
    python src/07_model_explainability.py
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from plotly.subplots import make_subplots


SEED = 42
MIN_CELL_COUNT = 30
SHAP_BACKGROUND_SIZE = 40
SHAP_SAMPLE_SIZE = 500

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts" / "model"
RESULTS_DIR = ROOT / "artifacts" / "results"
OUTPUT_DIR = ROOT / "artifacts" / "explainability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_LABELS = {
    "MINIMUM_NIGHTS": "Minimum nights",
    "AVAILABILITY_365": "Availability (days)",
    "CALCULATED_HOST_LISTINGS_COUNT": "Host listing count",
    "LONG": "Longitude",
    "LAT": "Latitude",
    "ROOM_TYPE": "Room type",
    "NEIGHBOURHOOD": "Neighbourhood",
    "NEIGHBOURHOOD_GROUP": "Borough",
    "HOST_TYPE": "Host type",
    "CONSTRUCTION_YEAR": "Construction year",
    "INSTANT_BOOKABLE": "Instant bookable",
    "CANCELLATION_POLICY": "Cancellation policy",
    "HOST_IDENTITY_VERIFIED": "Host ID verified",
}

NIGHT_BINS = [0, 1, 3, 6, 29, np.inf]
NIGHT_LABELS = ["1 night", "2–3 nights", "4–6 nights", "7–29 nights", "30+ nights"]
AVAIL_BINS = [-1, 0, 90, 180, 270, 365]
AVAIL_LABELS = ["0 days", "1–90 days", "91–180 days", "181–270 days", "271–365 days"]

BLUE = "#14529c"
LIGHT_BLUE = "#6aa3d8"
RED = "#b2182b"
ORANGE = "#eb6834"
GREY = "#555555"


def load_project() -> tuple[object, list[str], pd.DataFrame, pd.DataFrame, dict]:
    """Load the saved model, feature tables, and recorded metrics."""
    with (MODEL_DIR / "selection.json").open() as f:
        selection = json.load(f)
    with (MODEL_DIR / "test_metrics.json").open() as f:
        metrics = json.load(f)

    model = joblib.load(MODEL_DIR / "model.joblib")
    test_features = pd.read_csv(MODEL_DIR / "test_features.csv")
    test_predictions = pd.read_csv(MODEL_DIR / "test_predictions.csv")
    features = selection["features"]
    return model, features, test_features, test_predictions, metrics


def model_probability(model, features: list[str], values: pd.DataFrame) -> np.ndarray:
    """Predict the probability of the positive class for a numpy/DataFrame input."""
    if not isinstance(values, pd.DataFrame):
        values = pd.DataFrame(values, columns=features)
    return model.predict_proba(values[features])[:, 1]


def _positive_class_values(explanation: shap.Explanation) -> np.ndarray:
    """Normalize SHAP output across SHAP versions and binary-output styles."""
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        return values
    if values.ndim == 3:
        # SHAP versions differ between (rows, features, outputs) and
        # (rows, outputs, features). Select the positive class.
        if values.shape[-1] == 2:
            return values[:, :, 1]
        if values.shape[1] == 2:
            return values[:, 1, :]
    raise ValueError(f"Unexpected SHAP value shape: {values.shape}")


def compute_shap(
    model: object,
    features: list[str],
    background: pd.DataFrame,
    sample: pd.DataFrame,
) -> tuple[np.ndarray, str]:
    """Explain the saved pipeline with a model-specific explainer when possible.

    The saved model is a scikit-learn Pipeline containing an ordinal encoder and
    HistGradientBoostingClassifier.  TreeExplainer does not support every
    sklearn/version combination for this estimator, so a deterministic
    permutation fallback is included.  Both paths explain the complete pipeline
    probability, not the encoded columns in isolation.
    """
    prep = getattr(model, "named_steps", {}).get("prep")
    estimator = getattr(model, "named_steps", {}).get("model")
    if prep is not None and estimator is not None:
        try:
            background_transformed = prep.transform(background[features])
            sample_transformed = prep.transform(sample[features])
            tree_explainer = shap.TreeExplainer(
                estimator,
                data=background_transformed,
                feature_perturbation="interventional",
                model_output="probability",
            )
            explanation = tree_explainer(sample_transformed)
            return _positive_class_values(explanation), "TreeExplainer on the encoded model"
        except Exception as error:  # pragma: no cover - version dependent
            warnings.warn(f"TreeExplainer unavailable; using permutation SHAP: {error}")

    def predict_fn(data: object) -> np.ndarray:
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=features)
        return model_probability(model, features, frame)

    permutation_explainer = shap.Explainer(
        predict_fn,
        background[features],
        algorithm="permutation",
        feature_names=features,
        seed=SEED,
    )
    explanation = permutation_explainer(sample[features], max_evals=2 * len(features) + 1, silent=True)
    return _positive_class_values(explanation), "Permutation SHAP on the full pipeline"


def feature_value_metadata(sample: pd.DataFrame, feature: str) -> tuple[np.ndarray, list[str]]:
    """Return a 0–1 colour value and readable hover text for a feature."""
    values = sample[feature]
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        lo, hi = np.nanpercentile(numeric, [1, 99])
        scaled = np.clip((numeric - lo) / (hi - lo if hi > lo else 1), 0, 1)
        hover = [f"{v:,.2f}" if np.isfinite(v) else "missing" for v in numeric]
        return scaled, hover

    category = pd.Series(values.astype(str)).fillna("missing")
    codes, _ = pd.factorize(category, sort=True)
    scaled = codes / max(int(codes.max()), 1)
    return np.asarray(scaled, dtype=float), category.tolist()


def make_shap_tables(
    features: list[str], sample: pd.DataFrame, shap_values: np.ndarray, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build long-format SHAP points and a global feature summary."""
    ids = sample["ID"].to_numpy()
    pred_lookup = predictions.set_index("ID")
    point_rows: list[dict] = []
    summary_rows: list[dict] = []
    for j, feature in enumerate(features):
        scaled, hover_values = feature_value_metadata(sample, feature)
        values = shap_values[:, j]
        label = FEATURE_LABELS.get(feature, feature)
        point_rows.extend(
            {
                "ID": ids[i],
                "feature": feature,
                "feature_label": label,
                "feature_value": hover_values[i],
                "value_rank": float(scaled[i]),
                "shap_value": float(values[i]),
                "actual": int(pred_lookup.loc[ids[i], "ACTUAL"]),
                "predicted": int(pred_lookup.loc[ids[i], "PREDICTED"]),
                "probability": float(pred_lookup.loc[ids[i], "PROBABILITY"]),
            }
            for i in range(len(sample))
        )
        summary_rows.append(
            {
                "feature": feature,
                "feature_label": label,
                "mean_abs_shap": float(np.mean(np.abs(values))),
                "mean_shap": float(np.mean(values)),
                "positive_share": float(np.mean(values > 0)),
            }
        )

    points = pd.DataFrame(point_rows)
    summary = pd.DataFrame(summary_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return points, summary


def shap_figure(points: pd.DataFrame, summary: pd.DataFrame, top: int = 13) -> go.Figure:
    """Create an interactive Plotly SHAP beeswarm-style summary."""
    selected = summary.head(top).copy()
    labels = selected["feature_label"].tolist()
    # Put the most important feature at the top of the chart.
    y_positions = {label: len(labels) - 1 - i for i, label in enumerate(labels)}
    fig = go.Figure()
    for label in labels:
        sub = points[points.feature_label == label]
        rng = np.random.default_rng(SEED + y_positions[label])
        jitter = rng.uniform(-0.24, 0.24, len(sub))
        y = np.full(len(sub), y_positions[label], dtype=float) + jitter
        fig.add_trace(
            go.Scattergl(
                x=sub["shap_value"],
                y=y,
                mode="markers",
                name=label,
                showlegend=False,
                marker=dict(
                    size=6,
                    opacity=0.68,
                    color=sub["value_rank"],
                    colorscale="RdBu_r",
                    cmin=0,
                    cmax=1,
                    colorbar=dict(
                        title="Relative feature value",
                        len=0.75,
                        thickness=14,
                    )
                    if label == labels[0]
                    else None,
                    line=dict(width=0),
                ),
                customdata=np.column_stack([sub["feature_value"], sub["probability"], sub["ID"]]),
                hovertemplate=(
                    f"<b>{label}</b><br>Feature value: %{{customdata[0]}}<br>"
                    "SHAP value: %{x:.4f}<br>High-demand probability: %{customdata[1]:.1%}<br>"
                    "Listing ID: %{customdata[2]}<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=0, line=dict(color="#333333", width=1))
    fig.update_layout(
        template="plotly_white",
        height=max(520, 40 * len(labels) + 160),
        margin=dict(l=10, r=20, t=55, b=60),
        title="SHAP summary: what moves the high-demand probability?",
        xaxis_title="SHAP value (negative lowers, positive raises the high-demand probability)",
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(labels))),
            ticktext=list(reversed(labels)),
            showgrid=False,
            zeroline=False,
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
    )
    return fig


def minimum_availability_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return high-demand percentage and listing-count matrices."""
    nights = pd.cut(data["MINIMUM_NIGHTS"], NIGHT_BINS, labels=NIGHT_LABELS)
    availability = pd.cut(data["AVAILABILITY_365"], AVAIL_BINS, labels=AVAIL_LABELS)
    grouped = data["HIGH_DEMAND"].groupby([nights, availability], observed=False)
    count = grouped.size().unstack().reindex(index=NIGHT_LABELS, columns=AVAIL_LABELS)
    rate = grouped.mean().unstack().reindex(index=NIGHT_LABELS, columns=AVAIL_LABELS) * 100
    rate = rate.where(count >= MIN_CELL_COUNT)
    return rate, count


def heatmap_figure(rate: pd.DataFrame, count: pd.DataFrame, overall: float) -> go.Figure:
    z = rate.to_numpy(dtype=float)
    text = []
    for i in range(len(NIGHT_LABELS)):
        row = []
        for j in range(len(AVAIL_LABELS)):
            value, n = z[i, j], int(count.iloc[i, j])
            row.append("no listings" if n == 0 else f"{value:.1f}%<br>n={n:,}" if np.isfinite(value) else f"n={n:,}")
        text.append(row)
    span = max(10, float(np.nanmax(np.abs(z - overall)))) if np.isfinite(z).any() else 25
    fig = go.Figure(
        go.Heatmap(
            z=z,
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
            hovertemplate="Minimum nights: %{y}<br>Availability: %{x}<br>% high demand: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="Minimum nights × availability and high demand",
        height=510,
        margin=dict(l=10, r=20, t=70, b=40),
        xaxis_title="Available days in the next 365",
        yaxis_title="Minimum stay required",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def performance_figure(metrics: dict) -> go.Figure:
    """Create a two-panel interactive ROC and precision–recall chart."""
    curves = pd.read_csv(RESULTS_DIR / "curves.csv")
    result = metrics["results"]["final_model_test"]
    threshold = metrics["threshold"]
    roc = curves[curves.curve == "roc"]
    pr = curves[curves.curve == "precision_recall"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ROC curve", "Precision–recall curve"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(x=roc.x, y=roc.y, mode="lines", name=f"ROC AUC = {result['roc_auc']:.3f}", line=dict(color=BLUE, width=3)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(color=GREY, dash="dash")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pr.x,
            y=pr.y,
            mode="lines",
            name=f"Average precision = {result['average_precision']:.3f}",
            line=dict(color=ORANGE, width=3),
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=float(pd.read_csv(ROOT / "data" / "test.csv")["HIGH_DEMAND"].mean()), line=dict(color=GREY, dash="dash"), row=1, col=2)
    fig.add_trace(
        go.Scatter(
            x=[result["fp"] / (result["fp"] + result["tn"])],
            y=[result["recall"]],
            mode="markers",
            name=f"Threshold {threshold}",
            marker=dict(color="#111111", size=10),
            hovertemplate="FPR: %{x:.1%}<br>Recall: %{y:.1%}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[result["recall"]],
            y=[result["precision"]],
            mode="markers",
            name="Operating point",
            marker=dict(color="#111111", size=10),
            hovertemplate="Recall: %{x:.1%}<br>Precision: %{y:.1%}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="True positive rate", range=[0, 1], row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0, 1.03], row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        title="Final test performance of the saved gradient-boosting model",
        height=480,
        margin=dict(l=50, r=25, t=85, b=55),
        legend=dict(orientation="h", y=-0.2),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def save_shap_png(points: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    selected = summary.head(13)
    labels = selected.feature_label.tolist()
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for position, label in enumerate(labels):
        sub = points[points.feature_label == label]
        rng = np.random.default_rng(SEED + position)
        y = np.full(len(sub), len(labels) - 1 - position, dtype=float) + rng.uniform(-0.24, 0.24, len(sub))
        ax.scatter(sub.shap_value, y, c=sub.value_rank, cmap="RdBu_r", vmin=0, vmax=1, s=18, alpha=0.65, linewidths=0)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(range(len(labels)), list(reversed(labels)))
    ax.set_xlabel("SHAP value (impact on high-demand probability)")
    ax.set_title("SHAP summary: global model explainability")
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Lower feature value", "Higher feature value"])
    fig.text(0.01, 0.01, "Each point is one sampled test listing. Positive SHAP values raise the predicted probability of high demand.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_heatmap_png(rate: pd.DataFrame, count: pd.DataFrame, overall: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    z = rate.to_numpy(dtype=float)
    span = max(10, float(np.nanmax(np.abs(z - overall)))) if np.isfinite(z).any() else 25
    image = ax.imshow(z, cmap="RdBu", vmin=overall - span, vmax=overall + span, aspect="auto")
    for i in range(len(NIGHT_LABELS)):
        for j in range(len(AVAIL_LABELS)):
            value, n = z[i, j], int(count.iloc[i, j])
            text = "no listings" if n == 0 else f"{value:.1f}%\nn={n:,}" if np.isfinite(value) else f"n={n:,}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(AVAIL_LABELS)), AVAIL_LABELS, rotation=20, ha="right")
    ax.set_yticks(range(len(NIGHT_LABELS)), NIGHT_LABELS)
    ax.set_xlabel("Available days in the next 365")
    ax.set_ylabel("Minimum stay required")
    ax.set_title("Minimum nights × availability and high demand")
    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label("% high demand")
    fig.text(0.01, 0.01, f"Overall high-demand share = {overall:.1f}%. Cells with fewer than {MIN_CELL_COUNT} listings are suppressed.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_performance_png(metrics: dict, path: Path) -> None:
    curves = pd.read_csv(RESULTS_DIR / "curves.csv")
    result = metrics["results"]["final_model_test"]
    roc = curves[curves.curve == "roc"]
    pr = curves[curves.curve == "precision_recall"]
    base = pd.read_csv(ROOT / "data" / "test.csv")["HIGH_DEMAND"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].plot(roc.x, roc.y, color=BLUE, linewidth=2.5, label=f"AUC = {result['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], color=GREY, linestyle="--", label="Random baseline")
    axes[0].scatter(result["fp"] / (result["fp"] + result["tn"]), result["recall"], color="#111111", zorder=3, label="Selected threshold")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    axes[1].plot(pr.x, pr.y, color=ORANGE, linewidth=2.5, label=f"AP = {result['average_precision']:.3f}")
    axes[1].axhline(base, color=GREY, linestyle="--", label=f"Baseline = {base:.3f}")
    axes[1].scatter(result["recall"], result["precision"], color="#111111", zorder=3, label="Selected threshold")
    axes[1].set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    for ax in axes:
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Final test performance of the saved gradient-boosting model")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_report(summary: pd.DataFrame, metrics: dict, explainer_name: str, overall: float, rate: pd.DataFrame) -> None:
    result = metrics["results"]["final_model_test"]
    top = summary.head(5)
    top_lines = "\n".join(
        f"- **{row.feature_label}** — mean absolute SHAP value `{row.mean_abs_shap:.4f}`; "
        f"positive contribution in `{row.positive_share:.1%}` of sampled listings."
        for row in top.itertuples()
    )
    max_cell = rate.stack().idxmax() if rate.notna().any().any() else ("n/a", "n/a")
    max_value = float(rate.loc[max_cell[0], max_cell[1]]) if rate.notna().any().any() else float("nan")
    min_cell = rate.stack().idxmin() if rate.notna().any().any() else ("n/a", "n/a")
    min_value = float(rate.loc[min_cell[0], min_cell[1]]) if rate.notna().any().any() else float("nan")
    text = f"""# Model explainability and dashboard outputs

## What was used

- Saved model: `{metrics['model']}` with the repository's existing feature list and threshold `{metrics['threshold']}`.
- SHAP method: **{explainer_name}**.
- SHAP sample: 500 test listings (or the full test set if it contains fewer rows), selected with random seed 42.
- Positive class: `HIGH_DEMAND = 1`, defined by the repository as at least 0.53 reviews per month.

## Global SHAP findings

The mean absolute SHAP value measures how much a feature moves the predicted high-demand probability on average. It describes model behaviour, not causation.

{top_lines}

## Model performance on the untouched test set

- Accuracy: **{result['accuracy']:.1%}**
- ROC-AUC: **{result['roc_auc']:.3f}**
- Precision: **{result['precision']:.1%}**
- Recall: **{result['recall']:.1%}**
- F1 score: **{result['f1']:.1%}**

## Minimum nights × availability

Across the cleaned, deduplicated data, the overall high-demand share is **{overall:.1f}%**. Among cells with at least {MIN_CELL_COUNT} listings, the highest observed share is **{max_value:.1f}%** for **{max_cell[0]} / {max_cell[1]}** and the lowest is **{min_value:.1f}%** for **{min_cell[0]} / {min_cell[1]}**. This is an observational association; it should not be presented as a causal effect.

## Files

- `chart_1_shap_summary.html` and `chart_1_shap_summary.png`
- `chart_2_minimum_nights_availability.html` and `chart_2_minimum_nights_availability.png`
- `chart_3_model_performance.html` and `chart_3_model_performance.png`
- `shap_summary.csv`, `shap_points.csv`, and `minimum_nights_availability.csv`

The Streamlit dashboard reads these saved outputs and does not retrain the model when it starts.
"""
    (OUTPUT_DIR / "model_explainability_report.md").write_text(text)


def main() -> None:
    # Avoid a noisy warning from loading a model produced with the repository's
    # pinned scikit-learn version in a newer runtime.
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    model, features, test_features, test_predictions, metrics = load_project()
    test_features = test_features[["ID"] + features]
    train = pd.read_csv(ROOT / "data" / "train.csv")
    validation = pd.read_csv(ROOT / "data" / "validation.csv")
    full_training = pd.concat([train, validation], ignore_index=True)

    sample_size = min(SHAP_SAMPLE_SIZE, len(test_features))
    sample = test_features.sample(sample_size, random_state=SEED).reset_index(drop=True)
    background = full_training[features].sample(min(SHAP_BACKGROUND_SIZE, len(full_training)), random_state=SEED).reset_index(drop=True)
    shap_values, explainer_name = compute_shap(model, features, background, sample)
    if shap_values.shape != (len(sample), len(features)):
        raise ValueError(f"SHAP output shape {shap_values.shape} does not match {(len(sample), len(features))}")

    points, summary = make_shap_tables(features, sample, shap_values, test_predictions)
    points.to_csv(OUTPUT_DIR / "shap_points.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "shap_summary.csv", index=False)

    cleaned = pd.read_csv(ROOT / "data" / "airbnb_dedup.csv")
    rate, count = minimum_availability_tables(cleaned)
    heat_long = (
        rate.rename_axis("MINIMUM_NIGHTS_BIN")
        .reset_index()
        .melt(id_vars="MINIMUM_NIGHTS_BIN", var_name="AVAILABILITY_BIN", value_name="HIGH_DEMAND_RATE")
    )
    count_long = (
        count.rename_axis("MINIMUM_NIGHTS_BIN")
        .reset_index()
        .melt(id_vars="MINIMUM_NIGHTS_BIN", var_name="AVAILABILITY_BIN", value_name="LISTINGS")
    )
    heat_long = heat_long.merge(count_long, on=["MINIMUM_NIGHTS_BIN", "AVAILABILITY_BIN"])
    heat_long.to_csv(OUTPUT_DIR / "minimum_nights_availability.csv", index=False)

    # Compact files make the standalone Plotly Dash add-on runnable without
    # requiring the complete original repository data directory.
    cleaned[["NEIGHBOURHOOD_GROUP", "ROOM_TYPE", "HOST_TYPE", "MINIMUM_NIGHTS",
             "AVAILABILITY_365", "HIGH_DEMAND"]].to_csv(
        OUTPUT_DIR / "dashboard_listings.csv", index=False
    )
    dashboard_metrics = dict(metrics)
    dashboard_metrics["test_high_demand_share"] = float(test_predictions["ACTUAL"].mean())
    (OUTPUT_DIR / "dashboard_metrics.json").write_text(json.dumps(dashboard_metrics, indent=2))
    pd.read_csv(RESULTS_DIR / "curves.csv").to_csv(OUTPUT_DIR / "dashboard_curves.csv", index=False)

    overall = float(cleaned["HIGH_DEMAND"].mean() * 100)
    fig1 = shap_figure(points, summary)
    fig2 = heatmap_figure(rate, count, overall)
    fig3 = performance_figure(metrics)
    fig1.write_html(OUTPUT_DIR / "chart_1_shap_summary.html", include_plotlyjs="cdn")
    fig2.write_html(OUTPUT_DIR / "chart_2_minimum_nights_availability.html", include_plotlyjs="cdn")
    fig3.write_html(OUTPUT_DIR / "chart_3_model_performance.html", include_plotlyjs="cdn")
    save_shap_png(points, summary, OUTPUT_DIR / "chart_1_shap_summary.png")
    save_heatmap_png(rate, count, overall, OUTPUT_DIR / "chart_2_minimum_nights_availability.png")
    save_performance_png(metrics, OUTPUT_DIR / "chart_3_model_performance.png")
    write_report(summary, metrics, explainer_name, overall, rate)

    print(f"SHAP explainer: {explainer_name}")
    print(f"SHAP sample: {len(sample):,} rows; features: {len(features)}")
    print("Top model features by mean absolute SHAP:")
    print(summary.head(10).to_string(index=False))
    print(f"Overall high-demand share: {overall:.2f}%")
    print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
