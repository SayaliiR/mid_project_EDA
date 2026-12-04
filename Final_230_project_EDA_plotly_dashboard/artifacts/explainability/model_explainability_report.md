# Model explainability and dashboard outputs

## What was used

- Saved model: `gradient_boosting` with the repository's existing feature list and threshold `0.51`.
- SHAP method: **TreeExplainer on the encoded model**.
- SHAP sample: 500 test listings (or the full test set if it contains fewer rows), selected with random seed 42.
- Positive class: `HIGH_DEMAND = 1`, defined by the repository as at least 0.53 reviews per month.

## Global SHAP findings

The mean absolute SHAP value measures how much a feature moves the predicted high-demand probability on average. It describes model behaviour, not causation.

- **Minimum nights** — mean absolute SHAP value `0.1241`; positive contribution in `67.0%` of sampled listings.
- **Availability (days)** — mean absolute SHAP value `0.0778`; positive contribution in `72.0%` of sampled listings.
- **Host listing count** — mean absolute SHAP value `0.0598`; positive contribution in `40.6%` of sampled listings.
- **Longitude** — mean absolute SHAP value `0.0366`; positive contribution in `51.6%` of sampled listings.
- **Room type** — mean absolute SHAP value `0.0248`; positive contribution in `52.6%` of sampled listings.

## Model performance on the untouched test set

- Accuracy: **71.1%**
- ROC-AUC: **0.785**
- Precision: **71.2%**
- Recall: **71.1%**
- F1 score: **71.1%**

## Minimum nights × availability

Across the cleaned, deduplicated data, the overall high-demand share is **50.0%**. Among cells with at least 30 listings, the highest observed share is **71.2%** for **2–3 nights / 91–180 days** and the lowest is **11.2%** for **7–29 nights / 0 days**. This is an observational association; it should not be presented as a causal effect.

## Files

- `chart_1_shap_summary.html` and `chart_1_shap_summary.png`
- `chart_2_minimum_nights_availability.html` and `chart_2_minimum_nights_availability.png`
- `chart_3_model_performance.html` and `chart_3_model_performance.png`
- `shap_summary.csv`, `shap_points.csv`, and `minimum_nights_availability.csv`

The Streamlit dashboard reads these saved outputs and does not retrain the model when it starts.
