# Plotly Dash dashboard

This is the Plotly dashboard deliverable. It is separate from the repository's Streamlit app.

From the repository root:

From the downloaded add-on's `plotly_dashboard` folder:

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8050` in a browser.

The dashboard includes:

1. An interactive SHAP summary with a feature-count slider.
2. A minimum-nights × availability heatmap with borough, room-type, and host-type filters.
3. An individual-listing SHAP explanation.
4. ROC and precision–recall curves for the saved model on the untouched test set.

The dashboard reads compact generated files in `artifacts/explainability/` and does not train the model at startup. The ZIP already contains those files. The `src/07_model_explainability.py` script is only needed if you later regenerate the artifacts from the complete original repository.
