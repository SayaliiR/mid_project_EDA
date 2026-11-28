# Streamlit app

Needs Python 3.10. Run these from the repository root.

```bash
pip install -r streamlit_app/requirements.txt
```

```bash
streamlit run streamlit_app/app.py
```

The app opens on your own computer. It loads saved files and trains nothing. It needs `data/airbnb_dedup.csv`. Usage statistics are turned off in `.streamlit/config.toml`.

The Understand the model tab also needs `artifacts/model/test_metrics.json` and
`artifacts/results/permutation_importance.csv`.

Try a prediction also needs `artifacts/model/model.joblib`, `data/train.csv` and `data/validation.csv`
(typical locations, form starting values and the similar-listing count).

## Borough boundary file (not stored in GitHub)

The borough map needs `data/nyc_borough_boundaries.geojson`. Download it from the repository root:

```bash
curl --fail -o data/nyc_borough_boundaries.geojson "https://services5.arcgis.com/GfwWNkhOj9bNBqoJ/arcgis/rest/services/NYC_Borough_Boundary/FeatureServer/0/query?where=1=1&outFields=*&outSR=4326&f=pgeojson"
```

- Credit: Borough boundaries, NYC Department of City Planning (DCP), clipped to shoreline.
- Source description: https://www.arcgis.com/sharing/rest/content/items/e740addebac54632a5f216fd778af06d?f=pjson
- Accessed 2026-11-26 (about 4.3 MB).
- DCP notice: provided for informational purposes only. DCP does not warrant completeness, accuracy, content,
  or fitness for any purpose, and DCP and the City are not liable for deficiencies, including in applications
  that use the dataset.
- Reuse and redistribution permission was not clearly stated in the description we checked, so the file is
  listed in `.gitignore`.

