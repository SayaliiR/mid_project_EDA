# What makes an NYC Airbnb listing high-demand?

DATA230 (Data Intelligence and Visualization) group project, using the
[NYC Airbnb Open Data](https://www.kaggle.com/datasets/arianazmoudeh/airbnbopendata) from Kaggle.

**Demand measure:** reviews per month, used as a proxy for bookings. A listing is **high-demand** when it has at
least 0.53 reviews per month (the median of the training rows).

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | Mid-project data cleaning and exploratory analysis |
| `mid_presentation/` | Mid-project Tableau workbook |
| `data/` | Cleaned data, data with repeated listings removed, and the train, validation and test files |
| `src/` | Main workflow, numbered in run order |
| `artifacts/model/` | Saved model, selected settings, test scores, predictions and test features |
| `artifacts/results/` | Score tables and curve data. Start with [results_summary.md](artifacts/results/results_summary.md) |
| `artifacts/figures/` | `presentation/` charts and the `backup/` policy check |
| `experiments/` | Extra work that is not part of the main talk, with its outputs |
| `streamlit_app/` | Dashboard ([instructions](streamlit_app/README.md)) |

## Setup

Tested with Python 3.10.18. Run every command from the repository root.

```bash
pip install -r requirements.txt
```

## Main workflow

The saved results are already in the repository. **Running a script overwrites its saved results.**
Run them in this order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/01_dedupe_split.py` | Removes repeated listings, splits the data and labels demand |
| 2 | `python src/02_price_test.py` | Compares price with the other candidate features (training rows only) |
| 3 | `python src/03_train_validate.py` | Grid and random search on training rows, selection on validation rows |
| 4 | `python src/04_learning_curves.py` | Loss, accuracy and training-size curves |
| 5 | `python src/05_feature_importance.py` | Permutation importance on validation rows |
| 6 | `python src/06_final_test.py` | Retrains on training and validation rows, evaluates on test rows, saves the model |
| 7 | `python src/07_presentation_charts.py` | Price and models-tried charts; redraws the ROC curve |
| 8 | `python src/08_policy_check.py` | Backup check on booking policies and ID verification |

Data split: 43,230 training, 10,808 validation and 13,510 test rows. All settings are chosen before step 6.
Do not tune anything using the test results.

## Dashboard

Download the borough boundary file first (see [streamlit_app/README.md](streamlit_app/README.md)); without it,
the borough map is replaced by a message.

```bash
pip install -r streamlit_app/requirements.txt
```

```bash
streamlit run streamlit_app/app.py
```

## Notebooks

The three notebooks were written in Google Colab.

- `EDA_Project_Data_Cleaning.ipynb` downloads the Kaggle data with `kagglehub` and saves `airbnb_cleaned.csv`
  in its working folder. To replace the repository copy, move that file to `data/`.
- `Exploratory_Analysis_NYC_Airbnb.ipynb` asks you to upload `data/airbnb_cleaned.csv`.
- `EDA_EXTENTION_&_DECISION_TABLE.ipynb` reads `../data/airbnb_cleaned.csv`, or `airbnb_cleaned.csv` in its
  working folder.

These notebooks use the data before repeated listings were removed, so their numbers can differ from the final
workflow. They also need `seaborn`, and the cleaning notebook needs `kagglehub`.

## Experiments (optional)

Run these after the main workflow. `04_learning_curves.py` starts a new experiment log;
`feature_experiments.py` and `tune.py` add rows to it each time they run.

```bash
python experiments/plot_search.py
```

```bash
python experiments/nonlinear.py
```

```bash
python experiments/feature_experiments.py
```

```bash
python experiments/tune.py --round 1
```

## Limits

- Reviews per month is a proxy. It is not a booking count.
- The results show associations, not causes.
- Repeated listings are matched on name, latitude, longitude and room type. Repeated records can differ in other
  columns, and the lowest ID is kept.
- Data cleaning and exploratory analysis were done before the split, so they included rows that later became
  test rows. The test file was also read when checking the split.
- Landmark coordinates used in `experiments/features.py` have their source links in that file.

## Map credit

Borough boundaries: NYC Department of City Planning (DCP). The file is not stored in this repository.
Details and the DCP notice are in [streamlit_app/README.md](streamlit_app/README.md).
