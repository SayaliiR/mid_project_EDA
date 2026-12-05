# Results summary

Each section names the script and the file the numbers come from.

## Data
`src/01_dedupe_split.py`, [dedupe_eda_check.csv](dedupe_eda_check.csv), [split.csv](split.csv)

- Repeated listings are matched on name, latitude, longitude and room type; the lowest ID is kept.
- 101,845 cleaned rows become 67,548 (34,297 removed).
- Split: 43,230 training, 10,808 validation, 13,510 test (seed 42).
- High demand: at least 0.53 reviews per month, the training median.

## Why price was left out (training rows only)
`src/02_price_test.py`, [price_1_each_feature_alone.csv](price_1_each_feature_alone.csv),
[price_2_remove_price.csv](price_2_remove_price.csv)

Each feature used alone (ROC-AUC): minimum nights 0.664, availability 0.633, host listing count 0.615,
price 0.501, random noise 0.500.

| Model | ROC-AUC with price | ROC-AUC without price |
|---|---|---|
| Logistic regression | 0.7090 | 0.7090 |
| Random forest | 0.7784 | 0.7795 |
| Gradient boosting | 0.7810 | 0.7817 |

In these tests, price adds no useful predictive value for our demand proxy. This does not show that price has
no effect on real bookings.

## Models tried (validation rows)
`src/03_train_validate.py`, [search_results.csv](search_results.csv),
[validation_metrics.csv](validation_metrics.csv)

57 sets of settings: 1 dummy, 6 logistic regression (grid search), 25 random forest and 25 gradient boosting
(random search). Best version of each:

| Model | Training ROC-AUC | Validation ROC-AUC | Validation accuracy (0.5) |
|---|---|---|---|
| Dummy | 0.500 | 0.500 | 49.9% |
| Logistic regression | 0.713 | 0.702 | 65.0% |
| Random forest | 0.937 | 0.780 | 71.2% |
| Gradient boosting (selected) | 0.848 | 0.781 | 71.2% |

Gradient boosting is only slightly ahead of random forest, with a smaller gap between training and validation.
Other model families, such as SVM, KNN, neural networks or XGBoost, were not tested.
Selected settings and the 0.51 threshold are in [selection.json](../model/selection.json).

## Curves and feature importance
`src/04_learning_curves.py`, `src/05_feature_importance.py`,
[curve_boosting_rounds.csv](curve_boosting_rounds.csv), [permutation_importance.csv](permutation_importance.csv)

- Lowest validation loss is 0.5613 at round 214; at the selected round 153 it is 0.5621.
- Drop in validation accuracy after shuffling (percentage points): minimum nights 11.39, availability 7.26,
  host listing count 3.49, longitude 2.12, latitude 1.00. Each other feature is below 0.6.
- Related features can share importance.

## Final test
`src/06_final_test.py`, [test_metrics.json](../model/test_metrics.json), [curves.csv](curves.csv)

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Average precision | Log loss |
|---|---|---|---|---|---|---|---|
| 71.1% | 71.2% | 71.1% | 71.1% | 71.1% | 0.785 | 0.782 | 0.558 |

Confusion matrix: 4,791 true negatives, 1,950 false positives, 1,956 false negatives, 4,813 true positives.
The dummy model's accuracy is 49.9%. On the rows used for fitting, the final model's accuracy is 75.2% and
ROC-AUC 0.838. No model settings were changed after the test.

## Backup: booking policies and ID verification (training and validation rows)
`src/08_policy_check.py`, [policy_check.csv](policy_check.csv)

- In the training rows, every option of instant booking, cancellation policy and host ID verification has
  49.8% to 50.4% high-demand listings.
- Changing one of these inputs moves the model's score by a median of 0.2 to 0.6 points out of 100, and changes
  the high/low label for 1.0% to 1.9% of comparisons. Changing minimum nights from 3 to 30 moves it by a median
  of 24.4 points and changes the label for 62.0%.
- Removing all three and retraining: validation accuracy 71.18% to 71.01%, ROC-AUC 0.7808 to 0.7801.
- These settings add little to prediction here. This does not show they have no effect on real bookings.
