#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from sys import argv

NUM = ("LAT", "LONG", "CONSTRUCTION_YEAR", "MINIMUM_NIGHTS",
       "CALCULATED_HOST_LISTINGS_COUNT", "AVAILABILITY_365")

CAT = ("NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD", "HOST_IDENTITY_VERIFIED",
       "INSTANT_BOOKABLE", "CANCELLATION_POLICY", "ROOM_TYPE", "HOST_TYPE")

PERF_FEATURES = ("NEIGHBOURHOOD_GROUP","ROOM_TYPE","HOST_TYPE")

def pipeline(estimator, scale=False):
	"""Preprocessing sits inside the pipeline, so it is fitted on the training rows only."""
	enc = (OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist") if scale else
		   OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1))
	prep = ColumnTransformer([("num", StandardScaler() if scale else "passthrough", NUM),
							  ("cat", enc, CAT)], sparse_threshold=0)
	return Pipeline([("prep", prep), ("model", estimator)])



def main():

	train = pd.concat(
		(
			pd.read_csv("data/train.csv"),
			pd.read_csv("data/validation.csv")
		)
	)

	test = pd.read_csv("data/test.csv")

	fix, ax = plt.subplots(3, figsize=(20,30))
	plt.suptitle("Model performance by grouped features", fontsize=30)

	# Evaluate across different features
	for col, feature in enumerate(PERF_FEATURES):

		# Record fitted model per group
		fitted = { grp : None for grp in train[feature].unique() }

		# Record metrics from testing
		results = { grp : None for grp in test[feature].unique() }

		# Train chosen model per group
		for group, data in train.groupby(feature, sort=False):
			X_train, y_train = data.drop(columns="HIGH_DEMAND"), data["HIGH_DEMAND"]

			fitted[group] = pipeline(
				HistGradientBoostingClassifier(
					l2_regularization=0.598145791725076,
    				learning_rate=0.03573884768117847,
    				max_iter=153,
    				max_leaf_nodes=120,
    				min_samples_leaf=23
				)
			).fit(X_train, y_train)
			
		# Get test results per group
		for group, data in test.groupby(feature, sort=False):

			X_test, y_test = data.drop(columns="HIGH_DEMAND"), data["HIGH_DEMAND"]

			y_pred = fitted[group].predict(X_test)
			y_prob = fitted[group].predict_proba(X_test)[:,1]

			results[group] = (
				balanced_accuracy_score(y_test, y_pred),
				f1_score(y_test, y_pred),
				roc_auc_score(y_test, y_prob)
			)

		curr_ax = ax[col]

		# Plot grouped bar chart of metrics
		pd.DataFrame.from_dict(
			results,
			orient="index",
			columns=(
				"Balanced Accuracy",
				"F1 Score",
				"ROC_AUC Score"

			)
		).plot.bar(
			ax=ax[col],
			rot=0
		)

		curr_ax.set_title(feature)
	
	# Path to save
	plt.savefig(argv[1])



if __name__ == "__main__":
	main()
