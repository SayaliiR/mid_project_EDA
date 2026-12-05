#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import CalibrationDisplay as CD
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from sys import argv

NUM = ["LAT", "LONG", "CONSTRUCTION_YEAR", "MINIMUM_NIGHTS",
       "CALCULATED_HOST_LISTINGS_COUNT", "AVAILABILITY_365"]

CAT = ["NEIGHBOURHOOD_GROUP", "NEIGHBOURHOOD", "HOST_IDENTITY_VERIFIED",
       "INSTANT_BOOKABLE", "CANCELLATION_POLICY", "ROOM_TYPE", "HOST_TYPE"]

def pipeline(estimator, scale=False):
	"""Preprocessing sits inside the pipeline, so it is fitted on the training rows only."""
	enc = (OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist") if scale else
		   OrdinalEncoder(min_frequency=30, handle_unknown="use_encoded_value", unknown_value=-1))
	prep = ColumnTransformer([("num", StandardScaler() if scale else "passthrough", NUM),
							  ("cat", enc, CAT)], sparse_threshold=0)
	return Pipeline([("prep", prep), ("model", estimator)])



def main():

	# All except winner (gradient boosted tree)
	# Assign axis array index for plotting as well
	# Add representative names for subplot titles
	src = (
		(
			DummyClassifier(strategy="prior"),
			"Dummy Classifier",
			(0,0)
		),
		(
			LogisticRegression(C=0.1, max_iter=5000),
			"Logistic Regression",
			(0,1)
		),
		(
			RandomForestClassifier(
				max_depth=20,
				max_features=0.3,
				min_samples_leaf=5,
				n_estimators=469,
				random_state=42
			),
			"Random Forest",
			(1,0)
		)
	)

	train = pd.concat(
		(
			pd.read_csv("data/train.csv"),
			pd.read_csv("data/validation.csv")
		)
	)

	test = pd.read_csv("data/test.csv")

	X_train, y_train = train.drop(columns="HIGH_DEMAND"), train["HIGH_DEMAND"]
	X_test, y_test = test.drop(columns="HIGH_DEMAND"), test["HIGH_DEMAND"]

	# Visual canvas
	fig, ax = plt.subplots(2,2, figsize=(18,18))
	plt.suptitle("Calibration Curves", fontsize=30)

	# Train on best params, get probability scores
	for model, name, axes in src:
		fitted = pipeline(model).fit(X_train, y_train)
		scores = fitted.predict_proba(X_test)[:,1]
		
		curr_ax = ax[ axes[0] , axes[1] ]
		curr_ax.set_title(name)

		# Calibration curve
		CD.from_predictions(
			y_test,
			scores,
			n_bins=10,
			ax=curr_ax,
			ref_line=True
		)

	curr_ax = ax[1,1]

	# Add curve from chosen model
	chosen = pd.read_csv("artifacts/model/test_predictions.csv")
	CD.from_predictions(
		chosen["ACTUAL"],
		chosen["PROBABILITY"],
		n_bins=10,
		ax=curr_ax,
		ref_line=True
	)

	curr_ax.set_title("Gradient Boosting (Chosen)")
	
	# Path to save
	plt.savefig(argv[1])



if __name__ == "__main__":
	main()
