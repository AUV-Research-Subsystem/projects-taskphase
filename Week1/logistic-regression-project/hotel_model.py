from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = ["lead_time", "stay_nights", "is_repeated_guest"]
CATEGORICAL = ["hotel", "distribution_channel"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_canceled"
DATA = Path(__file__).with_name("bookings.csv.gz")
THRESHOLDS = [percent / 100 for percent in range(5, 100, 5)]
CLASS_NAMES = ["Kept booking", "Canceled / no-show"]


@dataclass
class Evaluation:
    metrics: dict
    matrix: pd.DataFrame


@dataclass
class Experiment:
    splits: dict[str, pd.DataFrame]
    model: Pipeline
    threshold: float
    validation_scores: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    validation_baseline: Evaluation
    test_baseline: Evaluation
    test_model: Evaluation


def evaluate(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0
    )
    matrix = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=[0, 1]),
        index=pd.Index(CLASS_NAMES, name="Actual"),
        columns=pd.Index(CLASS_NAMES, name="Predicted"),
    )
    return Evaluation(
        {"Accuracy": accuracy_score(actual, predicted), "Precision": precision,
         "Recall": recall, "F1": f1},
        matrix,
    )


def classify(probabilities, threshold):
    return (np.asarray(probabilities) >= threshold).astype(int)


def run_experiment():
    bookings = pd.read_csv(DATA, parse_dates=["arrival_date"])
    arrivals = bookings["arrival_date"]
    train_end = pd.Timestamp("2017-01-01")
    validation_end = pd.Timestamp("2017-05-01")
    splits = {
        "Train": bookings.loc[arrivals < train_end],
        "Validation": bookings.loc[(arrivals >= train_end) & (arrivals < validation_end)],
        "Test": bookings.loc[arrivals >= validation_end],
    }
    train = splits["Train"]
    validation = splits["Validation"]
    test = splits["Test"]

    preparation = ColumnTransformer([
        ("scale", StandardScaler(), NUMERIC),
        ("encode", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(preparation, LogisticRegression(max_iter=1000))
    model.fit(train[FEATURES], train[TARGET])
    baseline = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train[TARGET])

    validation_probability = model.predict_proba(validation[FEATURES])[:, 1]
    validation_scores = pd.DataFrame([
        {"Threshold": threshold, **evaluate(
            validation[TARGET], classify(validation_probability, threshold)
        ).metrics}
        for threshold in THRESHOLDS
    ])
    # Prefer fewer alerts when validation F1 ties.
    best = validation_scores.sort_values(["F1", "Threshold"], ascending=False).iloc[0]
    threshold = float(best["Threshold"])

    test_probability = model.predict_proba(test[FEATURES])[:, 1]
    test_predictions = classify(test_probability, threshold)
    return Experiment(
        splits=splits,
        model=model,
        threshold=threshold,
        validation_scores=validation_scores,
        validation=validation.assign(Probability=validation_probability),
        test=test.assign(Probability=test_probability, Predicted=test_predictions),
        validation_baseline=evaluate(validation[TARGET], baseline.predict(validation[FEATURES])),
        test_baseline=evaluate(test[TARGET], baseline.predict(test[FEATURES])),
        test_model=evaluate(test[TARGET], test_predictions),
    )


def error_examples(test):
    missed = test.loc[(test[TARGET] == 1) & (test["Predicted"] == 0)].nsmallest(1, "Probability")
    false_alarms = test.loc[(test[TARGET] == 0) & (test["Predicted"] == 1)].nlargest(
        1, "Probability"
    )
    return pd.concat([
        missed.assign(Error="Missed cancellation"),
        false_alarms.assign(Error="False alarm"),
    ])
