from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


WEATHER = {1: "Clear or partly cloudy", 2: "Misty or cloudy", 3: "Light rain or snow"}
FEATURES = ["temperature_c", "humidity_pct", "workingday", "weathersit"]
TARGET = "cnt"
DATA = Path(__file__).with_name("day.csv")


@dataclass
class Experiment:
    splits: dict[str, pd.DataFrame]
    baseline: DummyRegressor
    model: object
    scores: pd.DataFrame
    test_errors: pd.DataFrame


def run_experiment():
    days = pd.read_csv(DATA, parse_dates=["dteday"]).sort_values("dteday")
    days["temperature_c"] = days["temp"] * 41
    days["humidity_pct"] = days["hum"] * 100
    train_end = int(len(days) * 0.6)
    validation_end = int(len(days) * 0.8)
    splits = {
        "Train": days.iloc[:train_end],
        "Validation": days.iloc[train_end:validation_end],
        "Test": days.iloc[validation_end:],
    }
    train = splits["Train"]
    baseline = DummyRegressor(strategy="mean").fit(train[FEATURES], train[TARGET])
    features = ColumnTransformer(
        [("weather", OneHotEncoder(drop="first"), ["weathersit"])],
        remainder="passthrough",
    )
    model = make_pipeline(features, LinearRegression()).fit(train[FEATURES], train[TARGET])

    scores = []
    for split, frame in splits.items():
        for name, estimator in [("Training mean", baseline), ("Linear regression", model)]:
            actual = frame[TARGET]
            prediction = estimator.predict(frame[FEATURES])
            scores.append({
                "Split": split,
                "Model": name,
                "MAE": mean_absolute_error(actual, prediction),
                "RMSE": root_mean_squared_error(actual, prediction),
                "R²": r2_score(actual, prediction),
            })

    test = splits["Test"]
    errors = test[["dteday", TARGET, "weathersit"]].rename(
        columns={"dteday": "Date", TARGET: "Actual", "weathersit": "Weather"}
    )
    errors["Weather"] = errors["Weather"].map(WEATHER)
    errors["Predicted"] = model.predict(test[FEATURES])
    errors["Residual"] = errors["Actual"] - errors["Predicted"]
    return Experiment(splits, baseline, model, pd.DataFrame(scores), errors)
