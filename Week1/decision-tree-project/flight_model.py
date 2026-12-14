from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


NUMERIC = ["dep_delay", "scheduled_hour"]
CATEGORICAL = ["origin", "dest"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "arr_delay"
DATA = Path(__file__).with_name("flights.csv.gz")
DEPTHS = range(1, 21)
TRAIN_SIZE = 40_000
BASELINE = "Carry departure delay forward"


@dataclass
class Experiment:
    splits: dict[str, pd.DataFrame]
    encoder: ColumnTransformer
    models: dict[int, DecisionTreeRegressor]
    depth_scores: pd.DataFrame
    selected_depth: int
    test_results: pd.DataFrame
    test_errors: pd.DataFrame


def score(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
    }


def run_experiment():
    flights = pd.read_csv(DATA, parse_dates=["date"])
    dates = flights["date"]
    train_end = pd.Timestamp("2013-09-01")
    validation_end = pd.Timestamp("2013-11-01")
    historical_train = flights.loc[dates < train_end]
    splits = {
        "Train": historical_train.sample(n=TRAIN_SIZE, random_state=13),
        "Validation": flights.loc[(dates >= train_end) & (dates < validation_end)],
        "Test": flights.loc[dates >= validation_end],
    }
    train, validation, test = splits.values()
    encoder = ColumnTransformer(
        [("airport", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATEGORICAL)],
        remainder="passthrough",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    ).fit(train[FEATURES])
    train_inputs = encoder.transform(train[FEATURES]).astype(np.float32).tocsc()
    validation_inputs = encoder.transform(validation[FEATURES]).astype(np.float32)
    baseline_validation = score(validation[TARGET], validation["dep_delay"])

    models = {}
    depth_scores = []
    for depth in DEPTHS:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=13)
        tree.fit(train_inputs, train[TARGET])
        models[depth] = tree
        training_mae = mean_absolute_error(train[TARGET], tree.predict(train_inputs))
        validation_score = score(validation[TARGET], tree.predict(validation_inputs))
        depth_scores.append({
            "Depth": depth,
            "Training MAE": training_mae,
            "Validation MAE": validation_score["MAE"],
            "Validation RMSE": validation_score["RMSE"],
            "Baseline validation MAE": baseline_validation["MAE"],
            "Leaves": tree.get_n_leaves(),
        })

    depth_scores = pd.DataFrame(depth_scores)
    # The grid is ordered from shallowest to deepest, so the first minimum wins ties.
    selected_depth = int(depth_scores.loc[depth_scores["Validation MAE"].idxmin(), "Depth"])
    test_prediction = models[selected_depth].predict(encoder.transform(test[FEATURES]))
    test_results = pd.DataFrame(
        [score(test[TARGET], test["dep_delay"]), score(test[TARGET], test_prediction)],
        index=[BASELINE, f"Decision tree (depth {selected_depth})"],
    )
    test_errors = test.assign(
        predicted=test_prediction, absolute_error=np.abs(test[TARGET] - test_prediction)
    )
    return Experiment(splits, encoder, models, depth_scores, selected_depth, test_results, test_errors)


def explain_prediction(study, depth, scenario):
    tree = study.models[depth]
    encoded = study.encoder.transform(scenario[FEATURES])
    route = tree.decision_path(encoded).indices
    labels = study.encoder.get_feature_names_out()
    structure = tree.tree_
    questions = []
    for node in route[:-1][:3]:
        feature = structure.feature[node]
        name = labels[feature]
        threshold = structure.threshold[node]
        value = float(encoded[0, feature])
        if name == "dep_delay":
            question = f"Departure delay ≤ {threshold:g} minutes?"
            answer = value <= threshold
        elif name == "scheduled_hour":
            question = f"Scheduled departure before {int(threshold) + 1:02d}:00?"
            answer = value <= threshold
        else:
            field, airport = name.split("_", 1)
            question = f"{'Origin' if field == 'origin' else 'Destination'} is {airport}?"
            answer = value == 1
        questions.append((question, "Yes" if answer else "No"))
    prediction = float(tree.predict(encoded)[0])
    return prediction, questions, int(structure.n_node_samples[route[-1]])
