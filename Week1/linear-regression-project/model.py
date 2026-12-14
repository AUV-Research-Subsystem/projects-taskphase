from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "auto_mpg.csv"
TARGET = "mpg"
NUMERIC = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
CATEGORICAL = ["origin"]
SEED = 42

# compared on validation, best one gets used
FEATURE_SETS = {
    "Weight only": (["weight"], []),
    "All specs": (NUMERIC, CATEGORICAL),
}


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def split_data(df: pd.DataFrame):
    # 60/20/20 split, done before fitting anything
    X = df[NUMERIC + CATEGORICAL + ["name"]]
    y = df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, random_state=SEED)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def make_pipeline(numeric, categorical) -> Pipeline:
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                      ("scale", StandardScaler())]), numeric)]
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([("prep", ColumnTransformer(transformers)), ("model", LinearRegression())])


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def train_all(splits):
    X_train, y_train = splits["train"]
    models = {"Baseline (predict mean mpg)": DummyRegressor(strategy="mean").fit(X_train[["weight"]], y_train)}
    for name, (num, cat) in FEATURE_SETS.items():
        models[f"Linear regression - {name}"] = make_pipeline(num, cat).fit(X_train, y_train)

    rows = []
    for name, model in models.items():
        for split_name in ("train", "val"):
            X, y = splits[split_name]
            X_in = X[["weight"]] if name.startswith("Baseline") else X
            rows.append({"model": name, "split": split_name, **regression_metrics(y, model.predict(X_in))})
    table = pd.DataFrame(rows)
    return models, table


def choose_model(table: pd.DataFrame) -> str:
    val = table[(table.split == "val") & table.model.str.startswith("Linear")]
    return val.sort_values("RMSE").iloc[0]["model"]


def final_test(models, splits, chosen: str) -> pd.DataFrame:
    X_test, y_test = splits["test"]
    rows = [
        {"model": "Baseline (predict mean mpg)",
         **regression_metrics(y_test, models["Baseline (predict mean mpg)"].predict(X_test[["weight"]]))},
        {"model": chosen, **regression_metrics(y_test, models[chosen].predict(X_test))},
    ]
    return pd.DataFrame(rows)


def coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    # undo the scaling so weights are mpg per real unit
    prep = pipeline.named_steps["prep"]
    lr = pipeline.named_steps["model"]
    num_cols = prep.transformers_[0][2]
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    rows = []
    for i, col in enumerate(num_cols):
        rows.append({"feature": col, "mpg change per +1 unit": lr.coef_[i] / scaler.scale_[i]})
    if len(prep.transformers_) > 1 and prep.transformers_[1][0] == "cat":
        enc = prep.named_transformers_["cat"]
        for j, cat in enumerate(enc.get_feature_names_out()):
            rows.append({"feature": cat, "mpg change per +1 unit": lr.coef_[len(num_cols) + j]})
    return pd.DataFrame(rows)


def build():
    df = load_data()
    splits = split_data(df)
    models, table = train_all(splits)
    chosen = choose_model(table)
    test_table = final_test(models, splits, chosen)
    return df, splits, models, table, chosen, test_table


if __name__ == "__main__":
    df, splits, models, table, chosen, test_table = build()
    print("Rows:", len(df), "| train/val/test:", [len(splits[s][1]) for s in ("train", "val", "test")])
    print("\nTrain vs validation:\n", table.round(3).to_string(index=False))
    print("\nChosen on validation:", chosen)
    print("\nTest (run once):\n", test_table.round(3).to_string(index=False))
    print("\nCoefficients:\n", coefficient_table(models[chosen]).round(3).to_string(index=False))
