from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = Path(__file__).parent / "data" / "insurance.csv"
TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
SEED = 42
DEPTHS = list(range(1, 16))


def load_data():
    return pd.read_csv(DATA_PATH)


def split_data(df):
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, random_state=SEED)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def make_tree(max_depth, min_samples_leaf=1):
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),  # trees dont need scaling
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep),
                     ("tree", DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                                    random_state=SEED))])


def reg_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def depth_curve(splits, min_samples_leaf=1):
    rows = []
    for d in DEPTHS:
        m = make_tree(d, min_samples_leaf).fit(*splits["train"])
        for s in ("train", "val"):
            X, y = splits[s]
            rows.append({"depth": d, "split": s, **reg_metrics(y, m.predict(X))})
    return pd.DataFrame(rows)


def baseline_metrics(splits):
    base = DummyRegressor(strategy="mean").fit(*splits["train"])
    return base, {s: reg_metrics(splits[s][1], base.predict(splits[s][0])) for s in splits}


def choose_depth(curve):
    val = curve[curve.split == "val"]
    return int(val.sort_values("MAE").iloc[0]["depth"])


def feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]


def build():
    df = load_data()
    splits = split_data(df)
    base, base_m = baseline_metrics(splits)
    curve = depth_curve(splits)
    best_depth = choose_depth(curve)
    final = make_tree(best_depth).fit(*splits["train"])
    test = reg_metrics(splits["test"][1], final.predict(splits["test"][0]))
    return df, splits, base, base_m, curve, best_depth, final, test


if __name__ == "__main__":
    df, splits, base, base_m, curve, best_depth, final, test = build()
    print("Rows:", len(df), "| train/val/test:", [len(splits[s][1]) for s in splits])
    print("Baseline:", {s: {k: round(v) if k != "R2" else round(v, 3) for k, v in m.items()} for s, m in base_m.items()})
    print(curve.pivot(index="depth", columns="split", values="MAE").round(0).to_string())
    print("Chosen depth (validation MAE):", best_depth)
    print("TEST (once):", {k: round(v, 3) for k, v in test.items()})
