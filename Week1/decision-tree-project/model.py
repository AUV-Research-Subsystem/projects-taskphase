"""Shared code: data, split, tree, metrics. Used by app.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "sex_male"]
CLASSES = ["Adelie", "Chinstrap", "Gentoo"]


def load_data():
    d = pd.read_csv(HERE / "data" / "penguins.csv").dropna()
    d["sex_male"] = (d["sex"] == "Male").astype(int)
    return d[FEATURES], d["species"]


def split(X, y):
    """60 / 20 / 20 train / validation / test (stratified so every species appears in each part)."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def fit_tree(X_tr, y_tr, depth):
    return DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_tr, y_tr)


def depth_curve(X_tr, y_tr, X_val, y_val, max_depth=12):
    rows = []
    for d in range(1, max_depth + 1):
        t = fit_tree(X_tr, y_tr, d)
        rows.append({"depth": d,
                     "train accuracy": accuracy_score(y_tr, t.predict(X_tr)),
                     "validation accuracy": accuracy_score(y_val, t.predict(X_val))})
    return pd.DataFrame(rows).set_index("depth")


def choose_depth(curve, tol=0.01):
    """Simplest tree whose VALIDATION accuracy is within tol of the best."""
    best = curve["validation accuracy"].max()
    return int(curve.index[curve["validation accuracy"] >= best - tol][0])


def scores(y_true, pred):
    return {"accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro"),
            "cm": confusion_matrix(y_true, pred, labels=CLASSES)}


def baseline(X_tr, y_tr):
    return DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)


def wrong_examples(X, y, pred, n=5):
    out = X.copy()
    out["actual"], out["predicted"] = y.values, pred
    return out[out["actual"] != out["predicted"]].head(n)
