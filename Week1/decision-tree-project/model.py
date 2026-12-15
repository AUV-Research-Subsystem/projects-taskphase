"""Shared code: data, features, split, tree, metrics. Used by app.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
MIN_REVIEWS = 50       # ignore games with too few reviews (their ratio is noise)
GOOD_RATIO = 0.80      # "well reviewed" = at least 80% positive reviews
GENRES = ["Action", "Adventure", "Casual", "Indie", "RPG", "Simulation", "Strategy",
          "Free to Play", "Early Access", "Massively Multiplayer", "Racing", "Sports"]
FEATURES = (["price", "required_age", "achievements", "release_year", "release_month",
             "windows", "mac", "linux", "single_player", "multi_player"]
            + ["g_" + g for g in GENRES])


class MissingData(Exception):
    pass


def find_csv():
    p = HERE / "data" / "steam.csv"
    if p.exists():
        return p
    others = sorted((HERE / "data").glob("*.csv"))
    if others:
        return others[0]
    raise MissingData("Put the Kaggle file steam.csv inside the data/ folder.")


def load_data():
    raw = pd.read_csv(find_csv())
    need = ["release_date", "platforms", "categories", "genres", "achievements", "required_age",
            "positive_ratings", "negative_ratings", "price"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise MissingData(f"The CSV is missing columns: {missing}. Found: {list(raw.columns)}")

    d = raw.copy()
    d["n_reviews"] = d["positive_ratings"] + d["negative_ratings"]
    d = d[d["n_reviews"] >= MIN_REVIEWS].copy()
    d["good"] = (d["positive_ratings"] / d["n_reviews"] >= GOOD_RATIO).astype(int)

    dt = pd.to_datetime(d["release_date"], errors="coerce")
    d["release_year"], d["release_month"] = dt.dt.year, dt.dt.month
    plat = d["platforms"].fillna("").str.lower()
    for p in ("windows", "mac", "linux"):
        d[p] = plat.str.contains(p).astype(int)
    cat = d["categories"].fillna("")
    d["single_player"] = cat.str.contains("Single-player").astype(int)
    d["multi_player"] = cat.str.contains("Multi-player").astype(int)
    gen = d["genres"].fillna("").str.split(";")
    for g in GENRES:
        d["g_" + g] = gen.map(lambda lst, g=g: int(g in lst))

    d = d.dropna(subset=FEATURES + ["good"])
    return d[FEATURES], d["good"]


def split(X, y):
    """60 / 20 / 20 train / validation / test, stratified on the label."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def fit_tree(X_tr, y_tr, depth):
    return DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_tr, y_tr)


def scores(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0)}


def depth_curve(X_tr, y_tr, X_val, y_val, max_depth=15):
    rows = []
    for d in range(1, max_depth + 1):
        t = fit_tree(X_tr, y_tr, d)
        rows.append({"depth": d,
                     "train accuracy": accuracy_score(y_tr, t.predict(X_tr)),
                     "validation accuracy": accuracy_score(y_val, t.predict(X_val)),
                     "train F1": f1_score(y_tr, t.predict(X_tr), zero_division=0),
                     "validation F1": f1_score(y_val, t.predict(X_val), zero_division=0)})
    return pd.DataFrame(rows).set_index("depth")


def choose_depth(curve, tol=0.005):
    """Simplest tree whose VALIDATION F1 is within tol of the best."""
    best = curve["validation F1"].max()
    return int(curve.index[curve["validation F1"] >= best - tol][0])


def baseline(X_tr, y_tr):
    return DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)


def wrong_examples(X, y, pred, n=5):
    out = X[["price", "release_year", "achievements"]].copy()
    out["actual"] = np.where(y.values == 1, "well reviewed", "not")
    out["predicted"] = np.where(pred == 1, "well reviewed", "not")
    return out[out["actual"] != out["predicted"]].head(n)
