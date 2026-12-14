from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "sonar.csv"
SEED = 42
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
MIN_RECALL = 0.90  # want to catch at least 90% of mines


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns="label")
    y = (df["label"] == "M").astype(int)  # mine = 1
    return df, X, y


def split_data(X, y):
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25,
                                                      stratify=y_rest, random_state=SEED)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def fit_models(splits):
    X_train, y_train = splits["train"]
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    # C picked with cv on train only so val stays free for the threshold
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
    search = GridSearchCV(pipe, {"model__C": C_GRID}, scoring="f1",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    search.fit(X_train, y_train)
    cv_table = pd.DataFrame({"C": C_GRID,
                             "mean CV F1": search.cv_results_["mean_test_score"],
                             "std": search.cv_results_["std_test_score"]})
    return baseline, search.best_estimator_, search.best_params_["model__C"], cv_table


def metrics_at(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "cm": confusion_matrix(y_true, pred, labels=[0, 1]),
    }


def choose_threshold(y_val, prob_val, min_recall=MIN_RECALL):
    best = 0.5
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        if recall_score(y_val, (prob_val >= t).astype(int)) >= min_recall:
            best = t
    return float(best)


def build():
    df, X, y = load_data()
    splits = split_data(X, y)
    baseline, model, best_C, cv_table = fit_models(splits)
    probs = {s: model.predict_proba(splits[s][0])[:, 1] for s in splits}
    chosen_t = choose_threshold(splits["val"][1], probs["val"])
    return df, splits, baseline, model, best_C, cv_table, probs, chosen_t


def summary_rows(splits, baseline, probs, thresholds):
    rows = []
    for s in ("train", "val"):
        X, y = splits[s]
        bp = baseline.predict(X)
        rows.append({"model": "Baseline (always 'mine')", "split": s,
                     **{k: v for k, v in metrics_at(y, bp.astype(float), 0.5).items() if k != "cm"}})
        for t in thresholds:
            rows.append({"model": f"Logistic, threshold {t:.2f}", "split": s,
                         **{k: v for k, v in metrics_at(y, probs[s], t).items() if k != "cm"}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df, splits, baseline, model, best_C, cv_table, probs, chosen_t = build()
    print("Rows:", len(df), "| mines:", int((df.label == "M").sum()), "| rocks:", int((df.label == "R").sum()))
    print("train/val/test sizes:", [len(splits[s][1]) for s in splits])
    print("\nCV on training set:\n", cv_table.round(3).to_string(index=False), "\nbest C:", best_C)
    print("\nChosen threshold (validation, recall >= 0.90):", chosen_t)
    print(summary_rows(splits, baseline, probs, [0.5, chosen_t]).round(3).to_string(index=False))
    y_test = splits["test"][1]
    m = metrics_at(y_test, probs["test"], chosen_t)
    b = metrics_at(y_test, baseline.predict(splits["test"][0]).astype(float), 0.5)
    print("\nTEST (once) logistic @", chosen_t, {k: round(v, 3) for k, v in m.items() if k != "cm"}, "\n", m["cm"])
    print("TEST baseline", {k: round(v, 3) for k, v in b.items() if k != "cm"})
