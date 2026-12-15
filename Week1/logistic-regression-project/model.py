"""Shared code: data, split, model, metrics. Used by app.py."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["mean radius", "mean texture", "mean smoothness",
            "mean compactness", "mean concavity", "mean symmetry"]


def load_data():
    d = load_breast_cancer(as_frame=True)
    X = d.data[FEATURES]
    y = (d.target == 0).astype(int)  # 1 = malignant (the case we must not miss), 0 = benign
    return X, y


def split(X, y):
    """60 / 20 / 20 train / validation / test, split BEFORE the scaler is fitted."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def fit_models(X_tr, y_tr):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    return clf, base


def scores(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def choose_threshold(y_val, proba_val, min_recall=0.95):
    """Pick the highest threshold whose VALIDATION recall is at least min_recall."""
    for t in np.arange(0.9, 0.05, -0.05):
        if recall_score(y_val, (proba_val >= t).astype(int)) >= min_recall:
            return round(float(t), 2)
    return 0.5


def wrong_examples(X, y, proba, threshold, n=3):
    pred = (proba >= threshold).astype(int)
    out = X.copy()
    out["actual"] = np.where(y == 1, "malignant", "benign")
    out["predicted"] = np.where(pred == 1, "malignant", "benign")
    out["P(malignant)"] = proba.round(2)
    out = out[pred != y.values]
    # most confident mistakes first
    out["conf"] = np.abs(out["P(malignant)"] - threshold)
    return out.sort_values("conf", ascending=False).drop(columns="conf").head(n)
