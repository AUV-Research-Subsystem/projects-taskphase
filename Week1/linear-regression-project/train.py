"""Train the laptop price model.

Usage: python train.py [path/to/laptop_price.csv]
Writes: model.joblib, metrics.json, worst_errors.csv, error_plot.png
"""
import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
CSV = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "data" / "laptop_price.csv")
CAT = ["Company", "TypeName", "Cpu_brand", "Gpu_brand", "Storage_type"]
NUM = ["Inches", "Ram_GB", "Storage_GB", "Weight_kg"]


def clean(df):
    """Turn the raw Kaggle columns into model features (row-by-row, no leakage)."""
    out = pd.DataFrame()
    out["Company"] = df["Company"].str.strip()
    out["TypeName"] = df["TypeName"].str.strip()
    out["Inches"] = df["Inches"].astype(float)
    out["Ram_GB"] = df["Ram"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    out["Weight_kg"] = df["Weight"].astype(str).str.extract(r"([\d.]+)")[0].astype(float)

    def cpu_brand(s):
        s = str(s)
        m = re.search(r"Core (i[3579])", s)
        if m:
            return "Intel Core " + m.group(1)
        return s.split()[0] + " " + s.split()[1] if len(s.split()) > 1 else s

    out["Cpu_brand"] = df["Cpu"].map(cpu_brand)
    out["Gpu_brand"] = df["Gpu"].astype(str).str.split().str[0]

    def storage(s):
        total, kinds = 0.0, set()
        for part in str(s).split("+"):
            m = re.search(r"([\d.]+)\s*(GB|TB)", part)
            if m:
                size = float(m.group(1)) * (1000 if m.group(2) == "TB" else 1)
                total += size
            for k in ("SSD", "HDD", "Flash", "Hybrid"):
                if k in part:
                    kinds.add(k)
        return total, "SSD" if "SSD" in kinds else (sorted(kinds)[0] if kinds else "Other")

    parsed = df["Memory"].map(storage)
    out["Storage_GB"] = parsed.map(lambda t: t[0])
    out["Storage_type"] = parsed.map(lambda t: t[1])
    out["price"] = df["Price_euros"].astype(float)
    return out.dropna()


def main():
    data = clean(pd.read_csv(CSV, encoding="latin-1"))
    X, y = data[CAT + NUM], np.log(data["price"])

    # 60 / 20 / 20 split BEFORE any preprocessing is fitted
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
            ("num", StandardScaler(), NUM),
        ]
    )
    model = Pipeline([("pre", pre), ("lr", LinearRegression())]).fit(X_tr, y_tr)
    base = DummyRegressor(strategy="median").fit(X_tr, y_tr)

    def scores(m, X_, y_):
        pred_eur = np.exp(m.predict(X_))
        true_eur = np.exp(y_)
        return {
            "MAE_eur": float(mean_absolute_error(true_eur, pred_eur)),
            "RMSE_eur": float(np.sqrt(mean_squared_error(true_eur, pred_eur))),
            "R2_log_price": float(r2_score(y_, m.predict(X_))),
        }

    metrics = {
        "n_rows": int(len(data)),
        "split": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te)},
        "baseline": {"train": scores(base, X_tr, y_tr), "validation": scores(base, X_val, y_val)},
        "linear_regression": {"train": scores(model, X_tr, y_tr), "validation": scores(model, X_val, y_val)},
    }
    # Test set is touched exactly once, after the model is fixed.
    metrics["baseline"]["test"] = scores(base, X_te, y_te)
    metrics["linear_regression"]["test"] = scores(model, X_te, y_te)

    # Worst misses on the validation set (for the "failures" write-up)
    v = X_val.copy()
    v["actual_eur"] = np.exp(y_val)
    v["predicted_eur"] = np.exp(model.predict(X_val))
    v["error_eur"] = v["predicted_eur"] - v["actual_eur"]
    v.reindex(v["error_eur"].abs().sort_values(ascending=False).index).head(8).round(0).to_csv(HERE / "worst_errors.csv")

    plt.figure(figsize=(5, 5))
    plt.scatter(v["actual_eur"], v["predicted_eur"], s=12, alpha=0.6)
    lim = [0, max(v["actual_eur"].max(), v["predicted_eur"].max()) * 1.05]
    plt.plot(lim, lim, "r--", label="perfect")
    plt.xlabel("Actual price (EUR)")
    plt.ylabel("Predicted price (EUR)")
    plt.title("Validation set: actual vs predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HERE / "error_plot.png", dpi=120)

    options = {c: sorted(data[c].unique().tolist()) for c in CAT}
    options["Ram_GB"] = sorted(data["Ram_GB"].unique().tolist())
    metrics["options"] = options
    joblib.dump(model, HERE / "model.joblib")
    with open(HERE / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ("split", "baseline", "linear_regression")}, indent=2))


if __name__ == "__main__":
    main()
