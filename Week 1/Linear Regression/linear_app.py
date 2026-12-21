from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# 1. Load and split the data: 60% train, 20% validation, 20% test
df = pd.read_csv(Path(__file__).parent / "flights.csv").sample(frac=1, random_state=42)
df["thousand_miles"] = df["distance"] / 1000
n = len(df)
first, second = int(0.6 * n), int(0.8 * n)
train, val, test = df.iloc[:first], df.iloc[first:second], df.iloc[second:]


# 2. Linear regression trained with mini-batch gradient descent
def fit(features, rate, epochs, batch):
    X, y = train[features].to_numpy(), train["air_time"].to_numpy()
    w, b = np.zeros(len(features)), 0.0
    rng = np.random.default_rng(1)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch):
            i = order[start:start + batch]
            error = X[i] @ w + b - y[i]
            w -= rate * 2 * X[i].T @ error / len(i)
            b -= rate * 2 * error.mean()
        losses.append(np.sqrt(np.mean((X @ w + b - y) ** 2)))
        if not np.isfinite(losses[-1]) or losses[-1] > 1e6:  # diverged
            break
    return w, b, losses


# 3. MAE, RMSE and R2
def scores(data, predicted):
    error = data["air_time"] - predicted
    r2 = 1 - (error ** 2).sum() / ((data["air_time"] - data["air_time"].mean()) ** 2).sum()
    return {"MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()), "R2": r2}


# 4. The screen
st.title("How long will the flight be?")
features = st.multiselect("Features", ["thousand_miles", "westbound"], ["thousand_miles", "westbound"])
rate = st.select_slider("Learning rate", [0.0001, 0.001, 0.05, 0.6], 0.05)
epochs = st.slider("Epochs", 5, 50, 20)
batch = st.select_slider("Batch size", [10, 50, 500], 50)
if not features:
    st.stop()

w, b, losses = fit(features, rate, epochs, batch)
st.subheader("Loss curve (training RMSE)")
st.line_chart(losses)
if not np.isfinite(losses[-1]) or losses[-1] > 1e6:
    st.error("The model diverged. Lower the learning rate.")
    st.stop()

baseline = train["air_time"].mean()   # always guess the average
st.subheader("Train and validation")
st.table(pd.DataFrame({
    "train": scores(train, train[features] @ w + b),
    "validation": scores(val, val[features] @ w + b),
    "validation baseline": scores(val, baseline),
}).T)

st.subheader("Worst validation predictions")
worst = val[["dest", "distance", "westbound", "air_time"]].copy()
worst["predicted"] = val[features] @ w + b
st.dataframe(worst.loc[(worst["air_time"] - worst["predicted"]).abs().nlargest(5).index])

st.subheader("Try a flight")
miles = st.slider("Distance (miles)", 100, 3000, 1000)
west = st.checkbox("Flying west")
row = {"thousand_miles": miles / 1000, "westbound": int(west)}
st.metric("Predicted air time (minutes)", round(sum(wi * row[f] for wi, f in zip(w, features)) + b))

# 5. Final test: tick only after you have chosen your settings on validation
if st.checkbox("Show final test result"):
    st.table(pd.DataFrame({
        "linear regression": scores(test, test[features] @ w + b),
        "baseline": scores(test, baseline),
    }).T)
