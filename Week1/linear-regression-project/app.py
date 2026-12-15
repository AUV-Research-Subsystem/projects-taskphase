import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Diabetes Progression Predictor", layout="wide")
st.title("Diabetes Progression Predictor (Linear Regression)")
st.write("Predicts disease progression one year after baseline from 10 patient measurements. "
         "This is a learning exercise, not a medical tool.")


@st.cache_resource
def load_and_train():
    data = load_diabetes(as_frame=True)
    X, y = data.data, data.target

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42
    )

    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
    return model, baseline, X, X_val, y_val, X_test, y_test


def get_metrics(m, X_part, y_part):
    preds = m.predict(X_part)
    return {
        "MAE": mean_absolute_error(y_part, preds),
        "RMSE": np.sqrt(mean_squared_error(y_part, preds)),
        "R²": r2_score(y_part, preds),
    }


model, baseline, X, X_val, y_val, X_test, y_test = load_and_train()

# Sidebar: one slider per patient measurement
st.sidebar.header("Patient measurements")
st.sidebar.caption("Values are standardized, as in the original dataset. "
                   "The default is the average patient.")
inputs = {}
for col in X.columns:
    inputs[col] = st.sidebar.slider(
        col,
        float(X[col].min()),
        float(X[col].max()),
        float(X[col].mean()),
        step=0.001,
        format="%.3f",
    )

# Live prediction
st.subheader("Predicted progression for these measurements")
new_patient = pd.DataFrame([inputs])
prediction = model.predict(new_patient)[0]
st.metric("Predicted progression", f"{prediction:.1f}")
st.caption("Move the sliders to see how the prediction changes.")

# What the model learned
st.subheader("What the model learned")
st.write("Each bar is the change in predicted progression for a one-unit increase in that "
         "measurement, holding the others fixed. Positive bars push predictions up.")
coefs = pd.Series(model[-1].coef_, index=X.columns).sort_values()
st.bar_chart(coefs)

# Performance on validation data
st.subheader("Performance on validation data")
rows = []
for name, m in [("Baseline (predict average)", baseline), ("Linear regression", model)]:
    rows.append({"Model": name, **get_metrics(m, X_val, y_val)})
st.dataframe(pd.DataFrame(rows).round(2))

# Residual plots
st.subheader("Residual plots (validation data)")
val_pred = model.predict(X_val)
residuals = y_val - val_pred

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(val_pred, residuals, alpha=0.6)
ax[0].axhline(0, color="red", linestyle="--")
ax[0].set_xlabel("Predicted progression")
ax[0].set_ylabel("Residual (actual - predicted)")
ax[0].set_title("Residuals vs. predictions")

ax[1].scatter(y_val, val_pred, alpha=0.6)
ax[1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], color="red", linestyle="--")
ax[1].set_xlabel("Actual progression")
ax[1].set_ylabel("Predicted progression")
ax[1].set_title("Predicted vs. actual")
plt.tight_layout()
st.pyplot(fig)

# Largest errors
st.subheader("Five largest errors (validation data)")
worst = X_val.copy()
worst["actual"] = y_val
worst["predicted"] = val_pred
worst["error"] = residuals
worst = worst.reindex(residuals.abs().sort_values(ascending=False).index).head(5)
st.dataframe(worst[["actual", "predicted", "error"]].round(1))

# Final test set: fixed, not affected by the sliders
st.subheader("Final test set (checked once)")
test_rows = []
for name, m in [("Baseline (predict average)", baseline), ("Linear regression", model)]:
    test_rows.append({"Model": name, **get_metrics(m, X_test, y_test)})
st.dataframe(pd.DataFrame(test_rows).round(2))