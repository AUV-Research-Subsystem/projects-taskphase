import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide"
)

st.title("Student Performance Predictor")
st.write("Predict student marks using Machine Learning.")

# CREATE DATASET
np.random.seed(42)

hours = np.random.uniform(1, 10, 200)
attendance = np.random.uniform(50, 100, 200)

noise = np.random.normal(0, 5, 200)

marks = (
    5 * hours +
    0.4 * attendance +
    noise
)

marks = np.clip(marks, 0, 100)

df = pd.DataFrame({
    "Study Hours": hours,
    "Attendance": attendance,
    "Marks": marks
})

# FEATURES AND TARGET
X = df[["Study Hours", "Attendance"]]
y = df["Marks"]
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)


baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

model = LinearRegression()
model.fit(X_train, y_train)

# MODEL EVALUATION
train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

def evaluate(y_actual, predictions):
    mae = mean_absolute_error(y_actual, predictions)
    rmse = np.sqrt(mean_squared_error(y_actual, predictions))
    r2 = r2_score(y_actual, predictions)

    return mae, rmse, r2

train_metrics = evaluate(y_train, train_predictions)
val_metrics = evaluate(y_val, val_predictions)
test_metrics = evaluate(y_test, test_predictions)

baseline_predictions = baseline.predict(X_test)
baseline_mae = mean_absolute_error(y_test, baseline_predictions)


st.header("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Test MAE", f"{test_metrics[0]:.2f}")
col2.metric("Test RMSE", f"{test_metrics[1]:.2f}")
col3.metric("Test R²", f"{test_metrics[2]:.3f}")

st.subheader("Baseline vs Linear Regression")

comparison = pd.DataFrame({
    "Model": ["Mean Baseline", "Linear Regression"],
    "Test MAE": [baseline_mae, test_metrics[0]]
})

st.dataframe(comparison, use_container_width=True)

st.subheader("Training vs Validation Performance")

performance = pd.DataFrame({
    "Dataset": ["Training", "Validation"],
    "MAE": [train_metrics[0], val_metrics[0]],
    "RMSE": [train_metrics[1], val_metrics[1]],
    "R²": [train_metrics[2], val_metrics[2]]
})

st.dataframe(performance, use_container_width=True)

#ERROR PLOT

st.subheader("Actual vs Predicted Marks")

fig, ax = plt.subplots()

ax.scatter(y_test, test_predictions)

ax.set_xlabel("Actual Marks")
ax.set_ylabel("Predicted Marks")
ax.set_title("Actual vs Predicted Values")

ax.plot([0, 100], [0, 100], linestyle="--")

st.pyplot(fig)

#USER PREDICTION
st.header("Predict Your Marks")

study_hours = st.slider(
    "Hours studied per day",
    1.0, 10.0, 5.0
)

attendance_input = st.slider(
    "Attendance percentage",
    50, 100, 80
)

if st.button("Predict Marks"):

    input_data = pd.DataFrame({
        "Study Hours": [study_hours],
        "Attendance": [attendance_input]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Marks: {prediction[0]:.2f}"
    )

    st.info(
        "This prediction is based on simulated educational data."
    )


st.header("Dataset Information")

st.write("Dataset contains 200 simulated student records.")

st.dataframe(df.head(10))

st.write("Features:", list(X.columns))
st.write("Target: Marks")