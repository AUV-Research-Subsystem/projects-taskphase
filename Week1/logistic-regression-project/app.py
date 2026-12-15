import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Water Potability Predictor",
    layout="wide"
)

st.title("Water Potability Predictor ")

st.write(
    "Predict water potability using Logistic Regression."
)

# LOAD DATASET

@st.cache_data
def load_data():
    return pd.read_csv("logistic-regression-project/water_potability.csv")

try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Dataset not found. Place water_potability.csv "
        "inside logistic-regression-project."
    )
    st.stop()

# DATA PREPARATION

X = df.drop("Potability", axis=1)
y = df["Potability"]

# Training = 70%
# Validation = 15%
# Testing = 15%

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
   ("classifier", LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
))
])

model.fit(X_train, y_train)

#VALIDATION PROBABILITIES

val_probabilities = model.predict_proba(X_val)[:, 1]

# METRIC FUNCTION

def calculate_metrics(actual, predicted):

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        )
    }


st.header("Baseline vs Logistic Regression")

baseline_metrics = calculate_metrics(
    y_val, baseline_predictions
)

default_predictions = (
    val_probabilities >= 0.5
).astype(int)

logistic_metrics = calculate_metrics(
    y_val, default_predictions
)

comparison = pd.DataFrame({
    "Metric": baseline_metrics.keys(),
    "Baseline": baseline_metrics.values(),
    "Logistic Regression": logistic_metrics.values()
})

st.dataframe(comparison, use_container_width=True)


st.header("Adjust Classification Threshold")

threshold = st.slider(
    "Select probability threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

val_predictions = (
    val_probabilities >= threshold
).astype(int)

threshold_metrics = calculate_metrics(
    y_val, val_predictions
)

st.subheader("Validation Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{threshold_metrics['Accuracy']:.3f}")
col2.metric("Precision", f"{threshold_metrics['Precision']:.3f}")
col3.metric("Recall", f"{threshold_metrics['Recall']:.3f}")
col4.metric("F1 Score", f"{threshold_metrics['F1 Score']:.3f}")

st.write(
    f"Current threshold: {threshold}"
)


st.subheader("Validation Confusion Matrix")

cm = confusion_matrix(y_val, val_predictions)

fig, ax = plt.subplots()

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Potable", "Potable"]
)

display.plot(ax=ax, cmap="Blues")

st.pyplot(fig)


st.header("Final Test Evaluation")

# Keep the test threshold fixed at 0.5.
# Do not tune the model using test data.

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= 0.5
).astype(int)

test_metrics = calculate_metrics(
    y_test, test_predictions
)

test_baseline = DummyClassifier(
    strategy="most_frequent"
)

test_baseline.fit(X_train, y_train)

test_baseline_predictions = test_baseline.predict(X_test)

test_baseline_metrics = calculate_metrics(
    y_test, test_baseline_predictions
)

test_comparison = pd.DataFrame({
    "Metric": test_metrics.keys(),
    "Baseline": test_baseline_metrics.values(),
    "Logistic Regression": test_metrics.values()
})

st.dataframe(test_comparison, use_container_width=True)


st.subheader("Inspect an Incorrect Prediction")

incorrect_indices = np.flatnonzero(
    test_predictions != y_test.to_numpy()
)

if len(incorrect_indices) > 0:

    index = int(incorrect_indices[0])

    st.write(
        "Actual class:",
        int(y_test.iloc[index])
    )

    st.write(
        "Predicted class:",
        int(test_predictions[index])
    )

    st.write(
        "Predicted probability of potable water:",
        round(test_probabilities[index], 3)
    )

else:
    st.write("No incorrect predictions in this test sample.")


st.header("Try Your Own Water Sample")

input_values = {}

for feature in X.columns:

    median_value = float(X_train[feature].median())

    input_values[feature] = st.number_input(
        feature,
        value=median_value
    )

if st.button("Predict Water Potability"):

    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )

    probability = model.predict_proba(input_df)[0][1]

    prediction = int(probability >= threshold)

    st.write(
        f"Estimated probability of class 1: "
        f"{probability:.2%}"
    )

    if prediction == 1:

        st.success("Model predicts: Potable")

    else:

        st.warning("Model predicts: Not Potable")

    st.info(
        "Educational ML prediction only. "
        "This model cannot certify drinking water safety."
    )

st.header("Dataset Information")

st.write("Dataset shape:", df.shape)

st.write("Class distribution:")

st.bar_chart(df["Potability"].value_counts())

st.write("First five records:")

st.dataframe(df.head())