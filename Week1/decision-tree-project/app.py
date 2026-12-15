import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
    page_title="Machine Failure Predictor",
    layout="wide"
)

st.title("Machine Failure Prediction ")

st.write(
    "Predict industrial machine failures using Decision Trees."
)

# LOAD DATASET

@st.cache_data
def load_data():

    file_path = Path(__file__).with_name("ai4i2020.csv")

    return pd.read_csv(file_path)

try:

    df = load_data()

except FileNotFoundError:

    st.error("ai4i2020.csv not found in the project folder.")
    st.stop()

# SELECT FEATURES AND TARGET
# Exclude identifiers, categorical Type,
# and failure-mode columns to avoid leakage.

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]

y = df["Machine failure"]

# SPLIT DATA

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


baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)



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

# TRAIN TREES AT DIFFERENT DEPTHS
depths = [1, 2, 3, 5, 7, 10, 15, None]

results = []

models = {}

for depth in depths:

    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42,
        class_weight="balanced"
    )

    tree.fit(X_train, y_train)

    train_pred = tree.predict(X_train)

    val_pred = tree.predict(X_val)

    train_metrics = calculate_metrics(
        y_train, train_pred
    )

    val_metrics = calculate_metrics(
        y_val, val_pred
    )

    name = str(depth)

    models[name] = tree

    results.append({

        "Depth": name,

        "Training Accuracy": train_metrics["Accuracy"],

        "Validation Accuracy": val_metrics["Accuracy"],

        "Training F1": train_metrics["F1 Score"],

        "Validation F1": val_metrics["F1 Score"]

    })

results_df = pd.DataFrame(results)

# SELECT BEST DEPTH USING VALIDATION
best_row = results_df.loc[
    results_df["Validation F1"].idxmax()
]

best_depth = best_row["Depth"]

best_model = models[best_depth]

#  DISPLAY BASELINE COMPARISON

st.header("Baseline vs Decision Tree")

baseline_metrics = calculate_metrics(
    y_val, baseline_predictions
)

best_val_predictions = best_model.predict(X_val)

best_metrics = calculate_metrics(
    y_val, best_val_predictions
)

comparison = pd.DataFrame({

    "Metric": baseline_metrics.keys(),

    "Baseline": baseline_metrics.values(),

    "Decision Tree": best_metrics.values()

})

st.write("Selected tree depth:", best_depth)

st.dataframe(comparison, use_container_width=True)

# DEPTH SLIDER

st.header("Explore Decision Tree Complexity")

selected_depth = st.select_slider(

    "Choose maximum tree depth",

    options=[
        "1", "2", "3", "5", "7", "10", "15", "None"
    ],

    value="5"

)

selected_model = models[selected_depth]

selected_train = selected_model.predict(X_train)

selected_val = selected_model.predict(X_val)

train_metrics = calculate_metrics(
    y_train, selected_train
)

val_metrics = calculate_metrics(
    y_val, selected_val
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Training Performance")

    st.metric(
        "Accuracy",
        f"{train_metrics['Accuracy']:.3f}"
    )

    st.metric(
        "F1 Score",
        f"{train_metrics['F1 Score']:.3f}"
    )

with col2:

    st.subheader("Validation Performance")

    st.metric(
        "Accuracy",
        f"{val_metrics['Accuracy']:.3f}"
    )

    st.metric(
        "F1 Score",
        f"{val_metrics['F1 Score']:.3f}"
    )

# DEPTH PERFORMANCE GRAPH
st.header("Effect of Tree Depth")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    results_df["Depth"],
    results_df["Training F1"],
    marker="o",
    label="Training F1"
)

ax.plot(
    results_df["Depth"],
    results_df["Validation F1"],
    marker="o",
    label="Validation F1"
)

ax.set_xlabel("Tree Depth")

ax.set_ylabel("F1 Score")

ax.set_title("Training vs Validation Performance")

ax.legend()

ax.grid(True)

st.pyplot(fig)

# DECISION TREE VISUALIZATION

st.header("Decision Tree Visualization")

fig, ax = plt.subplots(figsize=(18, 8))

plot_tree(

    selected_model,

    feature_names=features,

    class_names=["No Failure", "Failure"],

    filled=True,

    max_depth=3,

    fontsize=8,

    ax=ax

)

st.pyplot(fig)



st.header("Final Test Evaluation")

# Use the depth selected using validation data.

test_predictions = best_model.predict(X_test)

test_metrics = calculate_metrics(
    y_test, test_predictions
)

test_baseline = DummyClassifier(
    strategy="most_frequent"
)

test_baseline.fit(X_train, y_train)

baseline_test_predictions = test_baseline.predict(X_test)

baseline_test_metrics = calculate_metrics(
    y_test, baseline_test_predictions
)

test_comparison = pd.DataFrame({

    "Metric": test_metrics.keys(),

    "Baseline": baseline_test_metrics.values(),

    "Decision Tree": test_metrics.values()

})

st.dataframe(test_comparison, use_container_width=True)

#CONFUSION MATRIX

st.subheader("Test Confusion Matrix")

cm = confusion_matrix(
    y_test, test_predictions
)

fig, ax = plt.subplots(figsize=(6, 5))

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["No Failure", "Failure"]

)

display.plot(ax=ax)

st.pyplot(fig)

# INSPECT INCORRECT PREDICTION

st.header("Inspect an Incorrect Prediction")

incorrect = np.flatnonzero(
    test_predictions != y_test.to_numpy()
)

if len(incorrect) > 0:

    index = int(incorrect[0])

    st.write(
        "Actual:",
        int(y_test.iloc[index])
    )

    st.write(
        "Predicted:",
        int(test_predictions[index])
    )

    st.write(
        "Input features:"
    )

    st.dataframe(
        X_test.iloc[[index]]
    )

else:

    st.write("No incorrect predictions in this test set.")

# USER PREDICTION
st.header("Predict Machine Failure")

user_input = {}

for feature in features:

    median = float(X_train[feature].median())

    user_input[feature] = st.number_input(

        feature,

        value=median

    )

if st.button("Predict Machine Status"):

    input_df = pd.DataFrame(
        [user_input],
        columns=features
    )

    prediction = best_model.predict(input_df)[0]

    if prediction == 1:

        st.error("Machine Failure Predicted!")

    else:

        st.success("No Machine Failure Predicted.")

    st.info(
        "This is an educational prediction, "
        "not a certified industrial safety system."
    )


st.header("Dataset Information")

st.write("Dataset shape:", df.shape)

st.write("Features:", features)

st.write("Target: Machine failure")

st.write("Class distribution:")

st.bar_chart(y.value_counts())

st.subheader("First Five Records")

st.dataframe(df.head())