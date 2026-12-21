from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Data: is a penguin a Chinstrap (1) or an Adelie (0), judging by bill length?
df = pd.read_csv(Path(__file__).parent / "penguins.csv")
df = df[df["species"].isin(["Adelie", "Chinstrap"])]
X = df[["bill_length_mm"]]
y = (df["species"] == "Chinstrap").astype(int)

# 2. Split 60% train, 20% validation, 20% test (same class mix in each)
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

# 3. Model. The scaler is fitted on training data only.
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
majority = y_train.mode()[0]  # baseline: always guess the common class


def scores(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "F1": f1_score(actual, predicted, zero_division=0),
    }


def matrix(actual, predicted):
    names = ["Adelie", "Chinstrap"]
    return pd.DataFrame(confusion_matrix(actual, predicted, labels=[0, 1]),
                        index=["actual " + n for n in names], columns=["predicted " + n for n in names])


# 4. The screen
st.title("Chinstrap or Adelie?")
threshold = st.slider("Threshold: say Chinstrap if the probability is at least", 0.05, 0.95, 0.50, 0.05)
bill = st.slider("Bill length (mm)", 32.0, 60.0, 45.0, 0.5)
p = model.predict_proba(pd.DataFrame({"bill_length_mm": [bill]}))[0, 1]
st.metric("Probability of Chinstrap", f"{p:.2f}")
st.write("Prediction:", "**Chinstrap**" if p >= threshold else "**Adelie**")

val_p = model.predict_proba(X_val)[:, 1]
val_pred = (val_p >= threshold).astype(int)
st.subheader("Validation at this threshold")
st.table(pd.DataFrame({"logistic regression": scores(y_val, val_pred),
                       "baseline": scores(y_val, [majority] * len(y_val))}).T)
st.table(matrix(y_val, val_pred))

st.subheader("Wrong predictions on validation")
wrong = X_val.assign(actual=y_val.map({0: "Adelie", 1: "Chinstrap"}), probability=val_p)[val_pred != y_val]
st.dataframe(wrong)

# The test result always uses 0.50, so the slider cannot be tuned on test data.
if st.checkbox("Show final test result"):
    test_pred = (model.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    st.table(pd.DataFrame({"logistic regression": scores(y_test, test_pred),
                           "baseline": scores(y_test, [majority] * len(y_test))}).T)
    st.table(matrix(y_test, test_pred))
