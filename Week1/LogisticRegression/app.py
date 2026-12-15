from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


st.title("Banknote Classification")
st.write(
    "An educational logistic regression example using image measurements."
)

data = pd.read_csv(Path(__file__).parent/"banknote.csv")
st.subheader("Dataset")
st.dataframe(data.head(20), alt="Banknote Dataset")
features = ["variance", "skewness", "curtosis", "entropy"]
X = data[features]
y = data["class"]

X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.30,random_state=42,stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp,
)

st.subheader("Data split")

st.write("Training records:", len(X_train))
st.write("Validation records:", len(X_val))
st.write("Test records:", len(X_test))

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(X_train, y_train)

val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

st.subheader("Results")
st.write(
    "Baseline class:",
    int(baseline.predict(X_val)[0]),
)
st.write(
    "Baseline validation accuracy:",
    round(
        accuracy_score(y_val, baseline.predict(X_val)),
        3,
    ),
)
st.write(
    "Model validation accuracy:",
    round(
        accuracy_score(y_val, val_predictions),
        3,
    ),
)
st.write(
    "Baseline test accuracy:",
    round(
        accuracy_score(y_test, baseline.predict(X_test)),
        3,
    ),
)

st.write(
    "Model test accuracy:",
    round(
        accuracy_score(y_test, test_predictions),
        3,
    ),
)

st.subheader("Test confusion matrix")

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
)

fig, ax = plt.subplots()

ConfusionMatrixDisplay(confusion_matrix=matrix,display_labels=["Class 0", "Class 1"],).plot(
    ax=ax,colorbar=False,
)

st.pyplot(fig)
plt.close(fig)

st.subheader("Precision and Recall")
st.write(
    "Precision:",
    round(
        precision_score(y_test, test_predictions),
        3,
    ),
)
st.write(
    "Recall:",
    round(
        recall_score(y_test, test_predictions),
        3,
    ),
)
st.subheader("Try a prediction")
st.write(
    "Enter measurements extracted from a banknote image, "
    "not an image itself."
)
variance = st.number_input("Variance",value=3.6216, format="%.4f",)
skewness = st.number_input("Skewness",value=8.6661,format="%.4f",)
curtosis = st.number_input("Curtosis",value=-2.8073,format="%.4f",)
entropy = st.number_input("Entropy",value=-0.4470,format="%.4f",)

if st.button("Predict class"):

    new_data = pd.DataFrame(
        [
            {
                "variance": variance,
                "skewness": skewness,
                "curtosis": curtosis,
                "entropy": entropy,
            }
        ]
    )

    prediction = model.predict(new_data)[0]

    probability = model.predict_proba(new_data)[0][1]

    st.success(f"Predicted class: {prediction}")

    st.write(
        f"Model probability for Class 1: {probability:.1%}"
    )

st.caption(
    "For learning only; do not use this app "
    "to authenticate real banknotes."
)