from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

st.title("Loan Approval Prediction")

st.write(
    "Decision tree project for learning and exploration."
)

data = pd.read_csv( Path(__file__).parent / "loan_train.csv")
st.subheader("Original data")
st.dataframe(data.head(10))
st.write("Total rows:", len(data))
st.write(
    "Duplicate full rows:",
    int(data.duplicated().sum())
)

features = ["ApplicantIncome","CoapplicantIncome","LoanAmount","Credit_History","Education","Property_Area"
]
st.write("Missing values in selected columns:")

missing_values = data[
    features + ["Loan_Status"]
].isna().sum()

st.dataframe(
    missing_values.rename("Missing values")
)

data = data.dropna(subset=["Loan_Status"])

X = data[features]
y = data["Loan_Status"]

X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.30,stratify=y,random_state=42)

X_val, X_test, y_val, y_test = train_test_split(X_temp,y_temp,test_size=0.50,stratify=y_temp,random_state=42)

st.subheader("Data split")
st.write("Training:", len(X_train),"| Validation:", len(X_val),"| Test:", len(X_test))

numeric_columns = ["ApplicantIncome", "CoapplicantIncome","LoanAmount"]

credit_column = ["Credit_History"]

category_columns = ["Education","Property_Area"]

category_steps = Pipeline([
    (
        "fill_missing",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encode",
        OneHotEncoder(handle_unknown="ignore")
    )
])


preprocessing = ColumnTransformer([
    (
        "numeric",
        SimpleImputer(strategy="median"),
        numeric_columns
    ),
    (
        "credit",
        SimpleImputer(strategy="most_frequent"),
        credit_column
    ),
    (
        "category",
        category_steps,
        category_columns
    )
])

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

validation_scores = []
models = []

for depth in [2, 3, 4, 5]:

    candidate = Pipeline([
        (
            "clean",
            clone(preprocessing)
        ),
        (
            "tree",
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            )
        )
    ])

    candidate.fit(X_train, y_train)

    val_predictions = candidate.predict(X_val)

    score = accuracy_score(
        y_val,
        val_predictions
    )

    validation_scores.append({
        "Tree depth": depth,
        "Validation accuracy": score
    })

    models.append(candidate)

best_index = max(
    range(len(models)),
    key=lambda i: validation_scores[i]["Validation accuracy"]
)

model = models[best_index]

test_predictions = model.predict(X_test)


st.subheader("Validation: choosing a tree")

baseline_val_predictions = baseline.predict(X_val)

baseline_val_accuracy = accuracy_score(
    y_val,
    baseline_val_predictions
)

st.write(
    "Baseline validation accuracy:",
    round(baseline_val_accuracy, 3)
)

st.dataframe(
    pd.DataFrame(validation_scores)
)

st.write(
    "Selected tree depth:",
    validation_scores[best_index]["Tree depth"]
)

st.subheader("Final test results")

baseline_test_predictions = baseline.predict(X_test)

baseline_test_accuracy = accuracy_score(
    y_test,
    baseline_test_predictions
)

model_test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

st.write(
    "Most common training class:",
    baseline.predict(X_train.iloc[:1])[0]
)

st.write(
    "Baseline test accuracy:",
    round(baseline_test_accuracy, 3)
)

st.write(
    "Decision tree test accuracy:",
    round(model_test_accuracy, 3)
)

st.subheader("Test confusion matrix")

fig, ax = plt.subplots()

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_predictions,
    labels=["N", "Y"],
    display_labels=[
        "Not approved (N)",
        "Approved (Y)"
    ],
    ax=ax,
    colorbar=False
)

st.pyplot(fig)

plt.close(fig)

st.subheader("Decision tree")

st.write(
    "The diagram shows up to the first three levels "
    "of the selected tree."
)

fig, ax = plt.subplots(figsize=(20, 9))

plot_tree(
    model.named_steps["tree"],
    feature_names=(
        model.named_steps["clean"].get_feature_names_out()
    ),
    class_names=model.named_steps["tree"].classes_,
    filled=True,
    rounded=True,
    max_depth=2,
    fontsize=8,
    ax=ax
)

st.pyplot(fig)

plt.close(fig)

st.subheader("Try a prediction")

st.write(
    "Loan amount is entered in thousands, "
    "as in the dataset."
)

income = st.number_input(
    "Applicant income",
    min_value=0.0,
    value=5000.0
)

co_income = st.number_input(
    "Co-applicant income",
    min_value=0.0,
    value=0.0
)

loan = st.number_input(
    "Loan amount (in thousands)",
    min_value=0.0,
    value=120.0
)

credit = st.selectbox(
    "Credit history recorded",
    [1.0, 0.0],
    format_func=lambda x: (
        "Meets criterion (1)"
        if x == 1.0
        else "Does not meet criterion (0)"
    )
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

area = st.selectbox(
    "Property area",
    ["Urban", "Semiurban", "Rural"]
)

if st.button("Predict loan status"):

    new_data = pd.DataFrame([
        {
            "ApplicantIncome": income,
            "CoapplicantIncome": co_income,
            "LoanAmount": loan,
            "Credit_History": credit,
            "Education": education,
            "Property_Area": area
        }
    ])

    prediction = model.predict(new_data)[0]

    if prediction == "Y":
        st.success("Predicted status: Approved (Y)")
    else:
        st.success("Predicted status: Not approved (N)")
