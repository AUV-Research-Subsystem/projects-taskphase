from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Titanic Logistic Regression", layout="wide")
st.title("Titanic Survival — Single Train/Val Split (ROC AUC & Precision)")

data_dir = Path(__file__).resolve().parent
train_path = data_dir / "train.csv"
test_path = data_dir / "test.csv"
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

st.sidebar.header("Model & Split Settings")
use_title = st.sidebar.checkbox("Extract Title from Name", value=True)
use_family_size = st.sidebar.checkbox("Add FamilySize feature", value=True)
val_size = st.sidebar.slider("Validation split size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
c_value = st.sidebar.slider("Regularization strength (C)", min_value=0.01, max_value=10.0, value=1.0)
threshold = st.sidebar.slider(
    "Classification threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    key="classification_threshold",
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if use_title:
        ##to extract the title from the name column and create new column called Title replaces any uncommon titles with "Rare".
        titles = out["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        common = {"Mr", "Miss", "Mrs", "Master"}
        out["Title"] = titles.where(titles.isin(common), "Rare").fillna("Rare")
    if use_family_size:
        out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    return out


train_fe = build_features(train_df)
test_fe = build_features(test_df)

numeric_cols = ["Age", "Fare", "SibSp", "Parch"]
if use_family_size:
    numeric_cols.append("FamilySize")

categorical_cols = ["Sex", "Pclass", "Embarked"]
if use_title:
    categorical_cols.append("Title")

feature_cols = numeric_cols + categorical_cols

X = train_fe[feature_cols]
y = train_fe["Survived"]
X_test = test_fe[feature_cols]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=val_size,
    stratify=y,
    random_state=42,
)

numeric_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(C=c_value, max_iter=1000, random_state=42)),
    ]
)

model.fit(X_train, y_train)
val_probs = model.predict_proba(X_val)[:, 1]
val_preds = (val_probs >= threshold).astype(int)

val_auc = roc_auc_score(y_val, val_probs)
val_prec = precision_score(y_val, val_preds, zero_division=0)

train_probs = model.predict_proba(X_train)[:, 1]
train_preds = (train_probs >= threshold).astype(int)
train_auc = roc_auc_score(y_train, train_probs)
train_prec = precision_score(y_train, train_preds, zero_division=0)

col1, col2 = st.columns(2)
col1.metric("Validation ROC AUC", f"{val_auc:.4f}")
col2.metric("Validation Precision", f"{val_prec:.4f}")

col3, col4 = st.columns(2)
col3.metric("Train Split ROC AUC", f"{train_auc:.4f}")
col4.metric("Train Split Precision", f"{train_prec:.4f}")

st.caption(
    f"Train rows: {len(X_train)} | Val rows: {len(X_val)} | Features: {', '.join(feature_cols)}"
)


model.fit(X, y)
test_probs = model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= threshold).astype(int)
submission = pd.DataFrame(
    {
        "PassengerId": test_df["PassengerId"],
        "Survived": test_preds,
    }
)

st.subheader("Submission Preview")
st.dataframe(submission.head(10), width="stretch")
st.write(f"Rows: {len(submission)} | Predicted survivors: {int(submission['Survived'].sum())}")

csv_bytes = submission.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download submission.csv",
    data=csv_bytes,
    file_name="submission.csv",
    mime="text/csv",
)