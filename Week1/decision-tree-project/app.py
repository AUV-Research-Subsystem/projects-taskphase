import streamlit as st
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Wine Cultivar Decision Tree", layout="wide")
st.title("Wine Cultivar Classifier (Decision Tree)")
st.write("Predicts which of three grape cultivars a wine came from, using 13 chemical measurements. "
         "This is a learning exercise, not a quality-control tool.")

CULTIVARS = ["cultivar 0", "cultivar 1", "cultivar 2"]


@st.cache_resource
def load_data():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    return X, X_train, X_val, X_test, y_train, y_val, y_test


@st.cache_resource
def train_tree(max_depth):
    return DecisionTreeClassifier(max_depth=max_depth, random_state=42).fit(X_train, y_train)


X, X_train, X_val, X_test, y_train, y_val, y_test = load_data()

# Sidebar: the depth slider is the main interaction
st.sidebar.header("Tree settings")
depth = st.sidebar.slider("Maximum depth (number of questions)", 1, 10, 2)
st.sidebar.caption("Shallow trees can underfit. Deep trees can overfit. "
                   "Compare training and validation accuracy.")

tree = train_tree(depth)

# Results for the chosen depth (validation data)
st.subheader(f"Results on validation data (depth {depth})")
val_pred = tree.predict(X_val)
col1, col2 = st.columns(2)
with col1:
    st.metric("Training accuracy", f"{accuracy_score(y_train, tree.predict(X_train)):.3f}")
    st.metric("Validation accuracy", f"{accuracy_score(y_val, val_pred):.3f}")
with col2:
    st.write("Confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(
        confusion_matrix(y_val, val_pred), index=CULTIVARS, columns=CULTIVARS
    ))

# Training vs. validation across depths
st.subheader("Training vs. validation accuracy at each depth")
depth_rows = []
for d in range(1, 11):
    t = train_tree(d)
    depth_rows.append({
        "depth": d,
        "training": accuracy_score(y_train, t.predict(X_train)),
        "validation": accuracy_score(y_val, t.predict(X_val)),
    })
st.line_chart(pd.DataFrame(depth_rows).set_index("depth"))
st.caption("When the training line keeps rising but the validation line flattens, "
           "the tree is memorizing training wines (overfitting).")

# The tree as questions
st.subheader("The tree as a set of questions")
st.code(export_text(tree, feature_names=list(X.columns)))

# Predict a new wine
st.subheader("Predict a wine's cultivar")
st.caption("Each slider starts at the median value for that measurement.")
inputs = {}
slider_cols = st.columns(3)
for i, col in enumerate(X.columns):
    with slider_cols[i % 3]:
        inputs[col] = st.slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].median()),
            step=0.01,
        )
prediction = tree.predict(pd.DataFrame([inputs]))[0]
st.success(f"Predicted cultivar: {CULTIVARS[prediction]}")

# Final test set: fixed at depth 2, not affected by the slider
st.subheader("Final test set (depth 2, checked once)")
best = train_tree(2)
test_pred = best.predict(X_test)
st.write(f"Test accuracy: {accuracy_score(y_test, test_pred):.3f}")
st.dataframe(pd.DataFrame(
    confusion_matrix(y_test, test_pred), index=CULTIVARS, columns=CULTIVARS
))