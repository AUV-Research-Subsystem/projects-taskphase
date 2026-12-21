from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Data: which penguin species is it?
df = pd.read_csv(Path(__file__).parent / "penguins.csv")
features = ["bill_length_mm", "flipper_length_mm"]
X, y = df[features], df["species"]

# 2. Split 60% train, 20% validation, 20% test
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)


def fit(depth):
    return DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)


# 3. Try every depth and pick the best one on validation
curve = pd.DataFrame(
    {"train": [fit(d).score(X_train, y_train) for d in range(1, 8)],
     "validation": [fit(d).score(X_val, y_val) for d in range(1, 8)]},
    index=pd.Index(range(1, 8), name="depth"))
best = int(curve["validation"].idxmax())  # the smallest depth wins a tie
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

# 4. The screen
st.title("Which penguin species?")
depth = st.slider("Tree depth", 1, 7, best)
model = fit(depth)

bill = st.slider("Bill length (mm)", 32.0, 60.0, 45.0, 0.5)
flipper = st.slider("Flipper length (mm)", 170, 235, 200)
new = pd.DataFrame([[bill, flipper]], columns=features)
st.metric("Prediction", model.predict(new)[0])

st.subheader("Accuracy at each depth")
st.line_chart(curve)
st.table(curve.reset_index())
st.write(f"Baseline validation accuracy: {baseline.score(X_val, y_val):.3f}")
train_acc, val_acc = curve.loc[depth, "train"], curve.loc[depth, "validation"]
if depth < best and val_acc < curve.loc[best, "validation"]:
    st.warning("Underfitting: a deeper tree does better on validation.")
elif depth > best and train_acc > val_acc:
    st.warning("Overfitting: deeper than needed, training is higher than validation.")
else:
    st.success("Good fit for this data.")

st.subheader("Validation results at this depth")
pred = model.predict(X_val)
st.write(f"Macro F1: {f1_score(y_val, pred, average='macro'):.3f}")
names = model.classes_
st.table(pd.DataFrame(confusion_matrix(y_val, pred, labels=names),
                      index=["actual " + n for n in names], columns=["predicted " + n for n in names]))
st.write("Failures")
st.dataframe(X_val.assign(actual=y_val, predicted=pred)[pred != y_val])
with st.expander("See the tree's questions"):
    st.text(export_text(model, feature_names=features))

if st.checkbox("Show final test result"):
    chosen = fit(best)
    st.write(f"Depth {best}, chosen on validation")
    for name, m in [("Decision tree", chosen), ("Baseline", baseline)]:
        p = m.predict(X_test)
        st.write(f"{name}: accuracy {accuracy_score(y_test, p):.3f}, macro F1 {f1_score(y_test, p, average='macro'):.3f}")
    p = chosen.predict(X_test)
    st.dataframe(X_test.assign(actual=y_test, predicted=p)[p != y_test])
