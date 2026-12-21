"""Titanic: who survived? Classification with logistic regression and a decision tree.

Run from any folder:  python titanic.py
Reads train.csv (Kaggle Titanic training file) next to this script, prints all results,
and saves the plots as PNG files in a "plots" folder.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

folder = Path(__file__).parent
plots = folder / "plots"
plots.mkdir(exist_ok=True)
pd.set_option("display.width", 120)

# 1. Question, target and features
df = pd.read_csv(folder / "train.csv")
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X, y = df[features], df["Survived"]
print("Rows:", len(df), "\nMissing values:\n", X.isna().sum(), "\n")

# 2. Split first: 60% train, 20% validation, 20% test (same survivor share in each)
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
print("Train / validation / test:", len(X_train), len(X_val), len(X_test), "\n")


def scores(actual, predicted):
    return {"accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "F1": f1_score(actual, predicted, zero_division=0)}


# 3. Class balance and baseline (always predict "did not survive")
print("Class balance in training data:\n", y_train.value_counts(normalize=True).round(3), "\n")
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline on validation:", {k: round(v, 3) for k, v in scores(y_val, baseline.predict(X_val)).items()}, "\n")


# 4. Preprocessing, learned from training rows only
def prepare():
    numbers = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("words", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore")), ["Sex", "Embarked"])])


# 5. Logistic regression: probabilities, then compare thresholds on validation
logistic = make_pipeline(prepare(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
val_probability = logistic.predict_proba(X_val)[:, 1]
plt.hist(val_probability[y_val == 0], bins=15, alpha=0.6, label="did not survive")
plt.hist(val_probability[y_val == 1], bins=15, alpha=0.6, label="survived")
plt.xlabel("predicted probability of survival"); plt.ylabel("passengers"); plt.legend()
plt.savefig(plots / "probabilities.png", dpi=120); plt.close()

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
table = pd.DataFrame({t: scores(y_val, (val_probability >= t).astype(int)) for t in thresholds}).T
table.index.name = "threshold"
best_threshold = table["F1"].idxmax()
print("Logistic regression on validation, by threshold:\n", table.round(3))
print("Chosen threshold (highest validation F1):", best_threshold, "\n")


# 6. Decision tree: compare depths, training vs validation
def make_tree(depth):
    return make_pipeline(prepare(), DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)


rows = []
for depth in range(1, 11):
    m = make_tree(depth)
    rows.append({"depth": depth,
                 "train accuracy": accuracy_score(y_train, m.predict(X_train)),
                 "validation accuracy": accuracy_score(y_val, m.predict(X_val)),
                 "train F1": f1_score(y_train, m.predict(X_train)),
                 "validation F1": f1_score(y_val, m.predict(X_val))})
depths = pd.DataFrame(rows).set_index("depth")
best_depth = int(depths["validation F1"].idxmax())
print("Decision tree by depth:\n", depths.round(3))
print("Chosen depth (highest validation F1):", best_depth, "\n")
depths.plot(y=["train F1", "validation F1"], marker="o"); plt.ylabel("F1")
plt.savefig(plots / "tree_depth.png", dpi=120); plt.close()
tree = make_tree(best_depth)


# 7. Both models on validation, then select
def matrices(actual, predictions, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, predicted) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay(confusion_matrix(actual, predicted),
                               display_labels=["died", "survived"]).plot(ax=ax, colorbar=False)
        ax.set_title(name)
    plt.tight_layout(); plt.savefig(plots / filename, dpi=120); plt.close()


val_predictions = {"logistic regression": (val_probability >= best_threshold).astype(int),
                   "decision tree": tree.predict(X_val)}
matrices(y_val, val_predictions, "confusion_validation.png")
validation = pd.DataFrame({n: scores(y_val, p) for n, p in val_predictions.items()}).T
print("Validation:\n", validation.round(3))
selected = validation["F1"].idxmax()
print("Selected model:", selected, "\n")

# 8. Test set: used once, with all settings frozen
test_predictions = {"logistic regression": (logistic.predict_proba(X_test)[:, 1] >= best_threshold).astype(int),
                    "decision tree": tree.predict(X_test)}
matrices(y_test, test_predictions, "confusion_test.png")
test = pd.DataFrame({n: scores(y_test, p) for n, p in test_predictions.items()}).T
test.loc["baseline"] = scores(y_test, baseline.predict(X_test))
print("Test:\n", test.round(3))
for name, predicted in test_predictions.items():
    print(name, "confusion matrix [[TN, FP], [FN, TP]]:", confusion_matrix(y_test, predicted).tolist())

# 9. Errors of the selected model, and where the two models disagree
right = {n: p == y_test.values for n, p in test_predictions.items()}
a, b = right["logistic regression"], right["decision tree"]
print("\nBoth right:", (a & b).sum(), "| only logistic right:", (a & ~b).sum(),
      "| only tree right:", (~a & b).sum(), "| both wrong:", (~a & ~b).sum())
errors = X_test.assign(actual=y_test, predicted=test_predictions[selected])
errors = errors[errors["actual"] != errors["predicted"]]
print("\nErrors of the selected model:", len(errors), "of", len(X_test))
print(errors.groupby(["Sex", "Pclass", "actual"]).size())
print(errors.head(10))
