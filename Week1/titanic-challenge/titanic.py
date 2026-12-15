import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#loading the datasetttt here

df=pd.read_csv("data/train.csv")


#displaying the first five rows
print("\n First five rows:")
print(df.head())


#dataset dimensions
print("\n Dataset shape: ")
print(df.shape)

#Columnn namez
print("\n Columns: ")
print(df.columns.tolist())

#For missing values
print("\n Missing values:")
print(df.isnull().sum())


#data types
print("\n Data types: ")
print(df.dtypes)

#Class balance
print("\n Survival counts: ")
print(df["Survived"].value_counts())

print("\n Survival percentages: ")
print(df["Survived"].value_counts(normalize=True)*100)

df["Survived"].value_counts().sort_index().plot(kind="bar", color=["red", "green"])

plt.title("Titanic Survival Distribution")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
plt.xticks([0, 1], ["Not Survived", "Survived"], rotation=0)
plt.tight_layout()
plt.savefig("survival_distribution.png")
plt.close()

#adding the features thingy
features=["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

X=df[features]
y=df["Survived"]

print("\n Features: ")
print(X.head())


print("\n Target: ")
print(y.head())

print("Target missing values: ", y.isnull().sum())
print("Unique target values: ", y.unique())
print("Target shape: ", y.shape)
#splitting the dataset
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp= train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test=train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("\n Training size: ", X_train.shape)
print("Validation size: ", X_val.shape)
print("Testing size: ", X_test.shape)


#data preprocessing

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


#separating numerical and categorical features
numerical=["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical=["Sex", "Embarked"]


#creating preprocessing
num_pipeline=Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
\

cat_pipeline=Pipeline([("impute", SimpleImputer(strategy="most_frequent")),("encoder", OneHotEncoder(handle_unknown="ignore"))])



#combining the pipelines
preprocessor=ColumnTransformer([("num", num_pipeline, numerical), ("cat", cat_pipeline, categorical)])
print("\n Preprocessing setup completed.")


#baseline model
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

baseline=DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)
baseline_pred=baseline.predict(X_val)

print("\n Baseline validation accuracy: ")
print(accuracy_score(y_val, baseline_pred))



#logistic regression model
from sklearn.linear_model import LogisticRegression
logistic_model=Pipeline([("preprocessing", preprocessor), ("model", LogisticRegression(max_iter=1000))])

logistic_model.fit(X_train, y_train)

logistic_pred=logistic_model.predict(X_val)

print("\n Logistic regression validation accuracy: ")
print(accuracy_score(y_val, logistic_pred))


#ewww logistic regression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone

probabilities = logistic_model.predict_proba(X_val)[:, 1]

print("\nFirst five survival probabilities:")
print(probabilities[:5])

threshold_results = []

for threshold in [0.3, 0.5, 0.7]:

    predictions = (probabilities >= threshold).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1": f1_score(y_val, predictions, zero_division=0)
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nLOGISTIC REGRESSION THRESHOLD COMPARISON")
print(threshold_df.to_string(index=False))

best_threshold = threshold_df.loc[
    threshold_df["F1"].idxmax(), "Threshold"
]

print("\nBest threshold:", best_threshold)

threshold_df.to_csv("threshold_comparison.csv", index=False)

# Threshold comparison graph

plt.figure(figsize=(8, 5))

for metric in ["Accuracy", "Precision", "Recall", "F1"]:
    plt.plot(
        threshold_df["Threshold"],
        threshold_df[metric],
        marker="o",
        label=metric
    )

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Logistic Regression Threshold Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("threshold_comparison.png")
plt.close()


#decision treeeeee

depths = [1, 3, 5, 10, None]

tree_results = []
tree_models = []

for depth in depths:

    tree_model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    tree_model.fit(X_train, y_train)

    train_pred = tree_model.predict(X_train)
    val_pred = tree_model.predict(X_val)

    tree_models.append(tree_model)

    tree_results.append({
        "Depth": str(depth),
        "Training Accuracy": accuracy_score(y_train, train_pred),
        "Validation Accuracy": accuracy_score(y_val, val_pred),
        "Validation F1": f1_score(y_val, val_pred, zero_division=0)
    })

tree_df = pd.DataFrame(tree_results)

print("\nDECISION TREE DEPTH COMPARISON")
print(tree_df.to_string(index=False))

best_tree_index = tree_df["Validation F1"].idxmax()

best_tree = tree_models[best_tree_index]

best_depth = depths[best_tree_index]

print("\nBest tree depth:", best_depth)

tree_df.to_csv("tree_depth_comparison.csv", index=False)

# Tree depth comparison graph

plt.figure(figsize=(8, 5))

plt.plot(
    tree_df["Depth"],
    tree_df["Training Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    tree_df["Depth"],
    tree_df["Validation Accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Training vs Validation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("tree_depth_comparison.png")
plt.close()


#selecting model using validation

logistic_val_f1 = threshold_df["F1"].max()
tree_val_f1 = tree_df["Validation F1"].max()

if logistic_val_f1 >= tree_val_f1:
    selected_model = "Logistic Regression"
else:
    selected_model = "Decision Tree"

print("\nMODEL SELECTION")
print("Logistic validation F1:", logistic_val_f1)
print("Decision tree validation F1:", tree_val_f1)
print("Selected model:", selected_model)


#final test set eval

baseline_test_pred = baseline.predict(X_test)

logistic_test_prob = logistic_model.predict_proba(X_test)[:, 1]

logistic_test_pred = (
    logistic_test_prob >= best_threshold
).astype(int)

tree_test_pred = best_tree.predict(X_test)

test_results = []

models = {
    "Baseline": baseline_test_pred,
    "Logistic Regression": logistic_test_pred,
    "Decision Tree": tree_test_pred
}

for name, predictions in models.items():

    test_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0)
    })

results_df = pd.DataFrame(test_results)

print("\nFINAL TEST RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv("final_model_comparison.csv", index=False)

# Final model comparison graph

results_df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Titanic Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig("final_model_comparison.png")
plt.close()


#confusi]on matrix

for name, predictions in [
    ("Logistic Regression", logistic_test_pred),
    ("Decision Tree", tree_test_pred)
]:

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("\nConfusion Matrix:", name)
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Survived", "Survived"]
    )

    display.plot(cmap="Blues")

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(filename + "_confusion_matrix.png")
    plt.close()


#error analysis brooo
error_analysis = X_test.copy()

error_analysis["Actual"] = y_test

error_analysis["Logistic Prediction"] = logistic_test_pred

error_analysis["Survival Probability"] = logistic_test_prob

error_analysis["Tree Prediction"] = tree_test_pred

logistic_errors = error_analysis[
    error_analysis["Actual"] !=
    error_analysis["Logistic Prediction"]
]

tree_errors = error_analysis[
    error_analysis["Actual"] !=
    error_analysis["Tree Prediction"]
]

print("\nLOGISTIC REGRESSION INCORRECT PREDICTIONS")
print(logistic_errors.head().to_string())

print("\nTotal logistic errors:", len(logistic_errors))

print("\nDECISION TREE INCORRECT PREDICTIONS")
print(tree_errors.head().to_string())

print("\nTotal decision tree errors:", len(tree_errors))

logistic_errors.to_csv("logistic_incorrect_predictions.csv")

tree_errors.to_csv("tree_incorrect_predictions.csv")

error_analysis.to_csv("test_predictions.csv")



print("\n eh final ig")

print("Best logistic threshold:", best_threshold)
print("Best decision tree depth:", best_depth)
print("Model selected using validation:", selected_model)

print("\nBest model for each test metric:")

comparison = results_df[
    results_df["Model"] != "Baseline"
]

for metric in ["Accuracy", "Precision", "Recall", "F1"]:

    best_row = comparison.loc[
        comparison[metric].idxmax()
    ]

    print(
        metric, ":",
        best_row["Model"],
        round(best_row[metric], 4)
    )

print("\nAll graphs and results have been saved.")

print("\nTITANIC CHALLENGE COMPLETED SUCCESSFULLY!")