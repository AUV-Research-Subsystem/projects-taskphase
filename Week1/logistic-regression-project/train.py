
# PROJECT B - PHISHING WEBSITE DETECTOR
# Logistic Regression

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pickle

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


# 2. Locate and load dataset

folder = Path(__file__).resolve().parent

df = pd.read_csv(
    folder / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

print("FIRST FIVE ROWS:")
print(df.head())

print("\nDATASET SIZE:")
print(df.shape)


# 3. Select features

features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "NoOfDegitsInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "IsHTTPS"
]


# 4. Clean dataset

df = df.drop_duplicates()

df = df.dropna(
    subset=features + ["label"]
)


# 5. Separate features and target

X = df[features]

y = 1 - df["label"]

print("\nINPUT FEATURES:")
print(features)

print("\nCLASS DISTRIBUTION:")
print(y.value_counts())

print("0 = Legitimate")
print("1 = Phishing")


# 6. Split dataset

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

print("\nDATA SPLIT:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# 7. Train baseline model

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)


# 8. Train logistic regression model

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED")


# 9. Evaluation function

def evaluate(name, actual, predicted):

    print("\n" + name)

    print("Accuracy:", round(
        accuracy_score(actual, predicted), 4
    ))

    print("Precision:", round(
        precision_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("Recall:", round(
        recall_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("F1 Score:", round(
        f1_score(
            actual, predicted, zero_division=0
        ), 4
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        actual, predicted, labels=[0, 1]
    ))


# 10. Evaluate baseline

evaluate(
    "BASELINE - VALIDATION",
    y_val,
    baseline.predict(X_val)
)

evaluate(
    "BASELINE - TESTING",
    y_test,
    baseline.predict(X_test)
)


# 11. Evaluate logistic regression

evaluate(
    "LOGISTIC REGRESSION - TRAINING",
    y_train,
    model.predict(X_train)
)

evaluate(
    "LOGISTIC REGRESSION - VALIDATION",
    y_val,
    model.predict(X_val)
)


# 12. Compare classification thresholds

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [0.3, 0.5, 0.7]

best_threshold = 0.5
best_f1 = -1

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    evaluate(
        "VALIDATION THRESHOLD: " + str(threshold),
        y_val,
        predictions
    )

    score = f1_score(
        y_val, predictions, zero_division=0
    )

    if score > best_f1:

        best_f1 = score

        best_threshold = threshold

print("\nSELECTED THRESHOLD:", best_threshold)


# 13. Final testing

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

evaluate(
    "LOGISTIC REGRESSION - TESTING",
    y_test,
    test_predictions
)


# 14. Generate confusion matrix

cm = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Phishing"]
)

display.plot(cmap="Blues")

plt.title("Phishing Detection Confusion Matrix")

plt.tight_layout()

plt.savefig(folder / "confusion_matrix.png")

plt.close()


# 15. Identify incorrect predictions

results = X_test.copy()

results["Actual"] = y_test

results["Predicted"] = test_predictions

results["Phishing Probability"] = test_probabilities

errors = results[
    results["Actual"] != results["Predicted"]
]

print("\nINCORRECT PREDICTIONS:")

print(errors.head())

print("\nTOTAL INCORRECT PREDICTIONS:", len(errors))

errors.to_csv(
    folder / "incorrect_predictions.csv",
    index=False
)


# 16. Save trained model

with open(folder / "model.pkl", "wb") as file:

    pickle.dump(model, file)


# 17. Save selected threshold

with open(folder / "threshold.txt", "w") as file:

    file.write(str(best_threshold))


print("\nTRAINING COMPLETED SUCCESSFULLY!")

print("Model saved as model.pkl")

print("Confusion matrix saved")

print("Incorrect predictions saved")

print("Selected threshold saved")
