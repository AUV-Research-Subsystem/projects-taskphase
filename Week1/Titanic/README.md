# Titanic Survival Prediction

A Streamlit app that trains a logistic regression model to predict Titanic passenger survival. It reports ROC AUC and precision on a train/validation split, then trains on all labelled training data and creates predictions for the test data.

## Files

- Titanic_submission.py
- train.csv
- test.csv
- submission.csv 

Features used by the app: Age, Fare, SibSp, Parch, Sex, Pclass, and Embarked. Name is also needed when title extraction is enabled.

## Requirements

- Python
- pandas
- scikit-learn
- Streamlit

## App controls

The sidebar lets you:

- Enable or disable extracting a passenger's title from Name.
- Enable or disable the FamilySize feature, calculated as SibSp + Parch + 1.
- Set the validation split size.
- Set logistic regression's regularization strength (`C`).

## How it works

1. The labelled data is divided into training and validation sets. Both sets keep a similar proportion of passengers who survived and did not survive.

2. Missing numerical values are filled with the median, and the numerical features are standardized.

3. Missing categorical values are filled with the most common value. The categories are then converted into numbers using one-hot encoding.

4. A logistic regression model is trained on the training set. The app shows its ROC AUC and precision scores for both the training and validation sets.

5. The model is then trained again using all the labelled data and predicts survival for the passengers in `test.csv`.

The app shows the first ten predictions and provides a **Download submission.csv** button. The downloaded file contains only the `PassengerId` and `Survived` columns, without an extra row index.
