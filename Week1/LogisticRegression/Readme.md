# Banknote Classification

An app that uses logistic regression to classify banknotes from numeric measurements extracted from their images. It evaluates the model against a simple baseline and lets you enter measurements for an individual prediction.

## Files

- app.py
- banknote.csv

## Requirements

- Python
- pandas
- Matplotlib
- scikit-learn
- Streamlit

Install the packages with:


python -m pip install pandas matplotlib scikit-learn streamlit


## How it works

1. The app loads `banknote.csv` and displays a preview of its first 20 rows.
2. It uses `variance`, `skewness`, `curtosis`, and `entropy` as model features, with `class` as the target.
3. The dataset is split into training, validation, and test sets (70%, 15%, and 15%). The split is stratified by class and uses a fixed random seed for repeatability.
4. A `DummyClassifier` that always predicts the most frequent training class provides a baseline.
5. A logistic regression model is trained after standardizing the feature values.
6. The app reports baseline and model accuracy on the validation and test sets, and shows a confusion matrix for test predictions.
7. The **Try a prediction** section accepts the four numeric measurements and displays the predicted class and the model's probability for Class 1.

The app expects measurements as numbers; it does not accept or process a banknote image.

## Recorded values

Using a fixed random seed and the 70%/15%/15% split:

Baseline model

Validation accuracy = 0.550 
Test accuracy =0.547 
Test precision = 0.000 
Test recall= 0.000 

Logistic regression model

Validation accuracy = 0.985 
Test accuracy = 0.990 
Test precision = 0.979 
Test recall = 1.000 
