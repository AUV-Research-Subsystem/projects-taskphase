# Phishing Detection using Logistic Regression

## Project Overview
This project uses logistic regression to predict whether a website is phishing or legitimate based on its URL characteristics.

## Objective
To understand binary classification, predicted probabilities, classification thresholds and their effects on model performance.

## Methodology
- Dataset exploration and preprocessing
- Training, validation and testing split
- Baseline comparison
- Logistic regression model training
- Classification threshold analysis
- Model evaluation and error analysis

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## How to Run

Train the model:
```bash
python train.py
```

Launch the user interface:
```bash
python app.py
```

## Limitations
The model may not identify newer phishing techniques that are not represented in the training dataset. Its predictions should not be treated as a guarantee of website safety.
