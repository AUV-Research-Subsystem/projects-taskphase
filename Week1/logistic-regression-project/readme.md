# Water Potability Predictor

A Machine Learning application that predicts whether water is potable or non-potable using **Logistic Regression**.

### Features
- Predict water potability using nine water-quality parameters.
- Display predicted class probabilities.
- Adjust classification thresholds interactively.
- Visualize confusion matrix.
- Evaluate using accuracy, precision, recall and F1 score.
- Compare against a baseline model.

### Dataset
Water Potability Dataset from Kaggle (3,276 records).

**Input Features:** pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes and Turbidity.

**Target:** Potability (0 = Not Potable, 1 = Potable).

### Model Performance
- Test Accuracy: 52.24%
- Precision: 41.43%
- Recall: 54.17%
- F1 Score: 46.95%

### Technologies
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit.

### Limitation
This is an educational classification model and cannot certify drinking water safety.