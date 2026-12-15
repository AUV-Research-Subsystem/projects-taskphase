# Machine Failure Predictor

A Machine Learning application that predicts potential industrial machine failures using a **Decision Tree Classifier**.

### Features
- Predict machine failure using sensor measurements.
- Adjust maximum tree depth interactively.
- Visualize decision tree structure.
- Compare training and validation performance.
- Analyze underfitting and overfitting.
- Evaluate using accuracy, precision, recall and F1 score.
- Display confusion matrix and incorrect predictions.

### Dataset
AI4I 2020 Predictive Maintenance Dataset from UCI (10,000 records).

**Input Features:** Air Temperature, Process Temperature, Rotational Speed, Torque and Tool Wear.

**Target:** Machine Failure (0 = No Failure, 1 = Failure).

### Model Performance
- Test Accuracy: 96.47%
- Precision: 48%
- Recall: 47.06%
- F1 Score: 47.52%
- Selected Tree Depth: 15

### Technologies
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit.

### Limitation
The dataset is imbalanced, and the model may miss actual machine failures. It is an educational demonstration, not a certified industrial safety system.