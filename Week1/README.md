# Week 01 — Machine Learning Fundamentals
### AUV Research Subsystem

---

## Overview

This week's assignment focuses on the practical implementation, evaluation and comparative analysis of fundamental machine learning algorithms.

Three individual projects were developed to explore regression, binary classification and multiclass classification, followed by a shared Titanic challenge to compare model performance under consistent experimental conditions.

## Project Portfolio

| Project | Algorithm | Problem Type |
|---|---|---|
| [Laptop Price Prediction](linear-regression-project/README.md) | Linear Regression | Regression |
| [Phishing Website Detection](logistic-regression-project/README.md) | Logistic Regression | Binary Classification |
| [Robot Movement Prediction](decision-tree-project/README.md) | Decision Tree | Multiclass Classification |
| [Titanic Survival Prediction](titanic-challenge/) | Logistic Regression and Decision Tree | Comparative Classification |

---

## 01. Laptop Price Prediction

### Linear Regression

The project estimates laptop prices based on hardware specifications and product characteristics.

### Final Test Performance

| Evaluation Metric | Baseline | Linear Regression |
|---|---:|---:|
| MAE | 685.62 | 231.09 |
| RMSE | 926.60 | 338.66 |
| R² Score | -0.0047 | 0.8658 |

The model achieved an approximately 66.3% reduction in test MAE compared to the baseline.

### Application Demonstration

![Laptop Price Prediction](linear-regression-project/screenshots/app_prediction.png)

### Prediction Error Analysis

![Prediction Errors](linear-regression-project/prediction_errors.png)

[View Complete Project Documentation](linear-regression-project/README.md)

---

## 02. Phishing Website Detection

### Logistic Regression

The project explores probability-based classification of websites using URL characteristics, with particular emphasis on classification thresholds and the precision-recall trade-off.

### Validation Performance

| Evaluation Metric | Baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 57.19% | 98.26% |
| Precision | 0.0000 | 0.9971 |
| Recall | 0.0000 | 0.9621 |
| F1 Score | 0.0000 | 0.9793 |

### Application Demonstration

![Phishing Detection Application](logistic-regression-project/screenshots/app_prediction.png)

### Confusion Matrix

![Confusion Matrix](logistic-regression-project/confusion_matrix.png)

Detailed threshold comparisons, final testing results and application screenshots are available in the individual project documentation.

[View Complete Project Documentation](logistic-regression-project/README.md)

---

## 03. Robot Movement Prediction

### Decision Tree

The project investigates sensor-based movement classification and the effects of tree depth on model performance.

Four sensor measurements are used to predict the appropriate robot movement direction.

### Final Test Performance

| Evaluation Metric | Baseline | Decision Tree |
|---|---:|---:|
| Accuracy | 40.81% | 100% |
| Precision | 0.1020 | 1.0000 |
| Recall | 0.2500 | 1.0000 |
| F1 Score | 0.1449 | 1.0000 |

Although the model achieved perfect scores on the evaluated dataset, further investigation using independently collected sensor data is necessary to establish real-world generalization.

### Application Demonstration

![Robot Movement Prediction](decision-tree-project/screenshots/app_prediction.png)

### Decision Tree Visualization

![Decision Tree Structure](decision-tree-project/decision_tree.png)

[View Complete Project Documentation](decision-tree-project/README.md)

---

## 04. Shared Titanic Challenge

### Comparative Model Analysis

The Titanic challenge compares Logistic Regression and Decision Tree classifiers using the same dataset, input features and data splits.

### Final Test Results

| Evaluation Metric | Baseline | Logistic Regression | Decision Tree |
|---|---:|---:|---:|
| Accuracy | 61.94% | 73.88% | 73.88% |
| Precision | 0.00% | 65.38% | 66.67% |
| Recall | 0.00% | 66.67% | 62.75% |
| F1 Score | 0.0000 | 0.6602 | 0.6465 |

### Model Comparison

![Final Model Comparison](titanic-challenge/final_model_comparison.png)

### Classification Threshold Analysis

![Threshold Comparison](titanic-challenge/threshold_comparison.png)

### Decision Tree Depth Analysis

![Tree Depth Comparison](titanic-challenge/tree_depth_comparison.png)

### Key Observations

- Both trained models outperformed the baseline.
- Both models achieved identical test accuracy.
- Logistic Regression achieved higher recall and F1.
- Decision Tree achieved slightly higher precision.
- Increasing tree depth did not necessarily improve generalization.
- Accuracy alone is insufficient for determining model suitability.

---

## 05. Learning Notebook

The learning notebook contains the complete Titanic experiment, executed Python code, visualizations, comparison tables and written reflections.

### Notebook Contents

- Exploratory data analysis
- Feature and target selection
- Data preprocessing
- Baseline evaluation
- Model training and validation
- Classification threshold analysis
- Decision Tree depth experimentation
- Confusion matrices
- Comparative model evaluation
- Error analysis
- All 13 reflection questions
- Proposed AUV-related research

[View Week 01 Learning Notebook](Week1_learning_notebook.ipynb)

---

## 06. User Interface and Accessibility

All three individual projects use Tkinter for their interactive graphical user interfaces.

Tkinter was selected for convenient offline development under limited internet availability.

To facilitate evaluation without requiring local execution, the individual project READMEs include:

- Application screenshots
- Example predictions
- Dataset exploration
- Training, validation and testing metrics
- Baseline comparisons
- Experimental graphs
- Confusion matrices where applicable
- Execution instructions
- Observations and limitations

---

## 07. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

---

## 08. Key Learning Outcomes

- Understanding regression and classification
- Feature selection and preprocessing
- Baseline model comparison
- Evaluation using MAE, RMSE and R²
- Evaluation using accuracy, precision, recall and F1
- Classification threshold selection
- Model complexity and tree depth
- Underfitting and overfitting
- Data leakage prevention
- Model generalization
- Comparative experimental analysis
- Interactive application development

---

## 09. Future Research Direction

### Machine Learning and SONAR-Based Distance Estimation

A proposed direction for future AUV research is investigating whether machine learning can improve SONAR-based underwater distance estimation under varying environmental conditions.

The research would consider water temperature, salinity, pressure, echo return time and actual measured distances.

MAE, RMSE and R² could be used to evaluate the accuracy and reliability of the estimated distances.

---

## Conclusion

The Week 01 assignment provided practical exposure to the implementation and evaluation of fundamental machine learning algorithms.

The experiments highlighted the importance of selecting appropriate evaluation metrics, comparing models against baselines, investigating prediction errors and understanding the limitations of trained models.

These concepts provide a foundation for exploring machine learning applications in autonomous underwater systems.

---

*Week 01 | AUV Research Subsystem | Machine Learning Fundamentals*
