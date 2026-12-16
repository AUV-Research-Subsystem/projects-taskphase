# Phishing Website Detection
### Logistic Regression | Cybersecurity | Week 01

---

## 01. Project Overview

Phishing Website Detection is a binary classification project that uses Logistic Regression to identify potentially fraudulent websites based on URL characteristics.

The project investigates probability-based classification, threshold selection and the relationship between precision and recall.

## 02. Research Objective

- Understand binary classification using Logistic Regression.
- Explore machine learning applications in cybersecurity.
- Investigate predicted probabilities and classification thresholds.
- Compare model performance against a baseline.
- Analyse classification errors.

## 03. Dataset Description

The project uses the PhiUSIIL Phishing URL Dataset.

| Parameter | Description |
|---|---|
| Problem Type | Binary Classification |
| Input | URL Characteristics |
| Target | Website Classification |
| Data Split | Approximately 70:15:15 |
| Output Classes | Phishing / Legitimate |

### Application Input Features

- URL Length
- Domain Length
- Domain IP Address Indicator
- Top-Level Domain Length
- Number of Subdomains
- Number of Digits
- Number of Equals Signs
- Number of Question Marks
- Number of Ampersands
- HTTPS Availability

### Dataset Exploration

![Dataset Overview](screenshots/dataset_overview.png)

## 04. Machine Learning Methodology

1. Dataset exploration and preprocessing
2. Feature and target selection
3. Training, validation and testing split
4. Baseline classifier evaluation
5. Logistic Regression training
6. Classification threshold experimentation
7. Final model evaluation
8. Confusion matrix and error analysis
9. Interactive application development

## 05. Experimental Results

### Baseline and Model Comparison

| Model / Dataset | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Baseline - Validation | 0.5719 | 0.0000 | 0.0000 | 0.0000 |
| Baseline - Testing | 0.5719 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression - Training | 0.9824 | 0.9974 | 0.9614 | 0.9791 |
| Logistic Regression - Validation | 0.9826 | 0.9971 | 0.9621 | 0.9793 |

### Training and Validation Output

![Validation Metrics](screenshots/validation_metrics.png)

## 06. Classification Threshold Analysis

Logistic Regression produces probability estimates before assigning class labels.

Different classification thresholds were evaluated to investigate their effects on accuracy, precision, recall and F1 score.

![Threshold Comparison](screenshots/threshold_comparison.png)

Threshold selection demonstrates the importance of balancing different types of classification errors.

## 07. Final Testing Performance

![Final Test Metrics](screenshots/test_metrics.png)

The final testing results provide an assessment of model performance on held-out data.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Proportion of correctly classified examples |
| Precision | Correct positive predictions among predicted positives |
| Recall | Correctly identified positives among actual positives |
| F1 Score | Harmonic mean of precision and recall |

## 08. Confusion Matrix and Error Analysis

![Confusion Matrix](confusion_matrix.png)

The confusion matrix provides a detailed breakdown of correct classifications and misclassifications.

Incorrect predictions can be examined to identify limitations in the model.

[View Incorrect Predictions](incorrect_predictions.csv)

## 09. Application Demonstration

The interactive desktop application was developed using Tkinter.

It allows users to enter URL characteristics, adjust the classification threshold and view the model's predicted probability and classification.

![Phishing Detection Application](screenshots/app_prediction.png)

The application is intended as an educational demonstration rather than a production cybersecurity tool.

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter

## 11. Execution Instructions

Install the required external libraries:

    python -m pip install pandas numpy scikit-learn matplotlib

Train the model:

    python train.py

Launch the graphical user interface:

    python app.py

Tkinter must be available in the Python environment.

## 12. Limitations

- New phishing techniques may not be represented in the dataset.
- Different combinations of URL characteristics may produce unexpectedly high probabilities.
- The application uses manually entered URL characteristics.
- Application-level predictions require further verification against labelled examples.
- A prediction should not be treated as a guarantee of website safety.

## 13. Conclusion

The project demonstrates the application of Logistic Regression to cybersecurity-related classification problems. It highlights the importance of probability-based predictions, threshold selection and evaluating classification performance beyond accuracy alone.

---

*Week 01 | AUV Research Subsystem | Machine Learning Fundamentals*