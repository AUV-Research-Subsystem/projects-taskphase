# Laptop Price Prediction
### Linear Regression | Machine Learning | Week 01

---

## 01. Project Overview

Laptop Price Prediction is a machine learning project designed to estimate laptop prices based on hardware specifications and product characteristics.

The project explores how different independent variables influence a continuous numerical target through the implementation of Linear Regression.

## 02. Research Objective

- Understand the practical implementation of Linear Regression.
- Identify relationships between laptop specifications and pricing.
- Compare model performance against a baseline.
- Evaluate prediction errors and model generalization.
- Develop an interactive prediction interface.

## 03. Dataset Description

| Parameter | Description |
|---|---|
| Total Samples | 2160 |
| Dataset Columns | 12 |
| Training Samples | 1512 |
| Validation Samples | 324 |
| Testing Samples | 324 |
| Data Split | 70:15:15 |
| Target Variable | Final Price |
| Problem Type | Regression |

### Input Features

- Laptop Status
- Brand and Model
- CPU and GPU
- RAM
- Storage Capacity and Type
- Screen Size
- Touchscreen Availability

### Dataset Exploration

![Dataset Overview](screenshots/dataset_overview.png)

## 04. Machine Learning Methodology

The project follows a structured machine learning workflow:

1. Dataset exploration
2. Missing value identification
3. Feature and target selection
4. Data splitting
5. Numerical and categorical preprocessing
6. Baseline evaluation
7. Linear Regression training
8. Validation and testing
9. Prediction error analysis
10. Graphical user interface development

## 05. Experimental Results

### Baseline Comparison and Model Performance

| Model / Dataset | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Baseline - Validation | 726.64 | 984.43 | -0.0118 |
| Baseline - Testing | 685.62 | 926.60 | -0.0047 |
| Linear Regression - Training | 199.00 | 299.92 | 0.8869 |
| Linear Regression - Validation | 225.02 | 314.40 | 0.8968 |
| Linear Regression - Testing | 231.09 | 338.66 | 0.8658 |

### Evaluation Output

![Evaluation Metrics](screenshots/evaluation_metrics.png)

### Key Observations

- Linear Regression substantially outperformed the baseline.
- Test MAE decreased by approximately 66.3%.
- The model achieved a test R² score of approximately 0.8658.
- The lower MAE and RMSE indicate improved prediction performance.
- Individual predictions may still contain significant errors despite a relatively high R² score.

## 06. Understanding the Evaluation Metrics

| Metric | Purpose |
|---|---|
| MAE | Measures the average absolute prediction error |
| RMSE | Gives greater importance to large prediction errors |
| R² | Evaluates regression performance relative to a mean-prediction reference |
| Residual | Represents the difference between actual and predicted prices |

## 07. Prediction Error Analysis

The residual analysis helps identify laptops whose predicted prices differ significantly from their actual prices.

![Prediction Error Analysis](prediction_errors.png)

The detailed prediction results are available in:

[prediction_results.csv](prediction_results.csv)

## 08. Application Demonstration

An interactive desktop application was developed using Tkinter.

Users can enter laptop specifications and obtain an estimated price using the trained regression model.

![Laptop Price Prediction Application](screenshots/app_prediction.png)

## 09. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter

## 10. Execution Instructions

Install the required external libraries:

    python -m pip install pandas numpy scikit-learn matplotlib

Train the model:

    python train.py

Launch the graphical user interface:

    python app.py

Tkinter must be available in the Python environment.

## 11. Limitations

- Laptop prices may fluctuate with market conditions.
- Discounts and regional pricing differences may not be represented.
- Missing hardware information can affect predictions.
- The model cannot guarantee accurate predictions for every laptop.

## 12. Conclusion

The project demonstrates the application of Linear Regression to a real-world numerical prediction problem. Comparison against the baseline highlights the importance of learning meaningful relationships between input features and the target variable.

---

*Week 01 | AUV Research Subsystem | Machine Learning Fundamentals*