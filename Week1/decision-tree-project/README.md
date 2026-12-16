# Robot Movement Prediction
### Decision Tree | Autonomous Robotics | Week 01

---

## 01. Project Overview

Robot Movement Prediction is a multiclass classification project that uses a Decision Tree classifier to predict robot movement directions based on environmental sensor measurements.

The project explores sensor-based decision-making, model complexity and the relationship between tree depth and classification performance.

## 02. Research Objective

- Understand the working principles of Decision Trees.
- Explore machine learning applications in autonomous robotics.
- Investigate the relationship between sensor readings and movement directions.
- Compare model performance across different tree depths.
- Evaluate model generalization and classification errors.

## 03. Dataset Description

| Parameter | Description |
|---|---|
| Original Dataset Size | 5456 samples |
| Cleaned Dataset Size | 5406 samples |
| Training Samples | 3784 |
| Validation Samples | 811 |
| Testing Samples | 811 |
| Number of Input Features | 4 |
| Target Variable | Movement |
| Problem Type | Multiclass Classification |

### Input Features

| Sensor | Description |
|---|---|
| Front | Forward sensor measurement |
| Left | Left-side sensor measurement |
| Right | Right-side sensor measurement |
| Back | Rear sensor measurement |

### Movement Class Distribution

| Movement Direction | Number of Samples |
|---|---:|
| Move Forward | 2202 |
| Sharp Right Turn | 2083 |
| Slight Right Turn | 793 |
| Slight Left Turn | 328 |

### Dataset Exploration

![Dataset Overview](screenshots/dataset_overview.png)

## 04. Machine Learning Methodology

1. Dataset exploration
2. Data cleaning
3. Feature and target selection
4. Training, validation and testing split
5. Baseline classifier evaluation
6. Decision Tree training
7. Tree depth experimentation
8. Model selection using validation performance
9. Final testing and error analysis
10. Interactive application development

## 05. Baseline Evaluation

| Dataset | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Validation | 0.4069 | 0.1017 | 0.2500 | 0.1446 |
| Testing | 0.4081 | 0.1020 | 0.2500 | 0.1449 |

![Baseline Metrics](screenshots/baseline_metrics.png)

## 06. Tree Depth Experimentation

Decision Trees with maximum depths ranging from 1 to 20 were evaluated.

The objective was to investigate how increasing model complexity influences training and validation performance.

![Tree Depth Comparison](screenshots/depth_comparison.png)

### Depth Performance Visualization

![Depth Performance](depth_performance.png)

The complete experimental results are available in:

[depth_results.csv](depth_results.csv)

## 07. Final Model Evaluation

| Evaluation Metric | Training | Validation | Testing |
|---|---:|---:|---:|
| Accuracy | 1.0000 | 1.0000 | 1.0000 |
| Precision | 1.0000 | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 | 1.0000 |
| F1 Score | 1.0000 | 1.0000 | 1.0000 |

### Experimental Output

![Evaluation Metrics](screenshots/evaluation_metrics.png)

### Key Observations

- The trained Decision Tree substantially outperformed the baseline.
- The model achieved perfect classification scores on the evaluated data splits.
- No incorrect test predictions were reported.
- The unusually high performance warrants further investigation.
- Perfect dataset performance does not guarantee perfect real-world performance.

Further evaluation using independently collected sensor data would help establish the model's generalization capabilities.

## 08. Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

The confusion matrix illustrates classification performance across the four robot movement categories.

## 09. Decision Tree Visualization

![Decision Tree Structure](decision_tree.png)

The visualization provides insight into the decision-making process of the trained classifier.

## 10. Application Demonstration

An interactive desktop application was developed using Tkinter.

Users can enter four sensor measurements and obtain a predicted movement direction.

### Prediction Example 01

![Robot Movement Prediction](screenshots/app_prediction.png)

### Prediction Example 02

![Alternative Movement Prediction](screenshots/app_prediction_2.png)

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter

## 12. Execution Instructions

Install the required external libraries:

    python -m pip install pandas numpy scikit-learn matplotlib

Train the model:

    python train.py

Launch the graphical user interface:

    python app.py

Tkinter must be available in the Python environment.

## 13. Relevance to AUV Research

Sensor-based movement prediction is relevant to autonomous underwater vehicles, where environmental measurements can support navigation and obstacle avoidance.

This project provides an introductory understanding of how machine learning can contribute to autonomous robotic decision-making.

## 14. Limitations

- Sensor measurements may vary across real-world environments.
- The dataset may contain highly distinguishable or similar patterns.
- Potential data leakage and duplicate records should be investigated.
- The model has not been validated on independently collected underwater sensor data.

## 15. Conclusion

The project demonstrates how Decision Trees can learn movement classification rules from sensor measurements. It also highlights the importance of investigating model complexity, unusually high evaluation scores and generalization beyond the available dataset.

---

*Week 01 | AUV Research Subsystem | Machine Learning Fundamentals*