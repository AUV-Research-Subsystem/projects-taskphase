# Robot Movement Prediction using Decision Tree

## Project Overview
This project uses a decision tree classifier to predict robot movement directions based on four sensor measurements.

## Objective
To understand decision-making in machine learning and investigate how tree depth and model complexity affect prediction performance.

## Methodology
- Dataset exploration and preprocessing
- Feature and target selection
- Training, validation and testing split
- Baseline comparison
- Decision tree model training
- Comparison of different tree depths
- Model evaluation

## Evaluation Metrics
- Accuracy
- F1 Score
- Training and validation performance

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
Sensor readings may vary under different environmental conditions. High accuracy on the available dataset does not guarantee equally accurate predictions in real-world environments.
