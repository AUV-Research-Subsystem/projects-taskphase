# Laptop Price Predictor

## Project Overview

This project predicts laptop prices based on their hardware specifications and other characteristics using Multiple Linear Regression.

It was developed as part of the Week 1 Machine Learning assignment.

## Input Features

- Laptop condition
- Brand
- Model
- CPU
- RAM
- Storage
- Storage type
- GPU
- Screen size
- Touchscreen availability

The target variable is Final Price.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter
- Pickle

## Machine Learning Methodology

The dataset was cleaned and divided into three subsets:

- Training: 70%
- Validation: 15%
- Testing: 15%

Missing numerical values were handled using median imputation. Missing categorical values were labelled as Unknown. One-hot encoding was used to convert categorical features into numerical representations.

A mean-price baseline model was compared with a Multiple Linear Regression model.

The models were evaluated using MAE, RMSE and R².

## Results

The linear regression model achieved substantially lower prediction errors than the baseline model.

Training and validation performance were compared to investigate generalization.

A residual plot was generated to examine prediction errors.

## User Interface

A graphical user interface was developed using Tkinter. Users can enter laptop specifications and obtain an estimated price using the saved trained model.

The application works offline.

## How to Run

Install the required Python libraries and ensure Tkinter is available.

From the linear-regression-project folder, run:

```bash
python data/train.py
```

To launch the application:

```bash
python data/app.py
```

Ensure model.pkl is available in the data folder before launching the application.

## Limitations

The model depends on historical laptop pricing data and may not accurately represent current market prices.

Linear regression may not capture complex relationships between hardware specifications and prices.

Some combinations of specifications entered by users may not correspond to actual laptop models.

## Learning Outcomes

- Data cleaning and preprocessing
- Feature and target selection
- Training, validation and test splitting
- Multiple Linear Regression
- Baseline comparison
- Regression evaluation metrics
- Residual analysis
- Model serialization
- Graphical user interface development