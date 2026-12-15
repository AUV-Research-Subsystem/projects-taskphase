# Diabetes Progression Predictor (Linear Regression)

## The question
Given a patient's measurements at baseline, how much will their diabetes progress over the next year? This project predicts a number, so it is a regression problem. It is a learning exercise and not a medical tool.

## Data
- scikit-learn's built-in diabetes dataset: 442 patients, 10 numeric features (age, sex, BMI, average blood pressure, and six blood serum measurements)
- Target: a quantitative measure of disease progression one year after baseline (range 25 to 346, mean about 152)
- No download needed: `load_diabetes(as_frame=True)`

## Method
- Split: 60% train, 20% validation, 20% test (random_state=42). The test set is reserved for the final check.
- Preprocessing (StandardScaler) is fit on training data only.
- Baseline: always predict the training average.
- Model: StandardScaler + LinearRegression.

## Results (validation set)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (predict average) | 64.1 | 75.6 | -0.044 |
| Linear regression | 42.9 | 51.2 | 0.522 |

Training performance was almost the same (MAE 43.8, RMSE 54.6, R² 0.520), so the model is not overfitting.

What the metrics mean:
- MAE: on average, predictions are about 43 units off. That's roughly 28% of the average progression value.
- RMSE is larger than MAE, which means some predictions are much further off than others.
- R² of 0.52: the model explains about half of the variation in progression.
- The baseline's negative R² just means it does worse than the validation data's own average. It's a reference point, not a model to beat.

## Final test results 

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline | 63.5 | 72.9 | -0.003 |
| Linear regression | 42.9 | 54.2 | 0.446 |

The linear model still clearly beats the baseline on unseen data. Its test R² (0.45) is a bit lower than its validation R² (0.52), so the validation score was slightly optimistic. With only 89 test patients, that gap is within the range of normal variation.

## Residual analysis
- **Residuals vs. predictions:** the errors are scattered around zero with no obvious curve. The linear model isn't missing a simple pattern in its errors.
- **Predicted vs. actual:** the predictions follow the upward trend but are flatter than a perfect fit. The model underestimates patients with very high progression and overestimates patients with very low progression.

## Failure examples
The five largest errors on validation data:

| Actual | Predicted | Error (actual − predicted) |
|---|---|---|
| 311 | 174 | +137 |
| 201 | 86 | +115 |
| 283 | 172 | +111 |
| 230 | 129 | +101 |
| 128 | 223 | −95 |

Four of the five are high-progression patients the model underestimated.

**Possible cause:** a straight-line model pulls predictions toward the middle of the range, so it can't reach the extremes. **How to check:** the predicted-vs-actual plot shows this compression. A test would be to add polynomial features and see whether the errors at the high end shrink.

## Limitations
- The dataset is small (442 patients) and from a specific study, so results may not generalize.
- A linear model assumes each feature's effect is a straight line and that features act independently.
- The model is a learning exercise. It should not be used to make medical decisions.

## How to run
Open `Week1_learning_notebook.ipynb` and run the linear regression cells. The dataset loads from scikit-learn, so no extra files are needed.