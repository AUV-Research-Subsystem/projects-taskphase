# Project A: Fuel efficiency predictor (linear regression)

**Question:** Given a car's specs, how many miles per gallon (mpg) will it get?
Predicting a number is useful because running cost and range are compared on a continuous scale, not in buckets.

- **Target:** `mpg` (numeric)
- **Features:** cylinders, displacement, horsepower, weight, acceleration, model year, origin
- **Data:** Auto MPG (UCI ML Repository), 398 cars from 1970-1982, in `data/auto_mpg.csv`

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # the UI
python model.py               # prints the evaluation report only
```

## What the app shows

| Tab | What's in it |
|---|---|
| Predict | Sliders for each spec, the predicted mpg, and the learned weights |
| Baseline vs model | Train vs validation metrics for the baseline and two linear models, then a single test run |
| Where it goes wrong | Predicted-vs-actual plot, residual plot, and the biggest misses |
| Data & limits | Question, split, leakage handling, limitations |

## Method

- **Split first:** 60% train (238) / 20% validation (80) / 20% test (80), seed 42.
- **No leakage:** median imputation (6 cars lack horsepower), scaling and one-hot encoding sit inside a
  scikit-learn `Pipeline`, so they're fitted on training rows only.
- **Baseline:** always predict the training mean mpg.
- **Model choice on validation:** "weight only" vs "all specs" linear regression, picked by validation RMSE.
- **Test set used once,** after the choice was fixed.

## Results

| Model | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (mean) | Validation | 7.23 | 8.73 | -0.03 |
| Linear - weight only | Validation | 3.56 | 4.90 | 0.68 |
| Linear - all specs | Train | 2.50 | 3.19 | 0.83 |
| Linear - all specs | Validation | 2.94 | 3.91 | 0.79 |
| **Linear - all specs** | **Test (once)** | **2.33** | **2.91** | **0.84** |
| Baseline (mean) | Test (once) | 5.94 | 7.33 | 0.00 |

**Generalization:** train RMSE is 3.19 and validation RMSE is 3.91. The gap is small, so the model isn't memorizing.
Most of the remaining error is bias: the residual plot shows it under-predicts very efficient cars and
over-predicts mid-range ones, the signature of a curved relationship fitted with a straight line.

**Failure example:** *vw dasher (diesel)*: actual 43.4 mpg, predicted 32.5. Fuel type isn't a feature, so
the model can't know it's a diesel.

## Limitations

- Only 1970s-early-80s cars, mostly American. Not valid for modern cars, hybrids or EVs.
- No fuel type, transmission or aerodynamics.
- Linear form can't capture the curve between weight and mpg.
- 80 cars per evaluation split, so metrics shift by a few tenths with another random seed.

## Screenshots

See `screenshots/`.
