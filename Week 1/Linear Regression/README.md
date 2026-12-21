# Linear regression: how long will the flight be?

**Question.** How many minutes will a flight from New York spend in the air? A number is needed to plan arrival and connections, so the target is numeric and linear regression fits.

**Data.** 2000 flights sampled from nycflights13 (flights from New York airports in 2013), in `flights.csv`.
- Features: `distance` (in thousands of miles) and `westbound` (1 if the destination is west of 85 degrees W, derived from airport longitude).
- Target: `air_time` in minutes.

**Split.** 60% train, 20% validation, 20% test, shuffled with seed 42. The model learns from training rows only.

**Baseline.** Always predict the average training air time.

**Model.** Linear regression trained with mini-batch gradient descent. The app lets you change the features, learning rate, epochs and batch size, and shows the loss curve.

## Results

| Set | MAE | RMSE | R² |
|---|---|---|---|
| Train | 9.01 | 11.69 | 0.99 |
| Validation | 9.13 | 12.72 | 0.98 |
| Validation baseline | 77.00 | 94.43 | 0.00 |
| Test | 8.77 | 11.49 | 0.99 |
| Test baseline | 76.12 | 97.27 | 0.00 |

Settings: learning rate 0.05, 20 epochs, batch 50. A rate of 0.6 diverges and 0.0001 learns too slowly. With distance only, validation RMSE is 13.03, so the second feature helps only slightly.

**Generalization.** Training, validation and test errors are close, so there is no clear sign of overfitting.

**Failure.** The worst validation misses are westbound flights that took longer than predicted (LAX: 390 minutes actual, 329 predicted). Wind and routing are probably involved, but neither is in the data.

**Limitations.** Only New York departures in 2013. The same routes appear in training and test. This is not a delay predictor.

## Run

    pip install -r requirements.txt
    streamlit run linear_app.py
