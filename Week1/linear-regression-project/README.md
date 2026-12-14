# Bike Rental Demand

Estimate daily Capital Bikeshare rentals from average temperature, relative humidity, weather, and whether the date is a working day. A daily total could help an operator think about staffing or bicycle availability. The app uses historical data from 2011–2012 and reports a single system-wide total.

## Run the app

From this folder, using Python 3.11 or later:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Change any control to update the estimate. The app includes the baseline, model scores by split, and a plot of test errors that you can inspect by date.

## Model and evaluation

- The numeric target is `cnt`, the total recorded rentals on a day. The counts for casual and registered riders add up to this target and are left out of the features.
- Split the 731 days chronologically into 438 for training, 146 for validation, and 147 for testing. Fit the weather encoder, regression coefficients, and mean baseline on training data. The experiment uses one fixed feature set and no test-set tuning.
- Compare ordinary least squares with a baseline that always predicts the mean training-day count. MAE averages the absolute size of the errors. RMSE weights large misses more heavily. R² measures how much squared error the model removes relative to predicting the mean of the evaluated split, which can be different from the displayed training-mean baseline.
- Plot actual minus predicted rentals on later test dates. A negative residual means the model predicted too many rentals.
- The model has no calendar trend, event schedule, or service information. Its estimates are specific to the historical system and weather conditions represented in the data.

## Data

`day.csv` is the original daily file from Hadi Fanaee-T's *Bike Sharing* dataset, distributed by the UCI Machine Learning Repository under CC BY 4.0. Daily temperatures are converted to °C using the scale documented in the archive's `Readme.txt`. [Dataset and citation](https://doi.org/10.24432/C5W894) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
