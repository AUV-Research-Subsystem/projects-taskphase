# Hotel Cancellation Risk

Estimate the chance that a hotel reservation will be canceled or become a no-show. The main control is a threshold slider that shows how many reservations would be flagged for follow-up and how often those flags are correct.

## Run the app

From the repository or workspace root, using Python 3.11 or later:

```powershell
cd .\Week1\logistic-regression-project
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the Local URL printed in PowerShell. The data is bundled with the project, so running the app does not require a dataset download.

## Model and evaluation

- **Inputs:** hotel, booking channel, days booked ahead, booked nights, and whether the guest is returning. The target is the source's `is_canceled` flag, which also includes no-shows.
- **Split:** bookings scheduled to arrive before January 2017 form the training set, January–April 2017 form validation, and May–August 2017 form the test set. Arrival date defines the splits and is excluded from the model inputs. Reservation status, status date, assigned room, and booking changes are deliberately omitted because they can reveal information unavailable at booking time.
- **Comparison:** logistic regression with training-only scaling and category encoding versus a baseline that always predicts the most common training class, kept booking.
- **Threshold:** explore the precision–recall trade-off on validation. The fixed test threshold maximizes validation F1 across cutoffs from 5% to 95% in steps of five percentage points, with ties going to the higher threshold.
- **Results:** open the held-out results section for test metrics, both confusion matrices, and examples of errors. These probabilities are derived from historical records at two hotels, with no evidence of calibration at a new hotel. Scheduled arrival groups provide a historical holdout. The source is a snapshot near arrival, so the experiment does not simulate a live booking system.

## Data

`bookings.csv.gz` is a compressed subset of the columns in the [TidyTuesday combined CSV](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11). It retains all 119,390 observations, assembles the scheduled arrival date, and sums weekday and weekend nights into a single stay length. Source: Nuno António, Ana de Almeida, and Luís Nunes, *Hotel Booking Demand Datasets*, Data in Brief 22 (2019), 41–49. [Original article and data](https://doi.org/10.1016/j.dib.2018.11.126) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
