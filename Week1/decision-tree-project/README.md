# Can my flight make up time?

Once a flight leaves, estimate how early or late it will arrive. Enter a New York origin airport, a destination, the scheduled departure hour, and the observed departure delay. The decision tree groups flights into leaves and uses the average arrival delay of the training flights in that leaf. Compare it with a carry-over baseline that predicts the arrival delay will equal the observed departure delay.

## Run the app

From the repository root, run these commands in PowerShell with Python 3.11 or later.

```powershell
Set-Location -LiteralPath '.\Week1\decision-tree-project'
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Keep PowerShell open and use the Local URL it prints. The first load trains the trees using the bundled data.

## Explore the model

- Change the maximum depth and read the first few splits for your flight. Watch how the estimate and the number of training flights in its leaf change.
- The depth chart compares training MAE, validation MAE, and the carry-over baseline's validation MAE. MAE and RMSE are measured in minutes. RMSE weights larger errors more heavily.
- Expand the held-out results to see MAE, RMSE, and the largest test miss. The test comparison stays fixed when you move the slider.

## Evaluation and data

The target is signed arrival delay in minutes. Negative means early and positive means late. We take a fixed random sample of 40,000 flights from January–August 2013 for training to keep startup time manageable. All September–October flights with usable delay records form validation, and all usable November–December flights form test. We fit the airport encoder on the training sample and select maximum depth by the lowest validation MAE across depths 1–20. We leave out actual arrival time and time spent in flight, which are unavailable at departure. The date defines the split. Carrier and flight number identify examples and are excluded from the model.

The bundled `flights.csv.gz` contains 327,346 rows from Hadley Wickham's `nycflights13` data package (CC0), based on Bureau of Transportation Statistics records. It retains only the columns used for this project and omits 9,430 rows without a recorded departure or arrival delay. The evaluation covers recorded arrivals from NYC in 2013. It lacks weather and operational updates and excludes flights without usable delay measurements. [Data dictionary](https://nycflights13.tidyverse.org/reference/flights.html) · [Package and license](https://cran.r-project.org/package=nycflights13) · [Source CSV](https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv)
