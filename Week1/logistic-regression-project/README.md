# Project B: Mine or rock? Sonar echo classifier (logistic regression)

**Question:** An underwater vehicle's sonar picks up an echo. Is it a mine (metal cylinder) or a rock?
A **probability** is more useful than a hard yes/no because the operator decides how cautious to be:
a lower threshold catches more mines but raises more false alarms.

- **Class label:** `label`: M = mine (1), R = rock (0). 111 mines, 97 rocks.
- **Features:** 60 numbers, each the energy returned in one sonar frequency band (0-1).
- **Data:** UCI "Connectionist Bench (Sonar, Mines vs. Rocks)", 208 echoes, in `data/sonar.csv`

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # the UI
python model.py               # prints the evaluation report only
```

## What the app shows

| Tab | What's in it |
|---|---|
| Threshold slider (top) | Changes the cut-off; every chart and metric below updates |
| Threshold explorer | Accuracy, precision, recall, F1, confusion matrix vs baseline, probability strip, precision/recall curve |
| Inspect an echo | The misclassified validation echoes at the current threshold; pick one to compare its 60-band profile with the average mine and rock |
| Model choice & test | Cross-validation table for C, threshold rule, single test run |
| Data & limits | Question, split, limitations |

## Method

- **Stratified split:** 60% train (124) / 20% validation (42) / 20% test (42), seed 42.
- **No leakage:** the scaler sits inside a `Pipeline`, so it's fitted on training rows only.
- **Baseline:** always predict the majority class ("mine").
- **Regularization C** chosen by 5-fold cross-validation **inside the training set** (best C = 0.1). Unregularized
  models overfit badly with 60 features and 124 rows.
- **Threshold** chosen on **validation**: the highest threshold that still catches ≥ 90% of mines → **0.40**.
- **Test set used once,** with C and threshold already fixed.

## Results

| Model | Split | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (always "mine") | Validation | 0.55 | 0.55 | 1.00 | 0.71 |
| Logistic @ 0.50 | Validation | 0.76 | 0.81 | 0.74 | 0.77 |
| Logistic @ 0.40 | Validation | 0.79 | 0.75 | 0.91 | 0.82 |
| **Logistic @ 0.40** | **Test (once)** | **0.81** | **0.77** | **0.91** | **0.83** |
| Baseline (always "mine") | Test (once) | 0.52 | 0.52 | 1.00 | 0.69 |

Test confusion matrix at 0.40: 14 rocks correct, 6 false alarms, **2 missed mines**, 20 mines found.

The baseline has perfect recall only because it never says "rock", which is why recall or accuracy alone can mislead.

**Failure example:** validation echo 127 is a mine, but the model gives it P(mine) = 0.29. Breaking the score
into per-band contributions (weight × scaled value), the biggest push toward "rock" comes from **band 55**, a
high-frequency band where every echo is nearly silent (~0.01). Standardizing makes tiny differences there count
as much as big ones in the strong bands. Bands 7 and 14-16 also push toward "rock". **Possible cause:** noise in
near-silent bands. **How to check:** refit without bands 50-60 and see whether this echo flips and validation
recall changes.

## Limitations

- Only 208 echoes: one echo moves validation/test recall by ~4-5 points.
- Lab data (Gorman & Sejnowski, 1988) from one cylinder type. Real seabeds, other mine shapes and clutter aren't covered.
- One linear boundary in 60-D space; non-linear echo patterns are missed.
- Echoes of the same object at different angles may land in different splits, which may flatter the scores.

## Screenshots

See `screenshots/`.
