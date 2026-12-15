# Week 1: three small ML projects (Python)

The written answers and Titanic challenge are in `Week1_learning_notebook.ipynb`.

## Run

From this folder:

    pip install -r requirements.txt
    streamlit run linear_app.py
    streamlit run logistic_app.py
    streamlit run tree_app.py

All three split the data 60% train, 20% validation, 20% test with seed 42. Models learn from training rows only, settings are chosen on validation, and the test result is hidden behind a checkbox. The two classification splits keep the same class mix in each part.

## A. Linear regression: how long will the flight be?

**Question.** How many minutes will a flight from New York spend in the air? A number is needed to plan arrival and connections.

**Data.** 2000 flights sampled from nycflights13 (2013). Features: distance in thousands of miles, and westbound (1 if the destination is west of 85 degrees W, derived from airport longitude). Target: air time in minutes. **Baseline:** the average training air time.

| Set | MAE | RMSE | R² |
|---|---|---|---|
| Train | 9.01 | 11.69 | 0.99 |
| Validation | 9.13 | 12.72 | 0.98 |
| Validation baseline | 77.00 | 94.43 | 0.00 |
| Test | 8.77 | 11.49 | 0.99 |
| Test baseline | 76.12 | 97.27 | 0.00 |

Settings: learning rate 0.05, 20 epochs, batch 50. A rate of 0.6 diverges and 0.0001 learns too slowly. With distance only, validation RMSE is 13.03, so the second feature helps only slightly.

**Generalization.** Train, validation and test errors are close, so there is no clear sign of overfitting.

**Failures and limitations.** The worst validation misses are westbound flights that took much longer than predicted (LAX: 390 minutes actual, 329 predicted). Wind and routing are probably involved, but neither is in the data. The same routes appear in training and test, and the model only covers flights from New York in 2013.

## B. Logistic regression: Chinstrap or Adelie?

**Question.** These two penguin species are of similar size. A probability from bill length shows how sure the model is.

**Data.** Palmer penguins (palmerpenguins). Feature: bill length. Classes: Chinstrap (positive) and Adelie. **Baseline:** always Adelie.

| Set (threshold 0.50) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Validation | 0.977 | 1.000 | 0.923 | 0.960 |
| Validation baseline | 0.705 | 0.000 | 0.000 | 0.000 |
| Test | 0.977 | 0.933 | 1.000 | 0.966 |
| Test baseline | 0.682 | 0.000 | 0.000 | 0.000 |

Test confusion matrix: 29 Adelie correct, 1 Adelie called Chinstrap, 14 Chinstrap correct, 0 missed. Lowering the threshold labels more penguins as Chinstrap.

**Failure.** On validation, a Chinstrap with a 43.2 mm bill got a probability of 0.29. **Limitation.** The test set has only 44 birds, so one mistake changes accuracy by about 2 points.

## C. Decision tree: which species?

**Question.** Can two easy measurements name the species during field counts?

**Data.** Palmer penguins. Features: bill length and flipper length. Target: Adelie, Chinstrap or Gentoo. **Baseline:** always the most common species.

| Depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Train | 0.790 | 0.941 | 0.941 | 0.976 | 0.985 | 0.995 | 1.000 |
| Validation | 0.779 | 0.956 | 0.956 | 0.941 | 0.941 | 0.941 | 0.956 |

**Underfit or overfit.** Depth 1 underfits, since one question cannot separate three species. Depth 2 is the simplest tree with the best validation accuracy. Deeper trees keep improving on training but not on validation, which is mild overfitting.

**Test (depth 2).** Accuracy 0.971, macro F1 0.964. Baseline: accuracy 0.449, macro F1 0.207.

**Failure.** At depth 2, a Gentoo (bill 45.1 mm, flipper 207 mm) was predicted as Chinstrap. **Limitation.** The data comes from one region, so the tree may not work elsewhere.
