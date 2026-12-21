# Logistic regression: Chinstrap or Adelie?

**Question.** These two penguin species are of similar size. A probability from bill length shows how sure the model is, and a threshold turns it into a decision.

**Data.** Palmer penguins (`penguins.csv`, 342 rows after removing rows with missing measurements).
- Feature: bill length (mm).
- Class label: Chinstrap (1, the positive class) or Adelie (0).

**Split.** 60% train, 20% validation, 20% test, seed 42, stratified so each part has the same class mix. The feature is scaled using training rows only.

**Baseline.** Always predict Adelie.

**App.** Move the threshold slider and the bill-length slider to see the probability, the prediction and the validation scores change.

## Results (threshold 0.50)

| Set | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Validation | 0.977 | 1.000 | 0.923 | 0.960 |
| Validation baseline | 0.705 | 0.000 | 0.000 | 0.000 |
| Test | 0.977 | 0.933 | 1.000 | 0.966 |
| Test baseline | 0.682 | 0.000 | 0.000 | 0.000 |

Test confusion matrix: 29 Adelie correct, 1 Adelie called Chinstrap, 14 Chinstrap correct, 0 missed. Lowering the threshold labels more penguins as Chinstrap (higher recall, lower precision).

**Failure.** On validation, a Chinstrap with a 43.2 mm bill got a probability of 0.29. It is a female, and female Chinstraps have shorter bills (about 46.6 mm on average, males about 51.1). Adding `sex` as a feature would be one way to check.

**Limitations.** The test set has only 44 birds, so one mistake changes accuracy by about 2 points. The data comes from one region.

## Run

    pip install -r requirements.txt
    streamlit run logistic_app.py
