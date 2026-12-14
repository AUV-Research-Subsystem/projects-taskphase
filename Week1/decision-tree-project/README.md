# Project C: Health insurance cost tree (decision tree regression)

**Question:** Given someone's age, BMI, number of children, sex, smoking status and region, what will their yearly
medical insurance charges be? I chose a **regression** tree here so the week covers a tree on a numeric target
(the Titanic notebook covers a tree on a class target).

- **Target:** `charges` (USD per year)
- **Features:** age, bmi, children, sex, smoker, region
- **Data:** "Medical Cost Personal Datasets" (Lantz, *Machine Learning with R*), 1,338 people, in `data/insurance.csv`

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # the UI
python model.py               # prints the evaluation report only
```

## What the app shows

| Control / tab | What's in it |
|---|---|
| Depth slider + min-people-per-leaf (top) | Complexity settings; every tab updates |
| Complexity explorer | Train vs validation MAE, an underfit / about right / overfit verdict, error-vs-depth curve |
| Inside the tree | The tree drawn (depth ≤ 3) or as rules, plus "follow one person" showing each question on their path |
| Where it fails | Predicted vs actual (smokers vs non-smokers), biggest misses, failure explanation |
| Model choice & test | Validation table for every depth, single test run |
| Data & limits | Question, split, metrics, limitations |

## Method

- **Split:** 60% train (802) / 20% validation (268) / 20% test (268), seed 42.
- **No leakage:** one-hot encoding sits inside a `Pipeline` fitted on training rows only.
- **Baseline:** always predict the training mean ($13,040).
- **Depth chosen on validation MAE** (depths 1-15) → **depth 4**. Test set scored once.

## Results (MAE in USD)

| Depth | Train MAE | Validation MAE | Reading |
|---|---|---|---|
| 1 | 5,560 | 6,114 | Underfit: both high |
| 2 | 3,191 | 3,669 | Underfit |
| **4** | **2,424** | **2,986** | **Best validation** |
| 8 | 1,116 | 3,350 | Overfitting: train keeps dropping, validation rises |
| 15 | 29 | 3,330 | Memorized training set |

Baseline validation MAE: 9,507.

**Test (once):** depth-4 tree MAE **$2,679**, RMSE $4,599, R² 0.864, vs baseline MAE $9,470.

Limiting leaf size works too: with at least 20 people per leaf, even depth 15 stays at train $2,349 / validation $2,972.

The depth-3 tree is easy to read: **smoker?** first, then **BMI > 30** for smokers and **age** for non-smokers.
Smokers with BMI over 30 average about $41k vs about $8k for non-smokers under 42.

**Failure example:** the biggest validation misses are mostly **non-smokers billed roughly $20k-$37k** whom the tree
places in $3k-$15k leaves (e.g. a 24-year-old non-smoker, BMI 23: actual $25,082, predicted $3,623). Nothing in the
features explains these bills. The likely cause is unrecorded medical history. More depth can't fix missing information.

## Limitations

- No medical history, so some large errors are unavoidable.
- The data is a teaching sample built from US demographic statistics, not one insurer's real prices.
- Step-shaped predictions: BMI 29.9 vs 30.1 can change a smoker's prediction by ~$15k.
- Using sex or region to price insurance raises fairness questions; this is a learning exercise, not a pricing tool.

## Screenshots

See `screenshots/`.
