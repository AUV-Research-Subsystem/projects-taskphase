# Steam Game Success Predictor (Decision Tree)

Predicts whether a Steam game ends up well reviewed from facts known before launch, and lets you change the tree depth to see underfitting and overfitting.

## The question
Can price, genres, platforms, achievements and release date tell us whether a game will be well reviewed? A developer could use this to judge risk early.

## Data
Kaggle "Steam Store Games" (`data/steam.csv`).

| | |
|---|---|
| **Target** | Well reviewed = at least 80% positive reviews, among games with at least 50 reviews |
| **Features** | Price, required age, achievements, release year and month, platforms, single/multi-player, 12 genre flags |
| **Left out on purpose** | Review counts, playtime and owner counts. They only exist after launch, so using them would leak the answer. |

## Method
1. Split 60% train, 20% validation, 20% test (stratified).
2. Compare a decision tree against a baseline that always predicts the most common outcome.
3. Compare training and validation scores across depths 1–15. The chosen depth is the simplest tree within 0.005 of the best validation F1 (**depth [ ]**).
4. Score the test set once at that depth.

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline | [ ] | [ ] | [ ] | [ ] |
| Decision tree | [ ] | [ ] | [ ] | [ ] |

Underfitting / overfitting: [one sentence from the depth chart, for example which depth underfits and where training and validation start to diverge]

## Limitations
Older snapshot of Steam. Quality, marketing and community matter more than these features, so only a modest gain over the baseline is expected. The tree shows association, not cause.

## Run it
```
pip install -r requirements.txt
cd Week1/decision-tree-project
streamlit run app.py
```
