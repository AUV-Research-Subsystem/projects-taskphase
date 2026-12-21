# Titanic: who survived?

Shared challenge using the Kaggle Titanic training file (`train.csv`, 891 labeled passengers). The full write-up with answers is in `../Week1_learning_notebook.ipynb`. `titanic.py` is the same analysis as a script.

**Question.** Using what is known about a passenger, can we predict whether they survived?
- Target: `Survived` (1 = survived). This is classification.
- Features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`. Identifiers, names, tickets and the mostly empty `Cabin` are left out.

**Split.** 60% train (534), 20% validation (178), 20% test (179), seed 42, stratified. Missing ages and embarkation ports are filled, and numbers scaled, using training rows only.

**Baseline.** Predict that nobody survived: 61.5% accuracy, but it finds no survivors.

## Settings chosen on validation

- **Logistic regression threshold:** 0.3 to 0.7 compared. Raising it raises precision (0.69 to 0.92) and lowers recall (0.87 to 0.49). 0.4 gave the best F1 (0.775).
- **Tree depth:** 1 to 10 compared. Training F1 rises from 0.70 to 0.93, but validation F1 peaks at depth 2 (0.739) and falls to 0.69 at depth 10, which is overfitting. Depth 2 was chosen.

## Test results (used once)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression (threshold 0.4) | 0.816 | 0.757 | 0.768 | 0.763 |
| Decision tree (depth 2) | 0.788 | 0.754 | 0.667 | 0.708 |
| Baseline | 0.615 | 0.000 | 0.000 | 0.000 |

Confusion matrices on test, as [[died right, died called survived], [survived missed, survived right]]: logistic [[93, 17], [16, 53]], tree [[95, 15], [23, 46]].

Logistic regression did better on accuracy, recall and F1. Precision is almost equal. Both were right on 134 passengers and both wrong on 26; logistic alone was right on 12 and the tree alone on 7.

**Errors.** The selected model made 33 errors out of 179. Of its 16 missed survivors, 12 are third-class men. Of its 17 false alarms, 10 are third-class women.

**Limitations.** The data cannot say why someone survived. Age is missing for 177 passengers. One split of a small dataset is uncertain, and one disaster in 1912 does not generalize to other situations.

## Run

    pip install -r requirements.txt
    python titanic.py

Plots are saved in the `plots` folder.
