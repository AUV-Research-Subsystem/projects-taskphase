# Decision tree: which penguin species?

**Question.** Can two easy measurements name the species during field counts?

**Data.** Palmer penguins (`penguins.csv`).
- Features: bill length and flipper length (mm).
- Target: Adelie, Chinstrap or Gentoo (classification).

**Split.** 60% train, 20% validation, 20% test, seed 42, stratified.

**Baseline.** Always predict the most common species.

**App.** Change the tree depth and the two measurements to see the prediction, the train and validation accuracy at every depth, the confusion matrix, the failures and the tree's questions.

## Results

| Depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Train | 0.790 | 0.941 | 0.941 | 0.976 | 0.985 | 0.995 | 1.000 |
| Validation | 0.779 | 0.956 | 0.956 | 0.941 | 0.941 | 0.941 | 0.956 |

**Underfit or overfit.** Depth 1 underfits, since one question cannot separate three species. Depth 2 is the simplest tree with the best validation accuracy. Deeper trees keep improving on training but not on validation, which is mild overfitting.

**Test (depth 2, chosen on validation).** Accuracy 0.971, macro F1 0.964. Baseline: accuracy 0.449, macro F1 0.207.

**Failure.** At depth 2, a Gentoo (bill 45.1 mm, flipper 207 mm) was predicted as Chinstrap. Its measurements sit near the boundary, and bill depth is not used.

**Limitations.** One region, a few hundred birds, and a small validation set (68 birds), so small differences between depths may be chance.

## Run

    pip install -r requirements.txt
    streamlit run tree_app.py
