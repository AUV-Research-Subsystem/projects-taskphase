# Wine Cultivar Classifier (Decision Tree)

## The question
Can a wine's chemical measurements tell us which of three grape cultivars it came from? This is a classification problem with three classes. It's a learning exercise, not a quality-control tool.

## Data
- scikit-learn's built-in wine dataset: 178 wines, 13 numeric chemical measurements (alcohol, color intensity, flavanoids, and so on)
- Target: cultivar 0 (59 wines), cultivar 1 (71 wines), cultivar 2 (48 wines)
- No download needed: `load_wine(as_frame=True)`

## Method
- Split: 60% train, 20% validation, 20% test (stratified, random_state=42). The test set was used once, at the end.
- Baseline: always predict the most common cultivar (cultivar 1). Validation accuracy: 0.389.
- Model: DecisionTreeClassifier. I compared depths 1 to 10 and chose depth 2 using validation data only.

## Choosing the depth

| Depth | Training accuracy | Validation accuracy |
|---|---|---|
| 1 | 0.660 | 0.667 |
| 2 | 0.934 | 0.917 |
| 3 and deeper | 1.000 | 0.917 |

- **Depth 1 underfits.** One question isn't enough to separate the cultivars.
- **Depth 3 and deeper overfit.** Training accuracy reaches 1.000, but validation accuracy stops improving. The extra questions memorize training wines without helping on new ones.
- **Depth 2 is the simplest tree with the best validation score.** I chose it.

## Validation results (depth 2)

| Cultivar | Precision | Recall | F1 |
|---|---|---|---|
| 0 | 0.846 | 0.917 | 0.880 |
| 1 | 0.923 | 0.857 | 0.889 |
| 2 | 1.000 | 1.000 | 1.000 |

Overall validation accuracy: 0.917 (33 of 36 correct).

## Final test results (checked once)

| Set | Accuracy | Cultivar 1 recall |
|---|---|---|
| Validation | 0.917 | 0.857 |
| Test | 0.861 | 0.714 |

The test accuracy is lower than the validation accuracy. With only 36 test wines, each wrong prediction changes accuracy by about 3 percentage points, so this gap is expected. The validation score was slightly optimistic. Cultivar 2 is still identified perfectly, and most test errors are cultivar 1 wines labeled as cultivar 0.

## Failure examples (validation data)

| Color intensity | Alcohol | Flavanoids | Actual | Predicted |
|---|---|---|---|---|
| 3.58 | 13.05 | 2.68 | 0 | 1 |
| 4.60 | 12.37 | 2.65 | 1 | 0 |
| 3.38 | 13.86 | 2.86 | 1 | 0 |

**Possible cause:** cultivars 0 and 1 overlap on color intensity and alcohol. The tree makes its first split on color intensity at 3.82, so wines near that boundary can land on the wrong side. Wine 25 (color intensity 3.58) sits just below the split.

**How to check:** plot color intensity against alcohol, colored by cultivar. If these wines fall in the overlap zone, the explanation holds.

**Which error matters more:** for a wine origin check, labeling a cultivar 1 wine as cultivar 0 (or the reverse) gives a wrong origin, so both errors matter. Depending on the use, a wrong origin label might be more costly than a missed label.

## Limitations
- The dataset is small: 178 wines, and only 36 in each validation and test set.
- The tree uses one question at a time, so it can't capture relationships between measurements well.
- Results apply only to this dataset and are not a general quality test.

## How to run
Open `Week1_learning_notebook.ipynb` and run the decision tree cells. The dataset loads from scikit-learn, so no extra files are needed.

To run the app:
```
streamlit run Week1\decision-tree-project\app.py
```