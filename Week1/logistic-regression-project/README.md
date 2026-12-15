# Tumour Classifier (Logistic Regression)

# 🩺 Tumour Classifier (Logistic Regression)

Estimates the probability that a tumour is malignant from cell measurements, and lets you move the decision threshold to see the trade-off.

**Live app:** [Streamlit link] · **Screenshot:** [image or "see notebook"]

*Educational demo on a public dataset. Not medical advice.*

## The question
Given measurements of a cell sample, how likely is the tumour malignant? A probability is more useful than a yes/no answer because the cut-off can be tuned: missing a malignant tumour is much worse than a false alarm.

## Data
scikit-learn's built-in breast cancer dataset (no download needed).

| | |
|---|---|
| **Label** | Malignant (1) or benign (0) |
| **Features** | Mean radius, texture, smoothness, compactness, concavity, symmetry |

## Method
1. Split 60% train, 20% validation, 20% test (stratified), before the scaler is fitted.
2. Compare logistic regression against a baseline that always predicts the most common class (benign).
3. Explore thresholds on validation data. The chosen threshold is the highest one whose validation recall is at least 0.95 (**0.40**).
4. Score the test set once at that threshold.

## Results (test set, threshold 0.40)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always predict benign | 0.63 | 0.00 | 0.00 | 0.00 |
| Logistic regression | 0.94 | 0.91 | 0.93 | 0.92 |

The baseline has a respectable accuracy but catches none of the malignant cases, which is why precision, recall and F1 matter.

## Limitations
About 570 samples from one source and only six features. Not tested on other populations. Not a diagnostic tool.

## Run it
```
pip install -r requirements.txt
cd Week1/logistic-regression-project
streamlit run app.py
```
