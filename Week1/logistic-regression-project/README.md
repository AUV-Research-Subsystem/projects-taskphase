# Spam Email Detector (Logistic Regression)

## The question
Is an email spam or not spam? Spam filters are useful because they save people time and keep unwanted messages out of their inbox. A probability lets the user choose how strict the filter should be.

## Data
- Spambase dataset (UCI, donated 1999): 4,601 emails, 57 numeric features
- Target `label`: 1 = spam, 0 = not spam (about 39% spam)
- Features: word and character frequencies, plus capital-letter run statistics

## Method
- Split: 60% train, 20% validation, 20% test (stratified, random_state=42)
- Baseline: always predict "not spam" (validation accuracy 0.607)
- Model: StandardScaler + LogisticRegression, fit on training data only

## Threshold choice
On validation data:

| Threshold | False alarms | Missed spam | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.3 | 61 | 17 | 0.850 | 0.953 | 0.898 |
| 0.5 | 26 | 39 | 0.926 | 0.892 | 0.909 |
| 0.7 | 17 | 66 | 0.946 | 0.818 | 0.877 |

I chose 0.5 because it has the best F1 score. [Add one sentence on why you'd choose differently if false alarms mattered more.]

## Final test result (threshold 0.5, checked once)
- Accuracy 0.923, Precision 0.912, Recall 0.890, F1 0.901
- Confusion matrix: 527 correct not spam, 31 false alarms, 40 missed spam, 323 correct spam

## Example failure
[Paste one misclassified email from the app's mistakes table and explain why the model got it wrong.]

## Limitations
- The data is from 1999 and doesn't reflect modern spam.
- Features are word counts, so the model can't understand meaning or context.
- The email checker uses approximate feature extraction.
- Results come from one dataset and one split, so they aren't proof the model would work on a different inbox.

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
Place `spambase.data` in the same folder as `app.py`.