# Tumour Classifier (Logistic Regression)

**Question:** is a tumour malignant, given cell measurements? The model outputs a probability, and you choose the threshold.

- **Data:** scikit-learn's built-in breast cancer dataset (no download needed)
- **Label:** malignant = 1, benign = 0
- **Features:** mean radius, texture, smoothness, compactness, concavity, symmetry
- **Split:** 60/20/20 train/validation/test, before the scaler is fitted. The test set is evaluated once, at a threshold chosen on validation data.
- **Baseline:** always predict the most common class
- **Metrics:** confusion matrix, accuracy, precision, recall, F1
- **Limitation:** small dataset, a few features, not a diagnostic tool

## Run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

Live app: _paste your Streamlit link here_
