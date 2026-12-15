# Steam Game Success Predictor (Decision Tree)

**Question:** using only facts known before launch, can we predict whether a Steam game ends up well reviewed? You can change the tree depth and watch training versus validation performance.

- **Data:** Kaggle "Steam Store Games" (`steam.csv`) in `data/`
- **Target:** well reviewed = at least 80% positive reviews, among games with at least 50 reviews
- **Features:** price, required age, achievements, release year/month, platforms, single/multi-player, 12 genre flags. Review counts, playtime and owner counts are NOT used, because they are only known after launch (leakage).
- **Split:** 60/20/20 train/validation/test, stratified. The depth is chosen on validation F1 and the test set is scored once.
- **Baseline:** always predict the most common outcome
- **Metrics:** accuracy, precision, recall, F1, confusion matrix
- **Limitation:** older snapshot; quality and marketing matter more than these features

## Run
1. Download `steam.csv` from Kaggle and put it in `data/`.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

Live app: _paste your Streamlit link here_
