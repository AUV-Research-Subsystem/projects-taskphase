# Penguin Species Classifier (Decision Tree)

**Question:** can a penguin's species be told from its measurements? You can change the tree depth and watch training and validation accuracy move.

- **Data:** Palmer Penguins (344 penguins, 333 after dropping rows with missing values), bundled in `data/penguins.csv`
- **Target:** species (Adelie, Chinstrap, Gentoo)
- **Features:** bill length, bill depth, flipper length, body mass, sex
- **Split:** 60/20/20 train/validation/test, stratified. The depth is chosen on validation data and the test set is scored once.
- **Baseline:** always predict the most common species
- **Metrics:** accuracy, macro-F1, confusion matrix
- **Limitation:** small dataset from one region; species are easy to separate, so overfitting is mild

## Run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

Live app: _paste your Streamlit link here_
