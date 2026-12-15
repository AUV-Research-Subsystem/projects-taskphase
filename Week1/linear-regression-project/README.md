# Laptop Deal Checker (Linear Regression)

**Question:** is a laptop's asking price fair? Enter specs and a price; the app estimates a typical price and shows how far off the listing is.

- **Target:** `Price_euros` (modelled as log price, reported in euros)
- **Features:** brand, type, CPU tier, GPU brand, RAM, storage size/type, screen size, weight
- **Split:** 60% train / 20% validation / 20% test, done before preprocessing is fitted. The test set is evaluated once at the end.
- **Baseline:** always predict the training median price
- **Metrics:** MAE and RMSE (euros), R² (on log price)
- **Limitation:** old, snapshot prices; no condition or exact model information

## Run
1. Download the Kaggle "Laptop Price" dataset and put `laptop_price.csv` in `data/`.
2. `pip install -r requirements.txt`
3. `python train.py`  (creates `model.joblib`, `metrics.json`, `error_plot.png`, `worst_errors.csv`)
4. `streamlit run app.py`

Live app: _paste your Streamlit link here_
