# 💻 Laptop Deal Checker

A small web app that estimates what a laptop should cost from its specs, so you can tell whether an asking price is fair. It uses linear regression and runs in Streamlit.

**Live app:** 

## What it does
Pick a laptop's brand, type, CPU, GPU, RAM, storage, screen size and weight, then enter the asking price. The app shows the estimated typical price and how far the listing is above or below it.

## Why a regression model
Price is a number, not a category, so this is a regression problem. A price estimate gives a buyer or seller something concrete to compare against.

## Data
Kaggle's "Laptop Price - dataset" (`laptop_price.csv`, about 1,300 listings).

| | |
|---|---|
| **Target** | Price in euros (modelled as log price, reported in euros) |
| **Features** | Brand, type, CPU tier, GPU brand, RAM, storage size and type, screen size, weight |

## Approach
1. Clean the messy text columns (for example "8GB" becomes 8) into numeric features.
2. Split the data 60% train, 20% validation, 20% test, before fitting any preprocessing.
3. Compare linear regression against a baseline that always predicts the training median price.
4. Judge both on MAE, RMSE and R², checking training against validation to see how well the model generalises.
5. Evaluate on the test set once, at the end.

## Results (test set)
| Model | MAE (€) | RMSE (€) |
|---|---|---|
| Baseline (median price) | [value] | [value] |
| Linear regression | [value] | [value] |

## Limitations
The prices are from an old snapshot, so they are out of date. The model can't see condition, seller, or the exact CPU and GPU model. Treat the estimate as a rough guide, not a valuation.

## Run
```
pip install -r requirements.txt
cd Week1/linear-regression-project
streamlit run app.py
```
The model trains automatically the first time the app starts.
