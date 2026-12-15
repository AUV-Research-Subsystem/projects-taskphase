# Loan Approval Prediction with a Decision Tree

This educational Streamlit app trains a decision tree to predict the loan status (`Y` for approved, `N` for not approved) using selected applicant and loan features. It compares trees with different maximum depths, reports validation and test accuracy, displays a confusion matrix and a shallow tree diagram, and lets you try a single prediction.


## Project files

- app.py 
- loan_train.csv
The app expects the CSV to contain these columns:

- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Credit_History
- Education
- Property_Area
- Loan_Status

Other columns in the CSV are not used by this model.

## Why use a decision tree?

- It can capture complex patterns and interactions between features without needing feature scaling.
- Keeping the tree shallow produces a smaller model that is easier to understand and review.

The app tries maximum depths of 2, 3, 4, and 5, then selects the tree with the highest validation accuracy. If validation scores tie, the shallower tree is selected. This is a simple model-selection approach for demonstration, not a guarantee that the selected tree will generalize best.

## Requirements

- Python
- pandas
- Matplotlib
- scikit-learn
- Streamlit

Install the required packages with:
python -m pip install pandas matplotlib scikit-learn streamlit

## Run the app

From this folder, run:

python -m streamlit run app.py

Streamlit prints a local URL to open in your browser.

## How the app works

1. Loads `loan_train.csv`, previews the first ten rows, and reports total rows, full-row duplicates, and missing values in the selected features and target.
2. Removes rows with a missing `Loan_Status`.
3. Splits the remaining data into training, validation, and test sets (70%, 15%, and 15%). The split is stratified by loan status and uses a fixed random seed (`42`) for repeatability.
4. Preprocesses features inside a scikit-learn pipeline:
   - Numeric income and loan amount values are imputed with their training-set medians.
   - Missing `Credit_History` values are imputed with the most frequent value.
   - Missing `Education` and `Property_Area` values are imputed with their most frequent values, then one-hot encoded. Unseen categories are ignored.
5. Fits a baseline classifier that always predicts the most common loan-status class in the training data.
6. Trains and compares decision trees with maximum depths from 2 through 5 using validation accuracy. The test set is held out for final comparison.
7. Shows baseline and selected-tree accuracy on the test set, a test-set confusion matrix, and up to three levels of the selected tree.
8. Accepts feature values in **Try a prediction** and displays the predicted approval status.

## Limitations and cautions

- Not suitable for real lending. The app is a learning example, not a validated, fair, or legally compliant credit decision system.
- The model may reproduce patterns in the dataset. 
- The app does not use cross-validation or evaluate performance across multiple samples.
- Accuracy alone can hide poor performance on a less common class. 
- Model selection is limited. It considers only four maximum-depth values and selects using validation accuracy. It does not tune other tree settings or use a more comprehensive selection procedure.
- Decision trees can be unstable.
- Data quality and representativeness matter. Missing target labels are removed; feature missing values are imputed. Neither step corrects inaccurate, outdated, or unrepresentative source data.

