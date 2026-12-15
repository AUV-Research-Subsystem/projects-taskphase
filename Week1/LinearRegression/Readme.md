## Ice-Cream Sales Prediction using Linear Regression

This project uses a linear regression model to predict ice-cream
sales based on temperature, whether it is a weekend, the price
of an ice cream, and advertising spending.

built using: Python and Streamlit
## Building a linear regression model, why?
in this project, we are trying to determine the  projected or predicted sales and that is an important numeric metric for any up and coming or ongoing business such as this one.

## Dataset

The `ice_cream_sales.csv` file contains 300 records
created for practice. Each record contains these features:

- Temperature (degree Celsius)
- Whether it is a weekend
- Price per ice cream
- Advertising spending
- Number of ice creams sold

Target : Number of Ice creams sold
Baseline test results:
MAE = 20.30
RMSE = 24.54

Linear regression test results:
MAE = 6.83
RMSE = 8.41
## How the model works

1. The program reads the dataset from the CSV file.
2. It divides the data into training and testing sets.
3. It trains a linear regression model on 80% of the data.
4. It evaluates the model on the remaining 20% using root mean squared error and mean absolute error.
5. The Streamlit app allows the user to enter values and see a prediction.


## Libraries used

- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## How to run

Install the libraries:

pip install pandas matplotlib scikit-learn streamlit

From the main project folder, move to the linear regression folder:

cd Week1/LinearRegression

Run the Streamlit app:


streamlit run Model1.py
## Issues Faced:
1. understanding how to use streamlit and  change the code to use strreamlit
2. Understanding baseline and using the correct metric
3. The graph were not scaling properly 
4. problems with initialising like starting a virtual environment 