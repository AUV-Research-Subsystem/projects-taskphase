#1 all the libraries....man I wanna read that damn book
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


#2 loading the data here ads
from pathlib import Path

folder = Path(__file__).resolve().parent

df = pd.read_csv(folder / "data" / "laptops.csv")

print("FIRST FIVE ROWS:")
print(df.head())

print("\nDATASET SIZE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isnull().sum())


#3 cleaning the dataset
df.columns = df.columns.str.strip()

df = df.drop_duplicates()

df["Final Price"] = pd.to_numeric(
df["Final Price"], errors="coerce"
)

df = df.dropna(subset=["Final Price"])



#4 the features yada yada and target
X = df.drop(columns=["Final Price", "Laptop"])

y = df["Final Price"]

print("\nINPUT FEATURES:")
print(X.columns.tolist())

print("\nTARGET: Final Price")


#5 plitting the dataset

X_train, X_temp, y_train, y_temp = train_test_split(
X,
y,
test_size=0.30,
random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
X_temp,
y_temp,
test_size=0.50,
random_state=42
)

print("\nDATA SPLIT:")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


#6 identification of categorical and numerical wala thing
numerical = X_train.select_dtypes(
include=np.number
).columns.tolist()

categorical = X_train.select_dtypes(
exclude=np.number
).columns.tolist()

print("\nNUMERICAL FEATURES:")
print(numerical)

print("\nCATEGORICAL FEATURES:")
print(categorical)

#7 handling the missing values here and encoding the textttt
numerical_pipeline = Pipeline([
("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
("imputer", SimpleImputer(
strategy="constant",
fill_value="Unknown"
)),
("encoder", OneHotEncoder(
handle_unknown="ignore"
))
])

preprocessor = ColumnTransformer([
("num", numerical_pipeline, numerical),
("cat", categorical_pipeline, categorical)
])


#8 creating and training baseline model
baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

print("\nBASELINE PRICE:")
print(round(y_train.mean(), 2))


#9 creating and training the linear regression model here

model = Pipeline([
("preprocessor", preprocessor),
("regression", LinearRegression())
])

model.fit(X_train, y_train)

print("\nLinear regression training completed!")

#10 now now the function for evaluating model performance

def evaluate(name, actual, predicted):

 mae = mean_absolute_error(actual, predicted)

 rmse = np.sqrt(
 mean_squared_error(actual, predicted)
)

 r2 = r2_score(actual, predicted)

 print("\n" + name)
 print("MAE:", round(mae, 2))
 print("RMSE:", round(rmse, 2))
 print("R2 Score:", round(r2, 4))

#11 Evaluating baseline model

baseline_val = baseline.predict(X_val)

baseline_test = baseline.predict(X_test)

evaluate(
"BASELINE - VALIDATION",
y_val,
baseline_val
)

evaluate(
"BASELINE - TESTING",
y_test,
baseline_test
)

#12. Making predictions using linear regression

train_predictions = model.predict(X_train)

val_predictions = model.predict(X_val)

test_predictions = model.predict(X_test)

#13 Evaluating linear regression

evaluate(
"LINEAR REGRESSION - TRAINING",
y_train,
train_predictions
)

evaluate(
"LINEAR REGRESSION - VALIDATION",
y_val,
val_predictions
)

evaluate(
"LINEAR REGRESSION - TESTING",
y_test,
test_predictions
)

#14. Calculate prediction errors

residuals = y_test - test_predictions

results = pd.DataFrame({
"Actual Price": y_test,
"Predicted Price": test_predictions,
"Residual": residuals,
"Absolute Error": abs(residuals)
})

print("\nFIVE LARGEST PREDICTION ERRORS:")

print(
results.sort_values(
"Absolute Error",
ascending=False
).head()
)

#15. Create prediction-error graph

plt.figure(figsize=(8, 5))

plt.scatter(
test_predictions,
residuals,
alpha=0.6
)

plt.axhline(
y=0,
color="red",
linestyle="--"
)

plt.xlabel("Predicted Laptop Price")

plt.ylabel("Actual Price - Predicted Price")

plt.title("Laptop Price Prediction Errors")

plt.tight_layout()

plt.savefig(folder / "prediction_errors.png")

plt.close()

#16. Save prediction results

results.to_csv(folder / "prediction_results.csv", index=False)



#17. Save the trained model

with open(folder / "model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nTRAINING COMPLETED SUCCESSFULLY!")

print("Model saved as model.pkl")

print("Graph saved as prediction_errors.png")

print("Results saved as prediction_results.csv")
