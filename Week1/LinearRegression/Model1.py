from pathlib import Path
from math import sqrt
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

st.title('Ice-Cream Sales Prediction')
st.write('This app uses a simulated dataset for learning.')

data = pd.read_csv(Path(__file__).parent / 'ice_cream_sales.csv')
st.subheader('Dataset')
st.dataframe(data.head(20), alt="Ice Cream Sales Dataset")

features = ['temperature', 'weekend', 'price', 'advertising']
X = data[features]
y = data['ice_creams_sold']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

baseline_prediction = y_train.mean()

baseline_predictions = [baseline_prediction] * len(y_test)
baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = sqrt(mean_squared_error(y_test, baseline_predictions))
st.subheader('Model results')
st.write('Training records:', len(X_train))
st.write('Testing records:', len(X_test))
rmse = sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)
rmse_col, mae_col = st.columns(2)
rmse_col.metric('RMSE', f'{rmse:.2f} ice creams')
mae_col.metric('MAE', f'{mae:.2f} ice creams')
results = X_test.copy()
results['Actual sales'] = y_test
results['Predicted sales'] = predictions.round(2)
st.dataframe(results)

st.subheader('Prediction error on the test set')
st.write("Baseline prediction:", round(baseline_prediction, 2))
st.write("Baseline root mean squared error:", round(baseline_rmse, 2))
st.write("Baseline mean absolute error:", round(baseline_mae, 2))
prediction_errors = y_test - predictions
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(predictions, prediction_errors)
ax.axhline(y=0, color='gray', linestyle='--')
ax.set_xlabel('Predicted sales')
ax.set_ylabel('Prediction error (actual - predicted)')
fig.tight_layout()
st.pyplot(fig, alt="Prediction errors compared with predicted sales; zero indicates an exact prediction")

st.subheader('Predict sales')
temperature = st.number_input('Temperature (°C)', min_value=12, max_value=35, value=25)
weekend_label = st.selectbox('Is it a weekend?', ['No', 'Yes'])
price = st.number_input('Price per ice cream (₹)', min_value=40, max_value=80, value=60)
advertising = st.number_input('Advertising spend (₹)', min_value=0, max_value=500, value=250)

if st.button('Predict sales'):
    new_data = pd.DataFrame([{
        'temperature': temperature,
        'weekend': 1 if weekend_label == 'Yes' else 0,
        'price': price,
        'advertising': advertising
    }])
    prediction = model.predict(new_data)[0]
    st.success(f'Predicted sales: {prediction:.1f} ice creams')