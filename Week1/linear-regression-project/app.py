import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

#1. Locate project files

folder = Path(__file__).resolve().parent

#2. Load the trained model

with open(folder / "model.pkl", "rb") as file:
    model = pickle.load(file)

print("heyo")
#3. Load dataset

df = pd.read_csv(folder / "data" / "laptops.csv")

df.columns = df.columns.str.strip()

print('yikes after section3')
#4. Create application window

root = tk.Tk()
root.title("Laptop Price Predictor")
root.geometry("550x650")
root.configure(bg="#f0f0f0")

#5. Application heading

tk.Label(
root,
text="Laptop Price Predictor",
font=("Arial", 22, "bold"),
bg="#f0f0f0"
).pack(pady=15)

tk.Label(
root,
text="Multiple Linear Regression",
font=("Arial", 12),
bg="#f0f0f0"
).pack()

#6. Create input fields

frame = tk.Frame(root, bg="#f0f0f0")
frame.pack(pady=20)

features = model.feature_names_in_.tolist()

inputs = {}

numerical = ["RAM", "Storage", "Screen"]

for i, feature in enumerate(features):

 tk.Label(
 frame,
 text=feature,
 font=("Arial", 11),
 bg="#f0f0f0"
 ).grid(row=i, column=0, padx=15, pady=8, sticky="w")

 if feature in numerical:

  entry = ttk.Entry(frame, width=27)

  entry.insert(0, str(df[feature].median()))

 else:

  options = sorted(
  df[feature].dropna().astype(str).unique()
  )

  if df[feature].isnull().any():
   options.append("Unknown")

  entry = ttk.Combobox(
  frame,
  values=options,
  width=25,
  state="readonly"
  )

  if options:
   entry.current(0)

 entry.grid(row=i, column=1, padx=15, pady=8)

 inputs[feature] = entry

#7. Prediction function

def predict_price():
   try:
         user_data = {}
         for feature in features:
           value = inputs[feature].get()
           if feature in numerical:
              value = float(value)

              if value <= 0:
                    raise ValueError(feature + " must be positive")

           elif value == "Unknown":

                value = np.nan

           user_data[feature] = [value]

         user_df = pd.DataFrame(user_data)

         prediction = model.predict(user_df)[0]

         result.config(
            text=f"Estimated Price: {prediction:,.2f}"
        )

   except Exception as error:
 
        messagebox.showerror(
            "Error",
            str(error)
        )

#8. Create prediction button

tk.Button(
root,
text="Predict Price",
command=predict_price,
font=("Arial", 13, "bold"),
bg="#345b9e",
fg="white",
padx=25,
pady=10
).pack(pady=10)

#9. Display prediction

result = tk.Label(
root,
text="Estimated Price: --",
font=("Arial", 18, "bold"),
bg="#f0f0f0",
fg="#176b45"
)

result.pack(pady=15)

#10. Start application
print("yo bruh")
root.mainloop()