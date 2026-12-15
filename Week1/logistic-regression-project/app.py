
# PROJECT B - PHISHING WEBSITE DETECTOR
# Logistic Regression User Interface


# 1. Import libraries

import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import math
import pickle
from pathlib import Path


# 2. Locate project files

folder = Path(__file__).resolve().parent


# 3. Load trained model

with open(folder / "model.pkl", "rb") as file:
    model = pickle.load(file)


# 4. Load selected threshold

with open(folder / "threshold.txt", "r") as file:
    best_threshold = float(file.read())


# 5. Create application window

root = tk.Tk()
root.title("Phishing Website Detector")
root.geometry("620x720")
root.configure(bg="#f0f0f0")


# 6. Application heading

tk.Label(
    root,
    text="Phishing Website Detector",
    font=("Arial", 22, "bold"),
    bg="#f0f0f0"
).pack(pady=15)

tk.Label(
    root,
    text="Powered by Logistic Regression",
    font=("Arial", 12),
    bg="#f0f0f0"
).pack()


# 7. Define input features

features = model.feature_names_in_.tolist()

feature_names = {
    "URLLength": "URL Length",
    "DomainLength": "Domain Length",
    "IsDomainIP": "Domain is IP Address",
    "TLDLength": "TLD Length",
    "NoOfSubDomain": "Number of Subdomains",
    "NoOfDegitsInURL": "Number of Digits",
    "NoOfEqualsInURL": "Number of Equals Signs",
    "NoOfQMarkInURL": "Number of Question Marks",
    "NoOfAmpersandInURL": "Number of Ampersands",
    "IsHTTPS": "Uses HTTPS"
}

defaults = {
    "URLLength": 50,
    "DomainLength": 15,
    "IsDomainIP": 0,
    "TLDLength": 3,
    "NoOfSubDomain": 1,
    "NoOfDegitsInURL": 0,
    "NoOfEqualsInURL": 0,
    "NoOfQMarkInURL": 0,
    "NoOfAmpersandInURL": 0,
    "IsHTTPS": 1
}


# 8. Create input fields

frame = tk.Frame(root, bg="#f0f0f0")
frame.pack(pady=10)

inputs = {}

binary_features = ["IsDomainIP", "IsHTTPS"]

for i, feature in enumerate(features):

    tk.Label(
        frame,
        text=feature_names[feature],
        font=("Arial", 11),
        bg="#f0f0f0"
    ).grid(row=i, column=0, padx=15, pady=5, sticky="w")

    if feature in binary_features:

        entry = ttk.Combobox(
            frame,
            values=["No", "Yes"],
            state="readonly",
            width=23
        )

        entry.current(defaults[feature])

    else:

        entry = ttk.Entry(frame, width=25)
        entry.insert(0, str(defaults[feature]))

    entry.grid(row=i, column=1, padx=15, pady=5)

    inputs[feature] = entry


# 9. Classification threshold slider

threshold = tk.DoubleVar(value=best_threshold)

tk.Label(
    root,
    text="Classification Threshold",
    font=("Arial", 12, "bold"),
    bg="#f0f0f0"
).pack(pady=5)

tk.Scale(
    root,
    from_=0.05,
    to=0.95,
    resolution=0.05,
    orient="horizontal",
    variable=threshold,
    length=350,
    bg="#f0f0f0"
).pack()


# 10. Prediction function

def predict_website():

    try:

        user_data = {}

        for feature in features:

            value = inputs[feature].get()

            if feature in binary_features:

                value = 1 if value == "Yes" else 0

            else:

                value = float(value)

                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        feature + " must be a non-negative number"
                    )

                if not value.is_integer():
                    raise ValueError(
                        feature + " must be a whole number"
                    )

            user_data[feature] = [value]

        user_df = pd.DataFrame(user_data)

        probability = model.predict_proba(user_df)[0][1]

        current_threshold = threshold.get()

        probability_label.config(
            text=f"Phishing Probability: {probability * 100:.2f}%"
        )

        if probability >= current_threshold:

            result.config(
                text="POTENTIAL PHISHING WEBSITE",
                fg="#b22222"
            )

        else:

            result.config(
                text="PREDICTED LEGITIMATE WEBSITE",
                fg="#176b45"
            )

    except Exception as error:

        messagebox.showerror("Error", str(error))


# 11. Create prediction button

tk.Button(
    root,
    text="Analyze Website",
    command=predict_website,
    font=("Arial", 13, "bold"),
    bg="#345b9e",
    fg="white",
    padx=25,
    pady=10
).pack(pady=10)


# 12. Display probability

probability_label = tk.Label(
    root,
    text="Phishing Probability: --",
    font=("Arial", 16, "bold"),
    bg="#f0f0f0"
)

probability_label.pack(pady=5)


# 13. Display classification result

result = tk.Label(
    root,
    text="Awaiting Analysis",
    font=("Arial", 14, "bold"),
    bg="#f0f0f0"
)

result.pack(pady=5)


# 14. Disclaimer

tk.Label(
    root,
    text="Educational ML model. Not a guarantee of website safety.",
    font=("Arial", 9),
    bg="#f0f0f0",
    fg="gray"
).pack(pady=10)


# 15. Start application

root.mainloop()
