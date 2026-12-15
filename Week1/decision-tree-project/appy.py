# PROJECT C - AUV-INSPIRED ROBOT NAVIGATION
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import pickle
import math
from pathlib import Path

folder = Path(__file__).resolve().parent
with open(folder / 'all_models.pkl', 'rb') as file:
    models = pickle.load(file)
with open(folder / 'best_depth.txt', 'r') as file:
    best_depth = int(file.read())
scores = pd.read_csv(folder / 'depth_results.csv')
root = tk.Tk()
root.title('AUV-Inspired Robot Navigation')
root.geometry('650x700')
root.configure(bg='#10283d')
tk.Label(root, text='ROBOT NAVIGATION PREDICTOR', font=('Arial', 20, 'bold'),
         bg='#10283d', fg='white').pack(pady=20)
tk.Label(root, text='AUV-Inspired Decision Tree System', font=('Arial', 12),
         bg='#10283d', fg='#9bd7e8').pack()
features = ['Front', 'Left', 'Right', 'Back']
defaults = {'Front': 1.687, 'Left': 0.445, 'Right': 2.332, 'Back': 0.429}
inputs = {}
frame = tk.Frame(root, bg='#10283d')
frame.pack(pady=20)
for i, feature in enumerate(features):
    tk.Label(frame, text=feature + ' Distance (m)', font=('Arial', 12),
             bg='#10283d', fg='white').grid(row=i, column=0, padx=15, pady=8, sticky='w')
    entry = ttk.Entry(frame, width=20)
    entry.insert(0, str(defaults[feature]))
    entry.grid(row=i, column=1, padx=15, pady=8)
    inputs[feature] = entry

depth = tk.IntVar(value=best_depth)
tk.Label(root, text='Maximum Tree Depth', font=('Arial', 13, 'bold'),
         bg='#10283d', fg='white').pack(pady=5)
tk.Scale(root, from_=1, to=20, orient='horizontal', variable=depth,
         length=350, bg='#10283d', fg='white', highlightthickness=0).pack()

def predict_movement():
    try:
        user_data = {}
        for feature in features:
            value = float(inputs[feature].get())
            if not math.isfinite(value) or value <= 0:
                raise ValueError(feature + ' distance must be positive')
            user_data[feature] = [value]
        user_df = pd.DataFrame(user_data)
        selected_depth = depth.get()
        model = models[selected_depth]
        prediction = model.predict(user_df)[0]
        probability = max(model.predict_proba(user_df)[0])
        result.config(text=prediction.replace('-', ' ').upper())
        confidence.config(text=f'Model Confidence: {probability * 100:.2f}%')
        row = scores[scores['Depth'] == selected_depth].iloc[0]
        performance.config(text=(
            f"Training Accuracy: {row['Training Accuracy'] * 100:.2f}%\n"
            f"Validation Accuracy: {row['Validation Accuracy'] * 100:.2f}%"))
        depth_result.config(text=f'Selected Depth: {selected_depth}')
    except Exception as error:
        messagebox.showerror('Input Error', str(error))

tk.Button(root, text='PREDICT MOVEMENT', command=predict_movement,
          font=('Arial', 13, 'bold'), bg='#168b9e', fg='white', padx=25, pady=10).pack(pady=15)
result = tk.Label(root, text='AWAITING SENSOR DATA', font=('Arial', 18, 'bold'),
                  bg='#10283d', fg='#73e5b0')
result.pack(pady=5)
confidence = tk.Label(root, text='Model Confidence: --', font=('Arial', 12),
                      bg='#10283d', fg='white')
confidence.pack(pady=5)
depth_result = tk.Label(root, text=f'Selected Depth: {best_depth}', font=('Arial', 11),
                        bg='#10283d', fg='#9bd7e8')
depth_result.pack()
performance = tk.Label(root, text='Training Accuracy: --\nValidation Accuracy: --',
                       font=('Arial', 12), bg='#10283d', fg='white')
performance.pack(pady=10)
tk.Label(root, text='Educational prototype trained on terrestrial robot data.',
         font=('Arial', 9), bg='#10283d', fg='#9bd7e8').pack(pady=5)
root.mainloop()
