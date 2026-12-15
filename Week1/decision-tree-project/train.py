# PROJECT C - AUV-INSPIRED ROBOT NAVIGATION
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

folder = Path(__file__).resolve().parent
features = ['Front', 'Left', 'Right', 'Back']
df = pd.read_csv(folder / 'data' / 'sensor_readings_4.data',
                 header=None, names=features + ['Movement'])
print('FIRST FIVE ROWS:', df.head())
print('DATASET SIZE:', df.shape)
print('MISSING VALUES:', df.isnull().sum())
df = df.dropna().drop_duplicates()
print('CLEANED DATASET SIZE:', df.shape)
X = df[features]
y = df['Movement']
print('CLASS DISTRIBUTION:', y.value_counts())
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
print('DATA SPLIT:', len(X_train), len(X_val), len(X_test))

def evaluate(name, actual, predicted):
    print('\n' + name)
    print('Accuracy:', round(accuracy_score(actual, predicted), 4))
    print('Precision:', round(precision_score(actual, predicted, average='macro', zero_division=0), 4))
    print('Recall:', round(recall_score(actual, predicted, average='macro', zero_division=0), 4))
    print('F1 Score:', round(f1_score(actual, predicted, average='macro', zero_division=0), 4))

baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(X_train, y_train)
evaluate('BASELINE - VALIDATION', y_val, baseline.predict(X_val))
evaluate('BASELINE - TESTING', y_test, baseline.predict(X_test))
depths = list(range(1, 21))
training_scores, validation_scores, validation_f1_scores = [], [], []
models = {}
best_depth, best_f1 = 1, -1
for depth in depths:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    models[depth] = model
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)
    train_accuracy = accuracy_score(y_train, train_predictions)
    val_accuracy = accuracy_score(y_val, val_predictions)
    val_f1 = f1_score(y_val, val_predictions, average='macro', zero_division=0)
    training_scores.append(train_accuracy)
    validation_scores.append(val_accuracy)
    validation_f1_scores.append(val_f1)
    print('\nTREE DEPTH:', depth)
    print('Training Accuracy:', round(train_accuracy, 4))
    print('Validation Accuracy:', round(val_accuracy, 4))
    print('Validation F1:', round(val_f1, 4))
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_depth = depth
best_model = models[best_depth]
print('\nBEST TREE DEPTH:', best_depth)
print('Best Validation F1:', round(best_f1, 4))
evaluate('DECISION TREE - TRAINING', y_train, best_model.predict(X_train))
evaluate('DECISION TREE - VALIDATION', y_val, best_model.predict(X_val))
test_predictions = best_model.predict(X_test)
evaluate('DECISION TREE - TESTING', y_test, test_predictions)
print(classification_report(y_test, test_predictions, zero_division=0))
plt.figure(figsize=(9, 5))
plt.plot(depths, training_scores, marker='o', label='Training Accuracy')
plt.plot(depths, validation_scores, marker='s', label='Validation Accuracy')
plt.axvline(x=best_depth, color='red', linestyle='--', label='Selected Depth')
plt.xlabel('Maximum Tree Depth')
plt.ylabel('Accuracy')
plt.title('Decision Tree Depth vs Performance')
plt.xticks(depths)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / 'depth_performance.png')
plt.close()
pd.DataFrame({'Depth': depths, 'Training Accuracy': training_scores,
              'Validation Accuracy': validation_scores,
              'Validation F1': validation_f1_scores}).to_csv(folder / 'depth_results.csv', index=False)
classes = best_model.classes_
cm = confusion_matrix(y_test, test_predictions, labels=classes)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(9, 7))
display.plot(cmap='Blues', ax=ax, xticks_rotation=30, values_format='d')
plt.title('Robot Navigation Confusion Matrix')
plt.tight_layout()
plt.savefig(folder / 'confusion_matrix.png')
plt.close()
plt.figure(figsize=(20, 10))
plot_tree(best_model, feature_names=features, class_names=classes.tolist(),
          filled=True, rounded=True, max_depth=3, fontsize=9)
plt.title('Robot Navigation Decision Tree - First 3 Levels')
plt.tight_layout()
plt.savefig(folder / 'decision_tree.png')
plt.close()
results = X_test.copy()
results['Actual Movement'] = y_test
results['Predicted Movement'] = test_predictions
errors = results[results['Actual Movement'] != results['Predicted Movement']]
print('\nINCORRECT PREDICTIONS:', errors.head())
print('TOTAL INCORRECT PREDICTIONS:', len(errors))
errors.to_csv(folder / 'incorrect_predictions.csv', index=False)
with open(folder / 'model.pkl', 'wb') as file:
    pickle.dump(best_model, file)
with open(folder / 'all_models.pkl', 'wb') as file:
    pickle.dump(models, file)
with open(folder / 'best_depth.txt', 'w') as file:
    file.write(str(best_depth))
print('\nTRAINING COMPLETED SUCCESSFULLY!')
