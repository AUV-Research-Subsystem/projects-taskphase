# Week 1: Learn ML by Building, Then Investigate One Shared Dataset

**Deadline: Tuesday, December 15, 2026**

This week has two parts:

1. Make **three small projects** using problems and ideas you choose: one with linear regression, one with logistic regression, and one with a decision tree. Each project should have a simple UI. Streamlit is welcome. The project idea and use case are yours to choose.
2. Complete one **shared Titanic dataset challenge** in your final notebook. This is where everyone brings the week’s concepts together using the same data and questions.

The resources below are beginner-friendly. Weekly instructions will also be shared in WhatsApp.

## Topics to learn

- What ML does: examples, features, target/label, prediction, training, baseline, evaluation.
- Regression versus classification.
- Linear regression: weights, intercept, residuals, prediction error.
- Logistic regression: class probabilities, thresholds, classification errors.
- Decision trees: splits, leaves, depth, model complexity.
- Regression metrics: MAE, RMSE, R².
- Classification metrics: confusion matrix, accuracy, precision, recall, F1.
- Training, validation, and test sets; cross-validation; data leakage.
- Underfitting, overfitting, and generalization to new data.
- Bias/variance intuition and how model complexity affects results.

## Beginner-friendly learning resources

Follow these in order. Watch/read a section, write a short explanation in your own words, then use the concept in a project.

| Order | Resource | Learn from it |
|---|---|---|
| 1 | [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) | The basic ML workflow, examples, features, labels, and learning from data |
| 2 | [Google: Linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression) and [loss](https://developers.google.com/machine-learning/crash-course/linear-regression/loss) | Numeric prediction, weights, residuals, and regression error |
| 3 | [Google: Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression) | Probabilities and binary classification |
| 4 | [Google: Classification](https://developers.google.com/machine-learning/crash-course/classification/), [classification metrics](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall), and [thresholds/confusion matrix](https://developers.google.com/machine-learning/crash-course/classification/thresholding) | Thresholds, confusion matrix, accuracy, precision, recall, F1, and trade-offs |
| 5 | [Kaggle Learn: Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning) | First models, decision trees, validation, and model depth |
| 6 | [Google: Generalization and overfitting](https://developers.google.com/machine-learning/crash-course/overfitting) | Training versus validation performance, underfitting, and overfitting |
| 7 | [scikit-learn MOOC contents](https://inria.github.io/scikit-learn-mooc/toc.html) | Extra practice on linear models, evaluation, validation, and trees |
| Optional | [StatQuest video index](https://statquest.org/video-index/) | Search for a visual explanation of any concept that still feels confusing |

## Part 1: Three open-choice projects

Choose your own project idea, use case, dataset, and UI. Make sure the chosen data fits the model’s task. Do not use the same project idea just because someone else chose it.

Keep each project small: one simple screen, one main interaction, a result the user can understand, and a short explanation. Streamlit is fine. The UI is a way to explore your model, not a substitute for evaluating it.

### Project A — Linear regression

Choose a problem where the target is a **number**. Your project should:

- Explain the real-world question you chose and why predicting a number is useful.
- Identify the features and numeric target.
- Compare a simple baseline with linear regression.
- Split data into training, validation, and test sets before fitting preprocessing.
- Report MAE and RMSE; include R² if you can explain it.
- Show a prediction-error plot or examples of predictions that were far off.
- Compare training and validation performance and describe how well it generalizes.

### Project B — Logistic regression

Choose a problem where the target is a **category**, preferably a clear two-class problem for this first week. Your project should:

- Explain the real-world question you chose and why a probability/class prediction is useful.
- Identify the input features and class label.
- Compare a simple baseline with logistic regression.
- Let the user change the classification threshold and observe how predictions change.
- Use a train/validation/test split and report a confusion matrix, precision, recall, and F1. Include accuracy, but do not rely on accuracy alone.
- Show at least one incorrect prediction and explain a limitation.

### Project C — Decision tree

Choose a regression or classification question that interests you. Your project should:

- Explain the real-world question and identify its target.
- Compare a simple baseline with a decision tree.
- Let the user change tree depth or another complexity setting.
- Show how training and validation performance change as complexity changes.
- Use task-appropriate metrics and inspect at least one failure.
- Explain whether the tree appears to underfit or overfit at different settings.

For **all three projects**, explain the data split, choose metrics that fit the task, compare with a baseline, and describe at least one limitation. Do not tune repeatedly on the test set.

## Part 2: One shared final challenge — Kaggle Titanic

Everyone will use the same dataset for the final challenge: [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). The target is `Survived` (survived or did not survive). Use the labeled training file and make your own train/validation/test split; Kaggle’s hidden test file does not contain labels for your evaluation.

In the final notebook:

1. State the question, target, features, and whether this is regression or classification.
2. Inspect the class balance and create a simple baseline.
3. Fit logistic regression and a decision tree using the **same** split.
4. For logistic regression, examine predicted probabilities and compare at least two thresholds on validation data.
5. For the decision tree, compare a few depths and inspect training versus validation performance.
6. Report confusion matrices, precision, recall, F1, and accuracy for both models. Explain which errors matter more for the question you are asking.
7. Choose settings using validation data, then evaluate the selected model on the test set once.
8. Compare the models on the same test examples and explain which performed better for which metric.
9. Inspect errors and say what the dataset or evaluation cannot tell you.
10. Explain why linear regression is not the appropriate model for predicting the binary `Survived` label. Your linear regression project still demonstrates regression; the Titanic task is the shared classification exercise.

## Final notebook questions

Submit **one Jupyter notebook** in `Week1/`, for example `Week1_learning_notebook.ipynb`. It should link to or show screenshots from your three projects, and include the shared Titanic challenge. Answer in your own words:

1. What did you choose to build for each model, and why did that use case interest you?
2. What are the features and target in each of your projects? Why is linear regression suited to a numeric target and logistic regression to a class target?
3. What baseline did you use in each project? Did your model beat it on validation and test data?
4. Explain MAE and RMSE. What does a large residual mean? What does R² not tell you?
5. In the Titanic challenge, what does the logistic model output before the threshold? What changed when you moved the threshold?
6. Interpret the Titanic confusion matrices. What do precision and recall each reveal? Which error type would matter more for your question, and why?
7. How did the tree’s training and validation performance change with depth? What evidence suggests underfitting or overfitting?
8. How did you split the data and avoid leakage? Why was the test set not used to tune the model?
9. Which Titanic model performed better on the held-out test examples? Explain using metrics and errors, not just one score.
10. Show one failure or surprising result from each of your three projects and from the Titanic challenge. What is one possible cause and how could you check it?
11. What limitations apply to your chosen datasets and conclusions? What would you not claim from these results?
12. What did the shared Titanic challenge help you understand that was hard to see in the individual projects?
13. What is one AUV-relevant research question you would like to investigate next? What data and metric would you need to study it?

## Submit by Tuesday

On your own GitHub branch, make a `Week1/` folder containing:

```text
Week1/
├── linear-regression-project/
├── logistic-regression-project/
├── decision-tree-project/
└── Week1_learning_notebook.ipynb
```

Each project folder should include its app/code and a short `README.md` explaining what it does and how to run it. The final notebook includes the shared Titanic challenge and your reflections. Push the work to your own branch and share the branch link by **Tuesday, December 15, 2026**.
