# streamlit run app.py
import numpy as np
import pandas as pd
import streamlit as st

from charts import BLUE, INK2, ORANGE, RED, new_fig
from model import build, coefficient_table

st.set_page_config(page_title="MPG Predictor - Linear Regression", layout="centered")


@st.cache_resource
def get_everything():
    return build()


df, splits, models, table, chosen, test_table = get_everything()
model = models[chosen]

st.title("How far will this car go on a gallon?")
st.caption("Linear regression on the Auto MPG dataset (398 cars, model years 1970-1982).")

tab_predict, tab_eval, tab_errors, tab_about = st.tabs(
    ["Predict", "Baseline vs model", "Where it goes wrong", "Data & limits"])

with tab_predict:
    st.write("Set a car's specs and the model predicts its fuel efficiency in miles per gallon (mpg).")
    c1, c2 = st.columns(2)
    with c1:
        weight = st.slider("Weight (lbs)", 1600, 5200, 2800, step=50)
        horsepower = st.slider("Horsepower", 45, 230, 95)
        cylinders = st.select_slider("Cylinders", options=[3, 4, 5, 6, 8], value=4)
        displacement = st.slider("Engine displacement (cu in)", 68, 455, 150)
    with c2:
        acceleration = st.slider("0-60 mph time (s)", 8.0, 25.0, 15.5, step=0.5)
        model_year = st.slider("Model year (19xx)", 70, 82, 76)
        origin = st.radio("Origin", ["usa", "europe", "japan"], horizontal=True)

    car = pd.DataFrame([{
        "cylinders": cylinders, "displacement": displacement, "horsepower": horsepower,
        "weight": weight, "acceleration": acceleration, "model_year": model_year, "origin": origin,
    }])
    pred = float(model.predict(car)[0])
    val_mae = table[(table.model == chosen) & (table.split == "val")]["MAE"].iloc[0]
    baseline = float(splits["train"][1].mean())

    m1, m2 = st.columns(2)
    m1.metric("Predicted fuel efficiency", f"{pred:.1f} mpg", f"{pred - baseline:+.1f} vs average car", delta_color="off")
    m2.metric("Typical error (validation MAE)", f"± {val_mae:.1f} mpg")
    st.caption(f"'Average car' = the baseline, which always predicts the training mean of {baseline:.1f} mpg.")

    with st.expander("What the model learned (weights)"):
        st.write("Each number is how much the prediction changes when that one feature goes up by one unit, "
                 "with every other feature held fixed. Origin rows are relative shifts between regions.")
        coefs = coefficient_table(model)
        st.dataframe(coefs.style.format({"mpg change per +1 unit": "{:+.3f}"}), hide_index=True)
        intercept = model.named_steps["model"].intercept_
        st.caption(f"Intercept (in scaled space): {intercept:.2f} mpg. Weights are learned from the "
                   "training split only. Correlated features (weight, displacement, cylinders, horsepower) "
                   "share credit, so a single weight can look odd, like displacement being slightly positive.")

with tab_eval:
    st.subheader("Training vs validation")
    st.write("The baseline ignores the car and always predicts the average mpg from the training set. "
             "Two linear models are compared: one using only weight, one using all specs. "
             "The winner is chosen on **validation** RMSE.")
    show = table.copy()
    show["split"] = show["split"].map({"train": "Train", "val": "Validation"})
    st.dataframe(show.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}), hide_index=True)
    st.success(f"Chosen on validation: **{chosen}**")

    tr = table[(table.model == chosen) & (table.split == "train")].iloc[0]
    va = table[(table.model == chosen) & (table.split == "val")].iloc[0]
    st.write(f"Generalization check: train RMSE {tr.RMSE:.2f} vs validation RMSE {va.RMSE:.2f}. "
             "The gap is small, so the model is not memorizing the training cars. Its remaining error "
             "is mostly bias: a straight-line model can't bend to follow the curve between weight and mpg "
             "(see the next tab).")

    st.subheader("Final test (run once)")
    st.write("After the choice was locked in, the chosen model and the baseline were scored on the "
             "held-out test cars a single time.")
    st.dataframe(test_table.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}), hide_index=True)
    st.caption("Test scores came out a little better than validation. With only 80 cars per split, "
               "this is normal luck in which cars landed where, not a sign the model improved.")

    with st.expander("What do MAE, RMSE and R² mean?"):
        st.markdown(
            "- **MAE**: the average size of the miss, in mpg. Easy to read.\n"
            "- **RMSE**: squares errors before averaging, so a few big misses push it up more than MAE.\n"
            "- **R²**: share of the variation in mpg the model explains compared with always guessing the mean "
            "(0 = no better than the mean, 1 = perfect). It does **not** say whether errors are acceptable "
            "for your purpose, or whether the relationship is really linear.")

with tab_errors:
    X_val, y_val = splits["val"]
    p_val = model.predict(X_val)
    resid = y_val.values - p_val

    st.subheader("Predicted vs actual (validation cars)")
    fig, ax = new_fig(5.6, 4.0)
    lo, hi = 8, 48
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle="--", label="Perfect prediction")
    ax.scatter(y_val, p_val, s=28, color=BLUE, edgecolor="white", linewidth=0.8, label="Validation car")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual mpg"); ax.set_ylabel("Predicted mpg")
    ax.legend(loc="upper left")
    st.pyplot(fig, width=620)

    st.subheader("Residuals vs actual mpg")
    fig, ax = new_fig(5.6, 3.2)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.scatter(y_val, resid, s=28, color=ORANGE, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Actual mpg"); ax.set_ylabel("Residual (actual - predicted)")
    st.pyplot(fig, width=620)
    st.write("Pattern: residuals climb from negative to positive as mpg rises. The model **under-predicts "
             "very efficient cars** and over-predicts mid-range ones. That's what you'd expect if mpg "
             "falls off with weight along a curve rather than a straight line.")

    st.subheader("Biggest misses")
    worst = (X_val.assign(actual_mpg=y_val.values, predicted_mpg=p_val, residual=resid)
             .iloc[np.argsort(-np.abs(resid))[:6]])
    st.dataframe(worst[["name", "weight", "horsepower", "model_year", "origin",
                        "actual_mpg", "predicted_mpg", "residual"]]
                 .style.format({"horsepower": "{:.0f}", "actual_mpg": "{:.1f}",
                                "predicted_mpg": "{:.1f}", "residual": "{:+.1f}"}), hide_index=True)
    st.markdown(
        f"<span style='color:{RED}'>●</span> **Failure example:** the *vw dasher (diesel)* gets 43.4 mpg but "
        "the model predicts about 32.5. The dataset has no fuel-type column, so the model can't know it's a "
        "diesel. **How to check:** look for 'diesel' in the car names and compare their residuals with the rest.",
        unsafe_allow_html=True)

with tab_about:
    st.markdown(f"""
**Question.** Given a car's specs, how many miles per gallon will it get? A number is useful here
because buyers and planners compare running cost and range on a continuous scale, not as categories.

**Target:** `mpg` (number). **Features:** cylinders, displacement, horsepower, weight, acceleration,
model year, origin.

**Split.** 398 cars → 60% train ({len(splits['train'][1])}), 20% validation ({len(splits['val'][1])}),
20% test ({len(splits['test'][1])}), random seed 42. The split happens first; the median imputer
(6 cars lack horsepower), scaler and one-hot encoder sit inside a pipeline, so they are fitted on
training rows only. No information from validation or test leaks into training.

**Limitations.**
- Cars from 1970-1982 only, mostly US models. Predictions for modern cars, hybrids or EVs would be meaningless.
- No fuel type, transmission or aerodynamics, which is why diesels are badly missed.
- The weight→mpg relationship is curved, so a straight-line model has a built-in bias.
- 80 cars per evaluation split, so metrics move by a few tenths with a different random seed.

**Source:** Auto MPG dataset (UCI Machine Learning Repository), via the seaborn-data copy.
""")
