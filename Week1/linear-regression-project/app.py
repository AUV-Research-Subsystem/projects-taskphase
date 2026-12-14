import altair as alt
import pandas as pd
import streamlit as st

from model import FEATURES, WEATHER, run_experiment


st.set_page_config(page_title="Bike Rental Demand", page_icon="🚲", layout="wide")


@st.cache_resource
def load_experiment():
    return run_experiment()


study = load_experiment()
st.title("Bike Rental Demand")
st.write("Estimate a day's total Capital Bikeshare rentals from weather and the workday calendar.")

inputs, results = st.columns([3, 2], gap="large")
with inputs:
    temperature = st.slider("Average temperature (°C)", 2, 35, 20)
    humidity = st.slider("Average relative humidity (%)", 25, 95, 60)
    weather = st.selectbox("Weather", list(WEATHER), format_func=WEATHER.__getitem__)
    workday = st.checkbox("Working day (weekday and no holiday)", value=True)

scenario = pd.DataFrame([[temperature, humidity, int(workday), weather]], columns=FEATURES)
prediction = study.model.predict(scenario)[0]
baseline = study.baseline.predict(scenario)[0]
with results:
    st.metric("Estimated daily rentals", f"{prediction:,.0f}")
    st.metric("Training-average baseline", f"{baseline:,.0f}")
    st.caption("Historical estimate for the 2011–2012 Capital Bikeshare system.")

st.header("How well did it predict later dates?")
periods = [
    f"{name} ({len(frame)} days): {frame.dteday.min():%b %d, %Y}–{frame.dteday.max():%b %d, %Y}"
    for name, frame in study.splits.items()
]
st.caption("  ·  ".join(periods))
st.dataframe(study.scores.round({"MAE": 0, "RMSE": 0, "R²": 3}), hide_index=True)
st.caption("MAE and RMSE are in rentals. RMSE gives larger misses more weight.")

st.subheader("Test errors by date")
chart = (
    alt.Chart(study.test_errors)
    .mark_circle(size=55, opacity=0.8)
    .encode(
        x=alt.X("Date:T", title="Test date"),
        y=alt.Y("Residual:Q", title="Actual − predicted rentals"),
        color=alt.condition("datum.Residual < 0", alt.value("#bb611b"), alt.value("#167772")),
        tooltip=["Date:T", "Weather:N", "Actual:Q", alt.Tooltip("Predicted:Q", format=",.0f")],
    )
)
zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#818892").encode(y="zero:Q")
st.altair_chart((zero + chart).properties(height=250), width="stretch")
worst = study.test_errors.loc[study.test_errors["Residual"].abs().idxmax()]
st.write(
    f"**Largest miss — {worst['Date']:%b %d, %Y}.** The model estimated "
    f"{worst['Predicted']:,.0f} rentals and {worst['Actual']:,} were recorded."
)
st.caption("The model has no information about ridership growth, service disruptions, or special events.")
