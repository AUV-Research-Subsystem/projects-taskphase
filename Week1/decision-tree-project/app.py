import pandas as pd
import streamlit as st

from flight_model import DEPTHS, FEATURES, explain_prediction, run_experiment


st.set_page_config(page_title="Can my flight make up time?", page_icon="✈️", layout="wide")


@st.cache_resource
def load_experiment():
    return run_experiment()


def delay_label(delay):
    minutes = round(delay)
    if minutes == 0:
        return "On time"
    return f"{abs(minutes):,} min {'late' if minutes > 0 else 'early'}"


st.title("Can my flight make up time?")
st.write(
    "Once a flight leaves, estimate how early or late it will reach its destination. "
    "The model uses historical flights from New York City."
)
with st.spinner("Training trees at different depths…"):
    study = load_experiment()

train = study.splits["Train"]
flight, result = st.columns([1, 1], gap="large")
with flight:
    st.subheader("Try a flight")
    origin = st.selectbox("Origin airport", sorted(train["origin"].unique()))
    destinations = sorted(train.loc[train["origin"] == origin, "dest"].unique())
    destination = st.selectbox(
        "Destination airport", destinations,
        index=destinations.index("LAX") if "LAX" in destinations else 0,
    )
    scheduled_hour = st.slider("Scheduled departure hour (local time)", 0, 23, 16)
    actual_delay = st.number_input(
        "Departure delay (minutes; negative if early)",
        int(train["dep_delay"].min()), int(train["dep_delay"].max()), 30,
    )

with result:
    st.subheader("Change the decision tree")
    depth = st.slider("Maximum tree depth", min(DEPTHS), max(DEPTHS), study.selected_depth)
    scenario = pd.DataFrame(
        [[actual_delay, scheduled_hour, origin, destination]], columns=FEATURES
    )
    predicted, questions, sample_count = explain_prediction(study, depth, scenario)
    estimate, baseline = st.columns(2)
    estimate.metric("Tree estimate", delay_label(predicted))
    baseline.metric("Carry-over baseline", delay_label(actual_delay))
    st.caption(
        f"The tree averages arrival delay across {sample_count:,} training flights "
        "that landed in this leaf."
    )
    st.write("**First splits for this flight**")
    st.dataframe(
        pd.DataFrame(questions, columns=["Question", "This flight"]),
        hide_index=True, width="stretch",
    )

st.header("How does depth affect accuracy?")
scores = study.depth_scores
chosen = scores.loc[scores["Depth"] == depth].iloc[0]
st.line_chart(
    scores, x="Depth", y=["Training MAE", "Validation MAE", "Baseline validation MAE"],
    x_label="Maximum tree depth", y_label="Mean absolute error (minutes)", height=270,
)
st.write(
    f"**Depth {depth}** · Training MAE {chosen['Training MAE']:.1f} min · "
    f"Validation MAE {chosen['Validation MAE']:.1f} min · "
    f"Validation RMSE {chosen['Validation RMSE']:.1f} min · {int(chosen['Leaves']):,} leaves"
)
st.caption(
    "Shallow trees group more flights together. If training error keeps falling while "
    "validation error rises, the extra splits are overfitting."
)

with st.expander("Held-out test results and largest miss"):
    st.write(f"**Fixed test depth: {study.selected_depth}**, chosen by lowest validation MAE.")
    st.caption("Training: January–August. Validation: September–October. Test: November–December.")
    st.dataframe(study.test_results.round(2), width="stretch")
    worst = study.test_errors.loc[study.test_errors["absolute_error"].idxmax()]
    st.write(
        f"**{worst['carrier']} {worst['flight']} · {worst['origin']} → {worst['dest']} · "
        f"{worst['date']:%b %d, %Y}**"
    )
    st.write(
        f"It departed **{delay_label(worst['dep_delay'])}**. The model predicted "
        f"**{delay_label(worst['predicted'])}** at arrival, and it actually arrived "
        f"**{delay_label(worst['arr_delay'])}**."
    )
    st.caption(
        "The model has no weather or diversion information. It uses completed flights "
        "with recorded departure and arrival delays from 2013."
    )
