import pandas as pd
import streamlit as st

from hotel_model import FEATURES, TARGET, classify, error_examples, evaluate, run_experiment


st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨", layout="wide")


@st.cache_resource
def load_experiment():
    return run_experiment()


study = load_experiment()
st.title("Hotel Cancellation Risk")
st.write(
    "Estimate whether a booking will be canceled or become a no-show. "
    "Try a lower threshold to flag more bookings for follow-up."
)

booking, decision = st.columns([1, 1], gap="large")
with booking:
    st.subheader("Try a booking")
    hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
    channel = st.selectbox(
        "Booking channel", ["TA/TO", "Direct", "Corporate", "GDS"],
        format_func={
            "TA/TO": "Travel agent or tour operator", "Direct": "Direct",
            "Corporate": "Corporate", "GDS": "Global distribution system",
        }.__getitem__,
    )
    lead_days = st.number_input("Days booked in advance", 0, 737, 90)
    nights = st.number_input("Nights booked", 0, 69, 3)
    repeated = st.checkbox("Returning guest")

scenario = pd.DataFrame(
    [[lead_days, nights, int(repeated), hotel, channel]], columns=FEATURES
)
probability = study.model.predict_proba(scenario)[0, 1]

with decision:
    st.subheader("Set the follow-up threshold")
    threshold = st.slider(
        "Flag at or above this probability (%)", 5, 95, round(study.threshold * 100), 5
    ) / 100
    st.metric("Estimated cancellation or no-show probability", f"{probability:.1%}")
    st.write("**Flag for follow-up**" if probability >= threshold else "**No flag**")
    st.caption("Moving the threshold changes the flag. The probability stays the same.")

st.header("What does the threshold change?")
validation = study.validation
flags = classify(validation["Probability"], threshold)
live = evaluate(validation[TARGET], flags)
summary = st.columns(4)
for column, label in zip(summary, ["Precision", "Recall", "F1", "Accuracy"]):
    column.metric(label, f"{live.metrics[label]:.1%}")
st.caption(f"{flags.sum():,} of {len(flags):,} validation bookings flagged.")
st.dataframe(live.matrix, width="stretch")
st.caption(
    "Precision is the share of flags that were cancellations or no-shows. Recall is "
    "the share of all cancellations or no-shows the model caught. An always-keep "
    f"baseline has {study.validation_baseline.metrics['Accuracy']:.1%} validation accuracy "
    "and catches none."
)

with st.expander("Held-out test results and examples"):
    st.write(f"Fixed test threshold: **{study.threshold:.0%}**, selected by validation F1.")
    st.caption(
        "Split by scheduled arrival: train before January 2017, validate January–April, "
        "and test May–August 2017. Moving the slider leaves these results fixed."
    )
    results = pd.DataFrame(
        [study.test_baseline.metrics, study.test_model.metrics],
        index=["Always keep", "Logistic regression"],
    )
    st.dataframe(results.style.format("{:.1%}"), width="stretch")
    left, right = st.columns(2)
    left.write("**Baseline test confusion matrix**")
    left.dataframe(study.test_baseline.matrix, width="stretch")
    right.write("**Logistic regression test confusion matrix**")
    right.dataframe(study.test_model.matrix, width="stretch")
    st.write("**Examples the model got wrong**")
    examples = error_examples(study.test)[
        ["Error", "hotel", "lead_time", "stay_nights", "distribution_channel", "Probability"]
    ].rename(columns={
        "hotel": "Hotel", "lead_time": "Lead days", "stay_nights": "Nights",
        "distribution_channel": "Channel",
    })
    st.dataframe(examples.style.format({"Probability": "{:.1%}"}), hide_index=True, width="stretch")
    st.caption(
        "The data comes from two hotels in 2015–2017. The model does not know why a guest "
        "canceled or whether these probabilities apply at another hotel."
    )
