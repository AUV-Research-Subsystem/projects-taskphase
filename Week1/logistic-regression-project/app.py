# streamlit run app.py
import numpy as np
import pandas as pd
import streamlit as st

from charts import BLUE, INK, INK2, ORANGE, RED, new_fig
from model import MIN_RECALL, build, metrics_at

st.set_page_config(page_title="Mine or Rock? - Logistic Regression", layout="centered")


@st.cache_resource
def get_everything():
    return build()


df, splits, baseline, model, best_C, cv_table, probs, chosen_t = get_everything()
X_val, y_val = splits["val"]
p_val = probs["val"]

st.title("Mine or rock? Classifying sonar echoes")
st.caption("Logistic regression on the UCI Sonar dataset: 208 echoes bounced off metal cylinders (mines) "
           "or rocks, each described by energy in 60 frequency bands.")

threshold = st.slider("Classification threshold: call it a **mine** when P(mine) ≥ threshold",
                      0.05, 0.95, 0.50, 0.01)
st.caption(f"Everything below uses the **validation** echoes (n={len(y_val)}). "
           f"The threshold chosen for the final test was {chosen_t:.2f} (see 'Model choice & test').")

tab_thr, tab_echo, tab_test, tab_about = st.tabs(
    ["Threshold explorer", "Inspect an echo", "Model choice & test", "Data & limits"])


def plot_confusion(cm, title):
    fig, ax = new_fig(3.6, 3.2)
    ax.grid(False)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    names = [["True rock (TN)", "False alarm (FP)"], ["Missed mine (FN)", "Found mine (TP)"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.55
            ax.text(j, i, f"{cm[i, j]}\n{names[i][j]}", ha="center", va="center", fontsize=8.5,
                    color="white" if dark else INK)
    ax.set_xticks([0, 1], ["Predicted rock", "Predicted mine"])
    ax.set_yticks([0, 1], ["Actual rock", "Actual mine"])
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


with tab_thr:
    m = metrics_at(y_val, p_val, threshold)
    b = metrics_at(y_val, baseline.predict(X_val).astype(float), 0.5)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.2f}")
    c2.metric("Precision", f"{m['precision']:.2f}")
    c3.metric("Recall", f"{m['recall']:.2f}")
    c4.metric("F1", f"{m['F1']:.2f}")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.pyplot(plot_confusion(m["cm"], f"Logistic @ {threshold:.2f}"), width=360)
    with col_b:
        st.pyplot(plot_confusion(b["cm"], "Baseline: always 'mine'"), width=360)

    st.markdown(
        f"**Baseline** (predict the most common class, 'mine', every time): accuracy {b['accuracy']:.2f}, "
        f"precision {b['precision']:.2f}, recall {b['recall']:.2f}, F1 {b['F1']:.2f}. Its recall is perfect "
        "only because it never says 'rock'. That's why recall alone, or accuracy alone, can mislead.")

    st.subheader("Predicted probabilities")
    fig, ax = new_fig(6.0, 2.4)
    rng = np.random.default_rng(0)
    for cls, ypos, color, name in [(0, 0, BLUE, "Actual rock"), (1, 1, ORANGE, "Actual mine")]:
        pv = p_val[y_val.values == cls]
        ax.scatter(pv, ypos + rng.uniform(-0.18, 0.18, len(pv)), s=42, color=color,
                   edgecolor="white", linewidth=1, label=name, zorder=3)
    ax.axvline(threshold, color=INK, linewidth=1.5, linestyle="--", zorder=2)
    ax.text(threshold, 1.55, f"threshold {threshold:.2f}", color=INK, fontsize=8, ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
    ax.set_yticks([0, 1], ["Actual rock", "Actual mine"])
    ax.set_ylim(-0.5, 1.75); ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Model's P(mine) before the threshold is applied  (one dot = one validation echo)")
    ax.text(0.99, -0.42, "right of the line → called 'mine'", ha="right", fontsize=7.5, color=INK2)
    st.pyplot(fig, width=620)
    st.write("Orange dots left of the line are missed mines; blue dots right of it are false alarms. Move the slider left and more echoes get called 'mine': recall rises, false alarms rise, precision "
             "falls. Move it right and the opposite happens. The model's probabilities don't change, only "
             "where you cut them.")

    st.subheader("Precision and recall across thresholds")
    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = pd.DataFrame([{"t": t, **{k: v for k, v in metrics_at(y_val, p_val, t).items() if k != "cm"}}
                          for t in ts])
    fig, ax = new_fig(6.0, 2.8)
    ax.plot(curve.t, curve.precision, color=BLUE, label="Precision")
    ax.plot(curve.t, curve.recall, color=ORANGE, label="Recall")
    ax.axvline(threshold, color=INK2, linewidth=1, linestyle="--")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Threshold"); ax.set_ylabel("Score (validation)")
    ax.legend(loc="lower left", ncol=2)
    st.pyplot(fig, width=620)

with tab_echo:
    pred_val = (p_val >= threshold).astype(int)
    table = pd.DataFrame({
        "echo id": X_val.index,
        "actual": np.where(y_val.values == 1, "mine", "rock"),
        "P(mine)": p_val,
        "predicted": np.where(pred_val == 1, "mine", "rock"),
    })
    table["correct"] = table.actual == table.predicted
    wrong = table[~table.correct].sort_values("P(mine)")

    st.subheader(f"Wrong at threshold {threshold:.2f}: {len(wrong)} of {len(table)} validation echoes")
    st.dataframe(wrong.drop(columns="correct").style.format({"P(mine)": "{:.2f}"}), hide_index=True)

    options = table["echo id"].tolist()
    default = int(wrong["echo id"].iloc[0]) if len(wrong) else options[0]
    pick = st.selectbox("Pick a validation echo to inspect (wrong ones are listed above)", options,
                        index=options.index(default))
    row = table[table["echo id"] == pick].iloc[0]
    verdict = "✅ correct" if row.correct else "❌ wrong"
    st.markdown(f"Actual **{row.actual}**, P(mine) = **{row['P(mine)']:.2f}**, predicted "
                f"**{row.predicted}** → {verdict}")

    X_train, y_train = splits["train"]
    fig, ax = new_fig(6.2, 3.0)
    bands = np.arange(1, 61)
    ax.plot(bands, X_train[y_train == 1].mean().values, color=ORANGE, linewidth=1.5, linestyle="--",
            label="Average mine (train)")
    ax.plot(bands, X_train[y_train == 0].mean().values, color=INK2, linewidth=1.5, linestyle=":",
            label="Average rock (train)")
    ax.plot(bands, X_val.loc[pick].values, color=BLUE, linewidth=2, label=f"Echo {pick}")
    ax.set_xlabel("Frequency band (1 = low, 60 = high)"); ax.set_ylabel("Energy (0-1)")
    ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig, width=640)
    scaler, lr = model.named_steps["scale"], model.named_steps["model"]
    # contribution of each band = weight * scaled value
    z = (X_val.loc[pick].values - scaler.mean_) / scaler.scale_
    contrib = pd.Series(lr.coef_[0] * z, index=X_val.columns).sort_values()
    st.markdown("**Why did the model say that?** Each band adds *weight × scaled value* to the score "
                f"(intercept {lr.intercept_[0]:+.2f}); the sum goes through the sigmoid to give P(mine).")
    cc1, cc2 = st.columns(2)
    cc1.write("Pushes toward **rock**")
    cc1.dataframe(contrib.head(5).rename("contribution").to_frame().style.format("{:+.2f}"))
    cc2.write("Pushes toward **mine**")
    cc2.dataframe(contrib.tail(5)[::-1].rename("contribution").to_frame().style.format("{:+.2f}"))
    st.caption("High bands (50-60) are nearly silent for every echo, but scaling stretches their tiny "
               "differences to the same size as the strong bands, so noise there can swing a prediction.")

    st.write("The average mine and rock profiles overlap heavily. Individual echoes are much spikier than either "
             "average, so an echo whose peaks land where the other class is usually stronger can fool the model.")

with tab_test:
    st.subheader("1 · Regularization chosen by cross-validation (training set only)")
    st.write("With 60 features and 124 training echoes, an unregularized model memorizes the training set. "
             "Smaller C = stronger regularization. C was picked by 5-fold cross-validation inside the "
             "training set, leaving validation untouched.")
    st.dataframe(cv_table.style.format({"C": "{:g}", "mean CV F1": "{:.3f}", "std": "{:.3f}"}),
                 hide_index=True)
    st.success(f"Chosen C = {best_C:g}")

    st.subheader("2 · Threshold chosen on validation")
    st.write(f"Missing a mine is far more dangerous than a false alarm, so the rule was: **the highest "
             f"threshold that still finds at least {MIN_RECALL:.0%} of validation mines**. Result: "
             f"**{chosen_t:.2f}**.")

    st.subheader("3 · Test set, evaluated once")
    X_test, y_test = splits["test"]
    mt = metrics_at(y_test, probs["test"], chosen_t)
    m5 = metrics_at(y_test, probs["test"], 0.5)
    bt = metrics_at(y_test, baseline.predict(X_test).astype(float), 0.5)
    res = pd.DataFrame([
        {"model": "Baseline (always 'mine')", **{k: v for k, v in bt.items() if k != "cm"}},
        {"model": f"Logistic @ {chosen_t:.2f} (chosen)", **{k: v for k, v in mt.items() if k != "cm"}},
        {"model": "Logistic @ 0.50 (for reference only)", **{k: v for k, v in m5.items() if k != "cm"}},
    ])
    st.dataframe(res.style.format({c: "{:.3f}" for c in ["accuracy", "precision", "recall", "F1"]}),
                 hide_index=True)
    st.pyplot(plot_confusion(mt["cm"], f"Test set, logistic @ {chosen_t:.2f}"), width=360)
    st.caption("The 0.50 row is shown for comparison only. It wasn't used to pick anything, and the test set "
               "was never used to tune C or the threshold.")

    tr = metrics_at(splits["train"][1], probs["train"], chosen_t)
    st.write(f"Train F1 {tr['F1']:.2f} vs validation F1 "
             f"{metrics_at(y_val, p_val, chosen_t)['F1']:.2f} vs test F1 {mt['F1']:.2f}. Some gap remains "
             "between train and new data, which is expected with this few examples.")

with tab_about:
    st.markdown(f"""
**Question.** An underwater vehicle's sonar gets an echo. Is it a mine (metal cylinder) or a rock? A
**probability** is more useful than a yes/no because the operator can choose how cautious to be: a
lower threshold catches more mines at the cost of more false alarms.

**Class label:** `label` (M = mine → 1, R = rock → 0). **Features:** 60 numbers, each the energy
returned in one frequency band (0-1).

**Split.** Stratified 60/20/20 (124 / 42 / 42 echoes), seed 42. The scaler is inside a pipeline, so it's
fitted on training rows only. C is chosen by cross-validation on the training set, the threshold on
validation, and the test set is used once.

**Limitations.**
- Only 208 echoes. One echo changes validation/test recall by about 4-5 percentage points, so the
  numbers are noisy.
- Collected in a lab setting (Gorman & Sejnowski, 1988) from one kind of metal cylinder and rocks.
  Real seabeds, other mine shapes, sediment and clutter aren't represented.
- Logistic regression draws one straight boundary in 60-D space; any non-linear echo patterns are missed.
- Echoes from the same object at different angles may sit in different splits, which could flatter results.

**Source:** UCI Machine Learning Repository, "Connectionist Bench (Sonar, Mines vs. Rocks)".
""")
