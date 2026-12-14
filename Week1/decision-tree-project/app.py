# streamlit run app.py
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import export_text, plot_tree

from charts import BLUE, INK, INK2, ORANGE, new_fig
from model import DEPTHS, build, feature_names, make_tree, reg_metrics

st.set_page_config(page_title="Insurance Cost Tree - Decision Tree", layout="centered")


@st.cache_resource
def get_everything():
    return build()


@st.cache_resource
def tree_at(depth, leaf):
    return make_tree(depth, leaf).fit(*splits["train"])


df, splits, base, base_m, curve, best_depth, final, test = get_everything()
X_train, y_train = splits["train"]
X_val, y_val = splits["val"]

st.title("What will this person's health insurance cost?")
st.caption("Decision tree regression on the US medical insurance dataset (1,338 people, yearly charges in USD).")

c1, c2 = st.columns([2, 1])
depth = c1.slider("Tree depth (max questions asked before a prediction)", 1, 15, 3)
leaf = c2.select_slider("Min people per leaf", options=[1, 5, 10, 20, 50], value=1)
model = tree_at(depth, leaf)
tr = reg_metrics(y_train, model.predict(X_train))
va = reg_metrics(y_val, model.predict(X_val))

tab_cx, tab_tree, tab_fail, tab_test, tab_about = st.tabs(
    ["Complexity explorer", "Inside the tree", "Where it fails", "Model choice & test", "Data & limits"])

with tab_cx:
    m1, m2, m3 = st.columns(3)
    m1.metric("Train MAE", f"${tr['MAE']:,.0f}")
    m2.metric("Validation MAE", f"${va['MAE']:,.0f}")
    m3.metric("Gap (val - train)", f"${va['MAE'] - tr['MAE']:,.0f}")
    st.caption(f"Baseline (always predict the training mean, ${y_train.mean():,.0f}): "
               f"validation MAE ${base_m['val']['MAE']:,.0f}.")

    if depth <= 2:
        st.warning(f"**Underfitting.** At depth {depth} the tree can only ask {depth} question(s). Train and "
                   "validation errors are both high and close together: the model is too simple to capture "
                   "how age, smoking and BMI combine.")
    elif va["MAE"] - tr["MAE"] > 1500:
        st.error(f"**Overfitting.** Training error keeps falling (${tr['MAE']:,.0f}) but validation error has "
                 f"gone up to ${va['MAE']:,.0f}. The extra splits are memorizing individual training people, "
                 "not learning patterns that carry over to new people.")
    else:
        st.success("**About right.** Validation error is near its lowest and the train/validation gap is "
                   "moderate.")

    st.subheader("Error vs tree depth")
    c = curve if leaf == 1 else None
    if c is None:
        from model import depth_curve
        c = depth_curve(splits, leaf)
    fig, ax = new_fig(6.0, 3.2)
    trc, vac = c[c.split == "train"], c[c.split == "val"]
    ax.plot(trc.depth, trc.MAE, color=BLUE, marker="o", markersize=4, label="Train")
    ax.plot(vac.depth, vac.MAE, color=ORANGE, marker="o", markersize=4, label="Validation")
    ax.axhline(base_m["val"]["MAE"], color=INK2, linewidth=1, linestyle=":")
    ax.text(15, base_m["val"]["MAE"] + 200, "baseline (validation)", ha="right", va="bottom", fontsize=7.5,
            color=INK2)
    ax.axvline(depth, color=INK, linewidth=1, linestyle="--")
    ax.set_xlabel("Max depth"); ax.set_ylabel("MAE (USD)")
    ax.set_xticks(DEPTHS)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
    ax.set_ylim(0, base_m["val"]["MAE"] * 1.15)
    ax.legend(loc="center right")
    st.pyplot(fig, width=620)
    st.write("Shallow trees: both lines high (underfit). Around depth 3-5 validation error bottoms out. Deeper "
             "trees drive training error toward zero while validation error climbs (overfit). Raising "
             "'min people per leaf' is another way to limit complexity; try 20 and watch the gap shrink.")

with tab_tree:
    names = feature_names(model)
    tree = model.named_steps["tree"]
    st.write(f"This tree has **{tree.get_n_leaves()} leaves**. Each leaf predicts the average charge of the "
             "training people who land in it.")
    if depth <= 3:
        fig, ax = new_fig(9, 4.6 if depth == 3 else 3.4)
        ax.grid(False)
        plot_tree(tree, feature_names=names, filled=False, impurity=False, rounded=True, precision=1,
                  fontsize=7, ax=ax, proportion=False)
        st.pyplot(fig)
    else:
        st.caption("Too many leaves to draw clearly; showing the rules as text.")
        st.code(export_text(tree, feature_names=names, decimals=1, max_depth=6)[:6000], language="text")

    st.subheader("Follow one person through the tree")
    p1, p2, p3 = st.columns(3)
    age = p1.slider("Age", 18, 64, 40)
    bmi = p2.slider("BMI", 16.0, 53.0, 28.0, 0.5)
    children = p3.slider("Children", 0, 5, 1)
    p4, p5, p6 = st.columns(3)
    smoker = p4.radio("Smoker", ["no", "yes"], horizontal=True)
    sex = p5.radio("Sex", ["female", "male"], horizontal=True)
    region = p6.selectbox("Region", sorted(df.region.unique()))
    person = pd.DataFrame([{"age": age, "bmi": bmi, "children": children, "sex": sex, "smoker": smoker,
                            "region": region}])
    st.metric("Predicted yearly charges", f"${model.predict(person)[0]:,.0f}")

    Xt = model.named_steps["prep"].transform(person)
    node_ids = tree.decision_path(Xt).indices
    steps = []
    for nid in node_ids:
        f = tree.tree_.feature[nid]
        if f < 0:
            continue
        thr = tree.tree_.threshold[nid]
        val = Xt[0, f]
        fname = names[f]
        if fname in ("smoker_yes", "sex_male") or fname.startswith("region_"):
            steps.append(f"Is **{fname.replace('_', ' = ')}**? → {'yes' if val > thr else 'no'}")
        else:
            steps.append(f"Is **{fname}** ≤ {thr:.1f}? → {'yes' if val <= thr else 'no'} ({val:g})")
    st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))

with tab_fail:
    p_val = model.predict(X_val)
    resid = y_val.values - p_val
    st.subheader(f"Predicted vs actual at depth {depth} (validation)")
    fig, ax = new_fig(5.6, 3.8)
    top = max(y_val.max(), p_val.max()) * 1.05
    ax.plot([0, top], [0, top], color=INK2, linewidth=1, linestyle="--", label="Perfect prediction")
    smk = X_val.smoker.values == "yes"
    ax.scatter(y_val[~smk], p_val[~smk], s=22, color=BLUE, edgecolor="white", linewidth=0.6, label="Non-smoker")
    ax.scatter(y_val[smk], p_val[smk], s=22, color=ORANGE, edgecolor="white", linewidth=0.6, label="Smoker")
    ax.set_xlabel("Actual charges"); ax.set_ylabel("Predicted charges")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"${v / 1000:.0f}k")
    ax.legend(loc="upper left")
    st.pyplot(fig, width=620)
    st.write("Predictions sit on horizontal bands, one per leaf: a tree can only output as many distinct "
             "values as it has leaves. Points far to the right of their band are people charged much more "
             "than anyone similar in the training data.")

    st.subheader("Biggest misses")
    worst = X_val.assign(actual=y_val.values, predicted=p_val, error=resid).iloc[np.argsort(-np.abs(resid))[:8]]
    st.dataframe(worst.style.format({"bmi": "{:.1f}", "actual": "${:,.0f}", "predicted": "${:,.0f}",
                                     "error": lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"}), hide_index=True)
    st.markdown(
        "**Failure pattern:** most of the largest misses are **non-smokers billed roughly $20k-$37k** while a "
        "shallow tree predicts about $3k-$15k for them. Nothing in age, BMI, children, sex or region explains those bills. "
        "**Likely cause:** a medical event (surgery, chronic illness) that the dataset doesn't record. "
        "**How to check:** look at the training set's non-smokers with charges above $20k and see whether "
        "they share any feature. If they don't, more depth won't help; the model needs new information.")

with tab_test:
    st.subheader("Choosing the depth")
    val_tbl = curve.pivot(index="depth", columns="split", values="MAE").rename(
        columns={"train": "train MAE", "val": "validation MAE"})
    st.dataframe(val_tbl.style.format("${:,.0f}").highlight_min(subset=["validation MAE"], color="#cce3fd"))
    st.success(f"Depth with the lowest **validation** MAE: **{best_depth}** (min people per leaf = 1).")
    st.subheader("Test set, evaluated once")
    res = pd.DataFrame([
        {"model": "Baseline (mean)", **base_m["test"]},
        {"model": f"Decision tree, depth {best_depth}", **test},
    ])
    st.dataframe(res.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R2": "{:.3f}"}), hide_index=True)
    st.caption("The slider above is for exploring with validation data. The test score here always uses the "
               "depth chosen on validation and doesn't change when you move the slider.")

with tab_about:
    st.markdown(f"""
**Question.** Given someone's age, BMI, number of children, sex, smoking status and region, what will
their yearly medical insurance charges be? This is **regression** (target is a dollar amount).

**Target:** `charges` (USD). **Features:** age, bmi, children, sex, smoker, region.

**Split.** 60/20/20 → {len(y_train)} / {len(y_val)} / {len(splits['test'][1])} people, seed 42. One-hot
encoding is inside the pipeline (fitted on training rows). Depth is chosen on validation; the test set is
scored once.

**Metrics.** MAE (average miss in dollars) is the main metric. RMSE punishes the few very large misses
more. R² compares against always predicting the mean.

**Limitations.**
- Charges depend heavily on medical history, which isn't in the data, so some large errors are unavoidable.
- This is a sample (from Lantz, *Machine Learning with R*) built from US demographic statistics, not one
  insurer's real book. Don't treat the dollar amounts as real prices.
- A tree's predictions are step-shaped: two people just either side of a split (e.g. BMI 29.9 vs 30.1)
  get very different predictions.
- Using a model like this to set prices would raise fairness questions (e.g. sex and region as inputs).

**Source:** "Medical Cost Personal Datasets" (Kaggle / Lantz), via stedy/Machine-Learning-with-R-datasets.
""")
