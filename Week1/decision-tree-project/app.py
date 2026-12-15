import matplotlib
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

from model import (FEATURES, GENRES, GOOD_RATIO, MIN_REVIEWS, MissingData, baseline,
                   choose_depth, depth_curve, fit_tree, load_data, scores, split,
                   wrong_examples)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.set_page_config(page_title="Steam Game Success", page_icon="🎮")


@st.cache_data
def setup():
    X, y = load_data()
    parts = split(X, y)
    return y, parts, depth_curve(parts[0], parts[3], parts[1], parts[4])


try:
    y_all, (X_tr, X_val, X_te, y_tr, y_val, y_te), curve = setup()
except MissingData as e:
    st.error(str(e))
    st.stop()

chosen = choose_depth(curve)
base = baseline(X_tr, y_tr)

st.title("🎮 Steam Game Success Predictor (Decision Tree)")
st.write(f"**Question:** using only things known before launch (price, genres, platforms, achievements, "
         f"release date), can we predict whether a Steam game ends up *well reviewed*? Well reviewed = at "
         f"least {GOOD_RATIO:.0%} positive reviews, among games with at least {MIN_REVIEWS} reviews. "
         f"This could help a developer judge risk early.")
st.write(f"Class balance: **{y_all.mean():.0%}** of the {len(y_all):,} games are well reviewed.")

tab1, tab2, tab3 = st.tabs(["Depth explorer", "Try a game", "Final test result"])

with tab1:
    depth = st.slider("Maximum tree depth", 1, 15, 3)
    tree = fit_tree(X_tr, y_tr, depth)
    tr, va = scores(y_tr, tree.predict(X_tr)), scores(y_val, tree.predict(X_val))
    c = st.columns(4)
    c[0].metric("Train accuracy", f"{tr['accuracy']:.3f}")
    c[1].metric("Validation accuracy", f"{va['accuracy']:.3f}")
    c[2].metric("Validation precision", f"{va['precision']:.3f}")
    c[3].metric("Validation recall", f"{va['recall']:.3f}")
    gap = tr["accuracy"] - va["accuracy"]
    if gap > 0.05:
        st.warning("Training is much higher than validation: the tree is **overfitting** (memorising).")
    elif va["f1"] < curve["validation F1"].max() - 0.03:
        st.warning("Validation F1 is well below the best depth: the tree is probably **underfitting**.")
    else:
        st.success("Training and validation are close: a reasonable fit.")
    st.subheader("Accuracy and F1 by depth")
    st.line_chart(curve[["train accuracy", "validation accuracy"]])
    st.line_chart(curve[["train F1", "validation F1"]])
    b = scores(y_val, base.predict(X_val))
    st.write(f"**Baseline** (always predict the most common outcome): validation accuracy "
             f"{b['accuracy']:.3f}, F1 {b['f1']:.3f}.")
    st.write("Confusion matrix (validation; rows = actual, columns = predicted):")
    st.table(pd.DataFrame([[va["tn"], va["fp"]], [va["fn"], va["tp"]]],
                          index=["actual not", "actual well reviewed"],
                          columns=["pred not", "pred well reviewed"]))
    st.subheader("Mistakes (validation)")
    wr = wrong_examples(X_val, y_val, tree.predict(X_val))
    st.dataframe(wr) if len(wr) else st.write("None.")
    with st.expander("See the tree"):
        if depth <= 4:
            fig, ax = plt.subplots(figsize=(16, 7))
            plot_tree(tree, feature_names=FEATURES, class_names=["not", "well reviewed"],
                      filled=True, ax=ax, fontsize=6)
            st.pyplot(fig)
        else:
            st.write("Set depth to 4 or less to draw the tree.")

with tab2:
    final = fit_tree(X_tr, y_tr, chosen)
    c1, c2 = st.columns(2)
    price = c1.number_input("Price (£)", 0.0, 100.0, 9.99, 0.5)
    ach = c2.number_input("Achievements", 0, 500, 20)
    year = c1.slider("Release year", int(X_tr.release_year.min()), int(X_tr.release_year.max()), 2018)
    month = c2.slider("Release month", 1, 12, 6)
    genres = st.multiselect("Genres", GENRES, default=["Indie"])
    plats = st.multiselect("Platforms", ["windows", "mac", "linux"], default=["windows"])
    modes = st.multiselect("Modes", ["single_player", "multi_player"], default=["single_player"])
    age = st.selectbox("Required age", [0, 12, 16, 18])
    row = {f: 0 for f in FEATURES}
    row.update(price=price, achievements=ach, release_year=year, release_month=month, required_age=age)
    for p in plats + modes:
        row[p] = 1
    for g in genres:
        row["g_" + g] = 1
    prob = float(final.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
    st.metric("Chance of being well reviewed (tree estimate)", f"{prob:.0%}")
    st.caption("A tree gives coarse probabilities (the share of similar training games that were well reviewed).")

with tab3:
    st.write(f"Depth chosen **using validation data only** (the simplest tree within 0.005 of the best "
             f"validation F1): **{chosen}**. The test set is scored once, with that fixed depth.")
    final = fit_tree(X_tr, y_tr, chosen)
    t, bt = scores(y_te, final.predict(X_te)), scores(y_te, base.predict(X_te))
    st.table(pd.DataFrame({"Decision tree": [t[k] for k in ("accuracy", "precision", "recall", "f1")],
                           "Baseline": [bt[k] for k in ("accuracy", "precision", "recall", "f1")]},
                          index=["accuracy", "precision", "recall", "f1"]).round(3))
    st.table(pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]],
                          index=["actual not", "actual well reviewed"],
                          columns=["pred not", "pred well reviewed"]))
    st.markdown("**Limitations:** the data is an older snapshot of Steam, and game quality, marketing and "
                "community matter far more than these features, so expect only a modest improvement over "
                "the baseline. It says nothing about causes: e.g. a genre being linked to good reviews "
                "does not mean the genre makes a game good.")
