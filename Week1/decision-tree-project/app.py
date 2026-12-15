import matplotlib
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

from model import (CLASSES, FEATURES, baseline, choose_depth, depth_curve,
                   fit_tree, load_data, scores, split, wrong_examples)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.set_page_config(page_title="Penguin Species Tree", page_icon="🐧")


@st.cache_data
def setup():
    X, y = load_data()
    parts = split(X, y)
    curve = depth_curve(parts[0], parts[3], parts[1], parts[4])
    return parts, curve


(X_tr, X_val, X_te, y_tr, y_val, y_te), curve = setup()
chosen = choose_depth(curve)
base = baseline(X_tr, y_tr)

st.title("🐧 Penguin Species Classifier (Decision Tree)")
st.write("**Question:** can we tell a penguin's species (Adelie, Chinstrap or Gentoo) from its bill, "
         "flipper, body mass and sex? Move the depth slider to see how tree complexity changes "
         "training versus validation accuracy.")

depth = st.slider("Maximum tree depth", 1, 12, 3)
tree = fit_tree(X_tr, y_tr, depth)
tr_acc = scores(y_tr, tree.predict(X_tr))["accuracy"]
val = scores(y_val, tree.predict(X_val))

c = st.columns(3)
c[0].metric("Training accuracy", f"{tr_acc:.3f}")
c[1].metric("Validation accuracy", f"{val['accuracy']:.3f}")
c[2].metric("Validation macro-F1", f"{val['macro_f1']:.3f}")

gap = tr_acc - val["accuracy"]
if val["accuracy"] < curve["validation accuracy"].max() - 0.05:
    st.warning("Both scores are low: the tree is too simple and is **underfitting**.")
elif gap > 0.05:
    st.warning("Training is much higher than validation: the tree is **overfitting**.")
else:
    st.success("Training and validation are close and both high: a reasonable fit.")

st.subheader("Training vs validation accuracy by depth")
st.line_chart(curve)
base_val = scores(y_val, base.predict(X_val))["accuracy"]
st.write(f"**Baseline** (always predict the most common species): validation accuracy {base_val:.3f}.")

st.subheader("Confusion matrix (validation; rows = actual, columns = predicted)")
st.table(pd.DataFrame(val["cm"], index=[f"actual {c}" for c in CLASSES],
                      columns=[f"pred {c}" for c in CLASSES]))

st.subheader("Mistakes the tree makes (validation)")
wr = wrong_examples(X_val, y_val, tree.predict(X_val))
st.dataframe(wr) if len(wr) else st.write("None at this depth.")

with st.expander("See the tree"):
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(tree, feature_names=FEATURES, class_names=CLASSES, filled=True, ax=ax, fontsize=7)
    st.pyplot(fig)

st.subheader("Final test result")
st.write(f"Depth chosen **using validation data only** (the simplest tree within 0.01 of the best "
         f"validation accuracy): **{chosen}**. The test set is scored once, with that fixed depth.")
final = fit_tree(X_tr, y_tr, chosen)
t = scores(y_te, final.predict(X_te))
b = scores(y_te, base.predict(X_te))
st.table(pd.DataFrame({"Decision tree": [t["accuracy"], t["macro_f1"]],
                       "Baseline": [b["accuracy"], b["macro_f1"]]},
                      index=["accuracy", "macro-F1"]).round(3))
st.markdown("**Limitations:** only ~333 penguins from three islands in Antarctica, so this says nothing "
            "about other populations. The species are fairly easy to separate, so overfitting is mild here.")
