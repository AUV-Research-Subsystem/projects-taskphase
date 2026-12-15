import numpy as np
import pandas as pd
import streamlit as st

from model import (FEATURES, choose_threshold, fit_models, load_data, scores,
                   split, wrong_examples)

st.set_page_config(page_title="Tumour Classifier", page_icon="🩺")


@st.cache_resource
def setup():
    X, y = load_data()
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(X, y)
    clf, base = fit_models(X_tr, y_tr)
    return X, X_tr, X_val, X_te, y_tr, y_val, y_te, clf, base


X, X_tr, X_val, X_te, y_tr, y_val, y_te, clf, base = setup()
p_val = clf.predict_proba(X_val)[:, 1]
p_te = clf.predict_proba(X_te)[:, 1]
chosen = choose_threshold(y_val, p_val)

st.title("🩺 Tumour Classifier (Logistic Regression)")
st.caption("Educational demo on a public dataset. It is NOT medical advice or a diagnostic tool.")
st.write("**Question:** given measurements of a cell sample, how likely is the tumour malignant? "
         "A probability is more useful than a yes/no because the cut-off can be tuned: "
         "missing a malignant tumour is far worse than a false alarm.")

tab1, tab2, tab3 = st.tabs(["Try a prediction", "Threshold explorer", "Final test result"])

with tab1:
    st.write("Set the measurements:")
    vals = {}
    cols = st.columns(2)
    for i, f in enumerate(FEATURES):
        lo, hi = float(X[f].min()), float(X[f].max())
        vals[f] = cols[i % 2].slider(f, lo, hi, float(X[f].median()))
    prob = float(clf.predict_proba(pd.DataFrame([vals]))[0, 1])
    thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05, key="t1")
    st.metric("Probability malignant", f"{prob:.0%}")
    if prob >= thr:
        st.error(f"Predicted: malignant (probability {prob:.0%} ≥ threshold {thr:.2f})")
    else:
        st.success(f"Predicted: benign (probability {prob:.0%} < threshold {thr:.2f})")

with tab2:
    thr = st.slider("Threshold (validation data)", 0.05, 0.95, 0.5, 0.05, key="t2")
    s = scores(y_val, p_val, thr)
    base_s = scores(y_val, base.predict_proba(X_val)[:, 1], thr)
    c = st.columns(4)
    c[0].metric("Accuracy", f"{s['accuracy']:.2f}")
    c[1].metric("Precision", f"{s['precision']:.2f}")
    c[2].metric("Recall", f"{s['recall']:.2f}")
    c[3].metric("F1", f"{s['f1']:.2f}")
    st.write("Confusion matrix (rows = actual, columns = predicted):")
    st.table(pd.DataFrame([[s["tn"], s["fp"]], [s["fn"], s["tp"]]],
                          index=["actual benign", "actual malignant"],
                          columns=["predicted benign", "predicted malignant"]))
    st.write(f"**Baseline** (always predict the most common class, benign): accuracy "
             f"{base_s['accuracy']:.2f}, recall {base_s['recall']:.2f}. It looks OK on accuracy "
             "but never catches a single malignant case, which is why accuracy alone is not enough.")
    st.write("Lower threshold → more malignant predictions → higher recall, lower precision.")
    st.subheader("Examples the model got wrong (validation)")
    wr = wrong_examples(X_val, y_val, p_val, thr)
    st.dataframe(wr.round(2)) if len(wr) else st.write("None at this threshold.")

with tab3:
    st.write(f"Threshold chosen **using validation data only**: the highest one with recall ≥ 0.95 → **{chosen}**. "
             "The test set is evaluated once, here, with that fixed threshold.")
    s = scores(y_te, p_te, chosen)
    b = scores(y_te, base.predict_proba(X_te)[:, 1], chosen)
    st.table(pd.DataFrame({"Logistic regression": [s["accuracy"], s["precision"], s["recall"], s["f1"]],
                           "Baseline": [b["accuracy"], b["precision"], b["recall"], b["f1"]]},
                          index=["accuracy", "precision", "recall", "f1"]).round(2))
    st.table(pd.DataFrame([[s["tn"], s["fp"]], [s["fn"], s["tp"]]],
                          index=["actual benign", "actual malignant"],
                          columns=["predicted benign", "predicted malignant"]))
    st.markdown("**Limitations:** only ~570 samples from one source, six features, and no one outside this "
                "dataset's population was tested. A real diagnostic tool would need far more validation.")
