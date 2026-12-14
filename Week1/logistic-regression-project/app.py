import re
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

st.set_page_config(page_title="Spam Detector", layout="wide")
st.title("Spam Email Detector (Logistic Regression)")
st.write("Classifies emails from the Spambase dataset as spam (1) or not spam (0).")

# Word and character lists from the Spambase feature definitions (spambase.names)
WORDS = ["make", "address", "all", "3d", "our", "over", "remove", "internet", "order", "mail",
         "receive", "will", "people", "report", "addresses", "free", "business", "email", "you",
         "credit", "your", "font", "000", "money", "hp", "hpl", "george", "650", "lab", "labs",
         "telnet", "857", "data", "415", "85", "technology", "1999", "parts", "pm", "direct", "cs",
         "meeting", "original", "project", "re", "edu", "table", "conference"]
CHARS = [";", "(", "[", "!", "$", "#"]


@st.cache_resource
def load_and_train():
    path = Path(__file__).parent / "spambase.data"
    df = pd.read_csv(path, header=None)
    df = df.rename(columns={df.columns[-1]: "label"})
    X = df.drop(columns="label").rename(columns=lambda c: f"f{c}")
    y = df["label"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    return model, X_val, y_val, X_test, y_test


def email_to_features(text):
    """Convert raw email text into the 57 Spambase features."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    total_words = max(len(words), 1)
    feats = [100 * words.count(w) / total_words for w in WORDS]

    total_chars = max(len(text), 1)
    feats += [100 * text.count(c) / total_chars for c in CHARS]

    runs = [len(m) for m in re.findall(r"[A-Z]+", text)]
    if runs:
        feats += [sum(runs) / len(runs), max(runs), sum(runs)]
    else:
        feats += [0, 0, 0]
    return feats


def show_metrics(X, y, threshold):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y, pred)

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Confusion matrix** (rows = actual, columns = predicted)")
        st.dataframe(pd.DataFrame(
            cm,
            index=["Actual: not spam", "Actual: spam"],
            columns=["Predicted: not spam", "Predicted: spam"],
        ))
    with col2:
        st.metric("Accuracy", f"{accuracy_score(y, pred):.3f}")
        st.metric("Precision", f"{precision_score(y, pred):.3f}")
        st.metric("Recall", f"{recall_score(y, pred):.3f}")
        st.metric("F1", f"{f1_score(y, pred):.3f}")
    return proba, pred


model, X_val, y_val, X_test, y_test = load_and_train()

# Sidebar: threshold control
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Spam threshold", 0.05, 0.95, 0.5, 0.05)
st.sidebar.caption("Lower = catch more spam but flag more real emails. Higher = the opposite.")

# Check a new email
st.subheader("Check an email")
with st.form("email_form"):
    email_text = st.text_area(
        "Paste an email here",
        height=200,
        placeholder="Example: Congratulations! Claim your FREE money now!!!",
    )
    submitted = st.form_submit_button("Check")

if submitted:
    if not email_text.strip():
        st.warning("Please paste some email text first.")
    else:
        features = pd.DataFrame([email_to_features(email_text)], columns=X_val.columns)
        spam_prob = model.predict_proba(features)[:, 1][0]
        label = "SPAM" if spam_prob >= threshold else "NOT SPAM"

        if label == "SPAM":
            st.error(f"Prediction: {label}")
        else:
            st.success(f"Prediction: {label}")
        st.write(f"Spam probability: {spam_prob:.2f} (threshold {threshold:.2f})")
        st.caption("The model was trained on 1999 emails and uses approximate feature extraction, "
                   "so treat this as a learning demo, not a reliable spam filter.")

# Validation results: used to explore thresholds
st.subheader("Validation results (use this to explore thresholds)")
val_proba, val_pred = show_metrics(X_val, y_val, threshold)

# Mistakes on validation
st.subheader("Mistakes on validation emails")
errors = X_val.copy()
errors["actual"] = y_val
errors["spam_probability"] = val_proba
errors["predicted"] = val_pred
wrong = errors[errors["actual"] != errors["predicted"]].copy()
wrong["distance_from_threshold"] = (wrong["spam_probability"] - threshold).abs()
st.write(f"{len(wrong)} wrong predictions at threshold {threshold:.2f}. "
         "The 10 mistakes the model was most confident about:")
st.dataframe(wrong.sort_values("distance_from_threshold", ascending=False).head(10))

# Final test set: fixed threshold, not affected by the slider
st.subheader("Final test set (threshold fixed at 0.5, checked once)")
show_metrics(X_test, y_test, 0.5)