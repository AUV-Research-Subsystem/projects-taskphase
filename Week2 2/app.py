"""Week 2 · OpenCV Image Lab - one app, three tools.

    streamlit run app.py      (from the Week2/ folder)
"""
import importlib.util
import os
import re

import streamlit as st

W2 = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Week 2 · OpenCV Image Lab", layout="wide")


def load_app(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}.app", os.path.join(W2, folder, "app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p1 = load_app("project1-pixel-filter-studio")
p2 = load_app("project2-color-shape-detective")
p3 = load_app("project3-edge-feature-explorer")

st.title("Week 2 · OpenCV Image Lab")
st.caption("Pixels → filters → masks → edges, on a fixed sample of 16 raw underwater images from UIEB. "
           "None of these tools recognise objects; they measure and transform pixels.")

t1, t2, t3, t4, t5 = st.tabs(["1 · Pixel & Filter Studio", "2 · Color & Shape Detective",
                              "3 · Edge & Feature Explorer", "Failure cases", "Experiment Notes"])
with t1:
    p1.render()
with t2:
    p2.render()
with t3:
    p3.render()
with t4:
    shots = os.path.join(W2, "screenshots")
    for f, cap in [("p1_05_failure_cases.png", "Project 1 failures"),
                   ("p2_04_failure_cases.png", "Project 2 failures"),
                   ("p3_08_failure_low_contrast.png", "Project 3 failure"),
                   ("p3_03_blur_helps_and_hurts.png", "Project 3: blur erasing thin spines")]:
        st.subheader(cap)
        st.image(os.path.join(shots, f), width="stretch")
with t5:
    text = open(os.path.join(W2, "README.md"), encoding="utf-8").read()
    notes = text.split("<!-- notes-start -->", 1)[-1]
    # show figures inline: README uses ![caption](screenshots/x.png)
    parts = re.split(r"!\[([^\]]*)\]\((screenshots/[^)]+)\)", notes)
    for i in range(0, len(parts), 3):
        st.markdown(parts[i])
        if i + 2 < len(parts):
            st.image(os.path.join(W2, parts[i + 2]), caption=parts[i + 1], width="stretch")
