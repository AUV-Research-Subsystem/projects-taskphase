"""Week 2 - OpenCV fundamentals: one app, three projects + failure cases + experiment notes."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("", "project1-pixel-filter-studio", "project2-color-shape-detective", "project3-edge-feature-explorer"):
    sys.path.insert(0, os.path.join(HERE, sub))

import streamlit as st

import color_shape_detective as p2
import edge_feature_explorer as p3
import failures
import pixel_filter_studio as p1
from common import pick_image

st.set_page_config(page_title="OpenCV Fundamentals - Week 2", layout="wide")
st.title("OpenCV Fundamentals: Week 2")
st.caption("Pixel & Filter Studio, Color & Shape Detective, Edge & Feature Explorer. "
           "Dataset: Kaggle UIEB raw underwater images (not included in the repo).")

name, img = pick_image(st)
tabs = st.tabs(["1 Pixel & Filter Studio", "2 Color & Shape Detective", "3 Edge & Feature Explorer",
                "Failure cases", "Experiment Notes"])
with tabs[0]:
    p1.render(st, name, img)
with tabs[1]:
    p2.render(st, name, img)
with tabs[2]:
    p3.render(st, name, img)
with tabs[3]:
    failures.render(st)
with tabs[4]:
    path = os.path.join(HERE, "experiment_notes.md")
    st.markdown(open(path, encoding="utf-8").read() if os.path.exists(path) else "Notes file missing.")
