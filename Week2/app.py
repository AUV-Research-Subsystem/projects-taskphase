import streamlit as st

st.set_page_config(
    page_title="Underwater Image Lab",
    page_icon="🌊",
    layout="wide"
)

# Define projects
project1 = st.Page(
    "project1/pixel_filter.py",
    title="Pixel & Filter Studio",
    icon="🖼️"
)

project2 = st.Page(
    "project2/color_shape.py",
    title="Color & Shape Detective",
    icon="🎨"
)

project3 = st.Page(
    "project3/edge_feature.py",
    title="Edge & Feature Explorer",
    icon="🔍"
)

# Navigation
navigation = st.navigation({
    "Underwater Image Lab": [project1, project2, project3]
})

navigation.run()