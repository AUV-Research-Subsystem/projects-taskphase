import streamlit as st
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="Pixel & Filter Studio",
    layout="wide"
)

st.title("Pixel & Filter Studio")
st.caption("Explore, process and analyse underwater images using OpenCV.")


st.sidebar.header("Image Selection")

folder = Path(__file__).resolve().parent.parent / "samples"

images = sorted([
    f for f in folder.glob("*")
    if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
])

source = st.sidebar.radio("Image Source", ["Dataset", "Upload"])

if source == "Dataset":

    if not images:
        st.warning("No images found in the samples folder.")
        st.stop()

    file = st.sidebar.selectbox(
        "Select Image",
        images,
        format_func=lambda f: f.name
    )

    image = cv.imread(str(file))

else:

    file = st.sidebar.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if file is None or file.size == 0:
        st.stop()

    image = cv.imdecode(
        np.frombuffer(file.getvalue(), np.uint8),
        cv.IMREAD_COLOR
    )

if image is None:
    st.error("Unable to read image.")
    st.stop()


# Image properties
h, w, c = image.shape

rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)

st.sidebar.image(rgb, caption=file.name)
st.sidebar.write(f"Total dataset images: {len(images)}")


# Navigation
tab1, tab2, tab3 = st.tabs([
    "Image Explorer",
    "Image Processing",
    "Color Analysis"
])


# TAB 1 - Image Explorer
with tab1:

    st.subheader("Image Information")

    a, b, d, e = st.columns(4)

    a.metric("Width", w)
    b.metric("Height", h)
    d.metric("Channels", c)
    e.metric("Data Type", str(image.dtype))

    st.divider()

    st.subheader("BGR vs RGB")

    col1, col2 = st.columns(2)

    col1.image(image, caption="BGR displayed as RGB")
    col2.image(rgb, caption="Correct RGB Image")

    st.info(
        "OpenCV reads images in BGR order. Converting to RGB "
        "ensures that the colors are displayed correctly."
    )

    st.divider()

    st.subheader("Pixel Inspector")

    col1, col2 = st.columns(2)

    x = col1.number_input(
        "X Coordinate",
        min_value=0,
        max_value=w - 1,
        value=0
    )

    y = col2.number_input(
        "Y Coordinate",
        min_value=0,
        max_value=h - 1,
        value=0
    )

    col1.write(f"BGR Value: {image[y, x]}")
    col2.write(f"RGB Value: {rgb[y, x]}")

    marked = rgb.copy()

    cv.circle(marked, (x, y), 8, (255, 0, 0), 2)

    st.image(
        marked,
        caption="Selected Pixel Location",
        width=600
    )


# TAB 2 - Image Processing
with tab2:

    st.subheader("Image Processing Tools")

    operation = st.selectbox(
        "Choose an Operation",
        [
            "Resize",
            "Gaussian Blur",
            "Median Blur",
            "Bilateral Filter"
        ]
    )

    # Resizing
    if operation == "Resize":

        scale = st.slider("Scale (%)", 10, 200, 100)

        methods = {
            "Nearest": cv.INTER_NEAREST,
            "Linear": cv.INTER_LINEAR,
            "Area": cv.INTER_AREA
        }

        method = st.radio(
            "Interpolation Method",
            list(methods),
            horizontal=True
        )

        new_width = max(1, int(w * scale / 100))
        new_height = max(1, int(h * scale / 100))

        result = cv.resize(
            image,
            (new_width, new_height),
            interpolation=methods[method]
        )

        st.caption("Resizing changes the dimensions of an image.")

    # Filters
    else:

        k = st.slider("Kernel Size", 3, 21, 5, step=2)

        if operation == "Gaussian Blur":

            result = cv.GaussianBlur(image, (k, k), 0)

            st.caption(
                "Gaussian blur smooths the image using weighted averaging."
            )

        elif operation == "Median Blur":

            result = cv.medianBlur(image, k)

            st.caption(
                "Median blur replaces pixels with the neighbourhood median."
            )

        else:

            result = cv.bilateralFilter(image, k, 75, 75)

            st.caption(
                "Bilateral filtering smooths while preserving stronger edges."
            )

    # Original and processed comparison
    st.divider()

    col1, col2 = st.columns(2)

    col1.subheader("Original Image")
    col1.image(rgb)
    col1.write(f"Shape: {image.shape}")

    col2.subheader(operation)
    col2.image(cv.cvtColor(result, cv.COLOR_BGR2RGB))
    col2.write(f"Shape: {result.shape}")

    # Download processed image
    success, encoded = cv.imencode(".png", result)

    if success:

        st.download_button(
            label="Download Result",
            data=encoded.tobytes(),
            file_name="processed_image.png",
            mime="image/png"
        )

    # Filter comparison
    st.divider()

    st.subheader("Compare All Three Filters")

    kernel = st.slider(
        "Comparison Kernel Size",
        3, 21, 5,
        step=2
    )

    filters = {
        "Gaussian Blur": cv.GaussianBlur(image, (kernel, kernel), 0),
        "Median Blur": cv.medianBlur(image, kernel),
        "Bilateral Filter": cv.bilateralFilter(image, kernel, 75, 75)
    }

    columns = st.columns(3)

    for col, (name, img) in zip(columns, filters.items()):

        col.image(
            cv.cvtColor(img, cv.COLOR_BGR2RGB),
            caption=name
        )


# TAB 3 - Color Analysis
with tab3:

    st.subheader("Grayscale Conversion")

    col1, col2 = st.columns(2)

    col1.image(rgb, caption="Original Image")
    col2.image(gray, caption="Grayscale Image")

    st.divider()

    st.subheader("HSV Channels")

    a, b, d = st.columns(3)

    a.image(hsv[:, :, 0], caption="Hue")
    b.image(hsv[:, :, 1], caption="Saturation")
    d.image(hsv[:, :, 2], caption="Value")

    st.info(
        "Hue represents the color family, saturation represents "
        "color intensity and value represents brightness."
    )

    st.divider()

    st.subheader("Image Histogram")

    fig, ax = plt.subplots(figsize=(8, 3))

    ax.hist(
        gray.ravel(),
        bins=256,
        range=(0, 256),
        color="steelblue"
    )

    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.set_title("Grayscale Intensity Distribution")

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The histogram shows the distribution of grayscale "
        "pixel intensities from 0 to 255."
    )