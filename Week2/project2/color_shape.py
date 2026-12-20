import streamlit as st
import cv2 as cv
import numpy as np
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Color & Shape Detective", layout="wide")

st.title("Color & Shape Detective")
st.caption("Explore color segmentation, thresholding and contours.")

folder = Path(__file__).resolve().parent.parent / "samples"

images = sorted([
    f for f in folder.glob("*")
    if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
])

st.sidebar.header("Image Selection")

source = st.sidebar.radio("Image Source", ["Dataset", "Upload"])

if source == "Dataset":

    if not images:
        st.warning("No images found.")
        st.stop()

    file = st.sidebar.selectbox(
        "Select Image", images, format_func=lambda f: f.name
    )

    image = cv.imread(str(file))

else:

    file = st.sidebar.file_uploader(
        "Upload Image", type=["jpg", "jpeg", "png", "webp"]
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


# Color conversion
rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

st.sidebar.image(rgb, caption=file.name)

st.sidebar.header("HSV Settings")

h = st.sidebar.slider("Hue", 0, 179, (80, 130))
s = st.sidebar.slider("Saturation", 0, 255, (50, 255))
v = st.sidebar.slider("Value", 0, 255, (40, 255))

lower = np.array([h[0], s[0], v[0]])
upper = np.array([h[1], s[1], v[1]])

# Thresholding
mask = cv.inRange(hsv, lower, upper)

threshold, otsu = cv.threshold(
    gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU
)


# Extract selected colors
selected = cv.bitwise_and(rgb, rgb, mask=mask)


# Mask overlay
overlay = rgb.copy()
overlay[mask > 0] = [255, 0, 0]

overlay = cv.addWeighted(rgb, 0.6, overlay, 0.4, 0)


# Navigation
tab1, tab2, tab3 = st.tabs([
    "Color Detection",
    "Threshold & Morphology",
    "Shape Detection"
])


# TAB 1 - Color Detection
with tab1:

    st.subheader("HSV Color Segmentation")

    a, b, c = st.columns(3)

    a.image(rgb, caption="Original Image")
    b.image(mask, caption="Binary Mask")
    c.image(overlay, caption="Mask Overlay")

    st.info(
        "Hue represents the color family, saturation represents "
        "color intensity and value represents brightness."
    )

    st.subheader("Extracted Color Region")

    st.image(selected, width=600)

    pixels = cv.countNonZero(mask)
    coverage = pixels / mask.size * 100

    a, b = st.columns(2)

    a.metric("Selected Pixels", pixels)
    b.metric("Image Coverage", f"{coverage:.2f}%")


# TAB 2 - Thresholding and Morphology
with tab2:

    st.subheader("Threshold Comparison")

    a, b, c = st.columns(3)

    a.image(rgb, caption="Original")
    b.image(mask, caption="HSV Threshold")
    c.image(otsu, caption=f"Otsu Threshold: {threshold:.0f}")

    st.caption(
        "HSV selects pixels using color ranges. "
        "Otsu automatically selects a grayscale intensity threshold."
    )

    st.divider()

    st.subheader("Morphological Operations")

    method = st.radio(
        "Choose Mask", ["HSV", "Otsu"], horizontal=True
    )

    original_mask = mask if method == "HSV" else otsu

    operations = {
        "None": None,
        "Erosion": cv.MORPH_ERODE,
        "Dilation": cv.MORPH_DILATE,
        "Opening": cv.MORPH_OPEN,
        "Closing": cv.MORPH_CLOSE
    }

    shapes = {
        "Rectangle": cv.MORPH_RECT,
        "Ellipse": cv.MORPH_ELLIPSE,
        "Cross": cv.MORPH_CROSS
    }

    a, b, c = st.columns(3)

    operation = a.selectbox("Operation", list(operations))
    shape = b.selectbox("Kernel Shape", list(shapes))
    k = c.slider("Kernel Size", 3, 21, 5, step=2)

    kernel = cv.getStructuringElement(shapes[shape], (k, k))

    cleaned = original_mask.copy()

    if operation != "None":
        cleaned = cv.morphologyEx(
            original_mask, operations[operation], kernel
        )

    a, b = st.columns(2)

    a.image(original_mask, caption="Before Morphology")
    b.image(cleaned, caption="After Morphology")

    a.metric("Before Pixels", cv.countNonZero(original_mask))
    b.metric("After Pixels", cv.countNonZero(cleaned))

    st.info(
        "Erosion shrinks white regions. Dilation expands them. "
        "Opening removes small white regions. Closing fills small gaps."
    )


# TAB 3 - Shape Detection
with tab3:

    st.subheader("Contour Detection")

    st.caption(
        f"Mask: {method} | Operation: {operation} | "
        f"Kernel: {shape} {k} × {k}"
    )

    min_area = st.slider("Minimum Contour Area", 0, 5000, 100)

    contours, _ = cv.findContours(
        cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    output = rgb.copy()
    measurements = []

    for contour in contours:

        area = cv.contourArea(contour)

        if area >= min_area:

            x, y, w, h_box = cv.boundingRect(contour)

            cv.drawContours(output, [contour], -1, (0, 255, 0), 2)

            cv.rectangle(
                output, (x, y),
                (x + w - 1, y + h_box - 1),
                (255, 0, 0), 2
            )

            measurements.append({
                "Area (px²)": round(area, 2),
                "Width (px)": w,
                "Height (px)": h_box
            })

    a, b, c = st.columns(3)

    a.image(rgb, caption="Original Image")
    b.image(cleaned, caption="Processed Mask")
    c.image(output, caption="Contours and Bounding Boxes")

    st.metric("Contours Retained", len(measurements))

    if measurements:
        st.dataframe(pd.DataFrame(measurements))
    else:
        st.warning("No contours satisfy the selected minimum area.")

    st.info(
        "Green outlines represent contours and red rectangles "
        "represent bounding boxes. These measurements describe "
        "selected regions and cannot identify what an object is."
    )

    success, encoded = cv.imencode(
        ".png", cv.cvtColor(output, cv.COLOR_RGB2BGR)
    )

    if success:
        st.download_button(
            "Download Result",
            encoded.tobytes(),
            "contours.png",
            "image/png"
        )