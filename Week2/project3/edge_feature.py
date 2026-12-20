import streamlit as st
import cv2 as cv
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Edge & Feature Explorer", layout="wide")

st.title("Edge & Feature Explorer")
st.caption("Explore edges, gradients, image scales and visual features.")


# Image selection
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


# Image conversion
rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

h, w = gray.shape

st.sidebar.image(rgb, caption=file.name)
st.sidebar.write(f"Resolution: {w} × {h}")


# Edge settings
st.sidebar.header("Edge Settings")

method = st.sidebar.radio("Method", ["Canny", "Sobel"])

low, high = st.sidebar.slider(
    "Canny Thresholds", 0, 500, (50, 150)
)

cutoff = st.sidebar.slider(
    "Sobel Threshold", 0, 1000, 100
)

k = st.sidebar.slider(
    "Gaussian Kernel (1 = No Blur)", 1, 15, 5, step=2
)


# Sobel function
def sobel(img):

    gx = cv.Sobel(img, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(img, cv.CV_32F, 0, 1, ksize=3)

    magnitude = cv.magnitude(gx, gy)

    return (magnitude > cutoff).astype(np.uint8) * 255


# Edge detection function
def detect(img):

    if method == "Canny":
        return cv.Canny(img, low, high)

    return sobel(img)


# Apply Gaussian blur
blurred = cv.GaussianBlur(gray, (k, k), 0)

edges = detect(blurred)
original_edges = detect(gray)


# Navigation
tab1, tab2, tab3 = st.tabs([
    "Edge Detection",
    "Image Pyramids",
    "Feature Detection"
])


# TAB 1 - Edge Detection
with tab1:

    st.subheader("Edge Detection")

    a, b, c = st.columns(3)

    a.image(rgb, caption="Original Image")
    b.image(gray, caption="Grayscale Image")
    c.image(edges, caption=f"{method} Edges")

    st.divider()

    st.subheader("Effect of Gaussian Blur")

    a, b = st.columns(2)

    a.image(original_edges, caption="Without Extra Blur")
    b.image(edges, caption=f"Gaussian Kernel: {k} × {k}")

    a.metric("Edge Pixels Before", cv.countNonZero(original_edges))
    b.metric("Edge Pixels After", cv.countNonZero(edges))

    st.divider()

    st.subheader("Sobel vs Canny")

    a, b = st.columns(2)

    a.image(sobel(blurred), caption=f"Sobel: {cutoff}")

    b.image(
        cv.Canny(blurred, low, high),
        caption=f"Canny: {low}, {high}"
    )

    st.info(
        "Sobel measures intensity gradients. Canny produces "
        "thin boundaries using gradient information and two thresholds. "
        "Edges do not identify objects."
    )

    success, encoded = cv.imencode(".png", edges)

    if success:
        st.download_button(
            "Download Edges",
            encoded.tobytes(),
            "edges.png",
            "image/png"
        )


# TAB 2 - Image Pyramids
with tab2:

    st.subheader("Image Pyramid")

    level = st.slider("Pyramid Level", 0, 3, 1)

    reduced = gray.copy()

    for i in range(level):
        reduced = cv.pyrDown(reduced)

    reduced_edges = detect(reduced)

    a, b = st.columns(2)

    a.image(gray, caption="Original Grayscale")
    b.image(reduced, caption=f"Pyramid Level {level}")

    a.write(f"Shape: {gray.shape}")
    b.write(f"Shape: {reduced.shape}")

    st.subheader("Edge Comparison")

    a, b = st.columns(2)

    a.image(original_edges, caption="Original Scale")
    b.image(reduced_edges, caption="Reduced Scale")

    a.metric(
        "Original Edge Density",
        f"{cv.countNonZero(original_edges) / gray.size * 100:.2f}%"
    )

    b.metric(
        "Reduced Edge Density",
        f"{cv.countNonZero(reduced_edges) / reduced.size * 100:.2f}%"
    )

    st.caption(
        "Each pyramid level smooths the image and approximately "
        "halves its width and height. No extra Gaussian blur is "
        "applied in this comparison."
    )


# TAB 3 - ORB Feature Detection
with tab3:

    st.subheader("ORB Feature Matching")

    angle = st.slider("Rotation Angle", -180, 180, 30)

    n = st.slider("Maximum Features", 100, 1000, 500, step=100)

    matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)

    rotated = cv.warpAffine(gray, matrix, (w, h))

    orb = cv.ORB_create(nfeatures=n)

    kp1, des1 = orb.detectAndCompute(gray, None)
    kp2, des2 = orb.detectAndCompute(rotated, None)

    a, b = st.columns(2)

    a.image(
        cv.drawKeypoints(gray, kp1, None, color=(0, 255, 0)),
        caption="Original Keypoints"
    )

    b.image(
        cv.drawKeypoints(rotated, kp2, None, color=(0, 255, 0)),
        caption="Rotated Keypoints"
    )

    if des1 is not None and des2 is not None:

        matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)

        matches = sorted(
            matcher.match(des1, des2),
            key=lambda m: m.distance
        )

        a, b, c = st.columns(3)

        a.metric("Original Keypoints", len(kp1))
        b.metric("Rotated Keypoints", len(kp2))
        c.metric("Feature Matches", len(matches))

        output = cv.drawMatches(
            gray, kp1, rotated, kp2,
            matches[:30], None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        st.image(
            cv.cvtColor(output, cv.COLOR_BGR2RGB),
            caption="Up to 30 Best Feature Matches"
        )

    else:
        st.warning("Insufficient features for matching.")

    st.info(
        "Keypoints are distinctive visual locations. "
        "Matching features suggests visual correspondence, "
        "but does not establish object identity or prove every match is correct."
    )