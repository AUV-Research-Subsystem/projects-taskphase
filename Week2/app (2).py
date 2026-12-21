"""Week 2 OpenCV Image Lab. Run: streamlit run app.py"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="OpenCV Image Lab", layout="wide")
SAMPLES = Path(__file__).parent / "images"
KAGGLE = "UIEB underwater dataset (Kaggle)"

# ---- Fill these in after experimenting -------------------------------------
# "settings" uses widget keys, e.g. {"p2_h": (90, 130), "p2_morph": "Opening"}
FAILURES = {
    "Project 1": {"file": "", "settings": {}, "what": "", "why": "", "next": ""},
    "Project 2": {"file": "", "settings": {}, "what": "", "why": "", "next": ""},
    "Project 3": {"file": "", "settings": {}, "what": "", "why": "", "next": ""},
}
QUESTIONS = [
    "How does OpenCV represent a color image? What happens if BGR is treated as RGB? What do shape and dtype tell you?",
    "What did cropping, resizing, rotating or flipping do? How can interpolation change fine details?",
    "Compare at least three filters on the same photo. Which reduced noise, which preserved edges or texture, and what did each damage?",
    "What happened when you changed kernel size or contrast? Show one useful and one worse setting.",
    "What did grayscale, HSV and a histogram help you inspect? What is hidden or changed by each?",
    "Compare HSV thresholding with your grayscale method. Which conditions made each struggle?",
    "What changed with morphology? Did it remove part of a target or join unrelated regions?",
    "What do contours represent? What can area or a bounding box measure, and what can they not tell you?",
    "Compare Sobel/Laplacian with Canny. What boundaries did each show or miss?",
    "How did blur, thresholds and scale change the result? Give one example where a useful detail disappeared.",
    "Which result was most surprising? Explain the image, settings and outcome.",
    "Show a failure from each project: what went wrong, a likely reason, and a change to test next.",
    "Which results are visual judgments and which are measurements? What can the measurements not prove?",
    "What are image pyramids and keypoints for?",
    "Name one fundamental you understand well now and one that still feels confusing.",
]
ANSWERS = {}  # {1: "your answer", 2: "..."}


# ---- Helpers ---------------------------------------------------------------
def slider(label, key, default, lo=None, hi=None, options=None):
    st.session_state.setdefault(key, default)
    if options is not None:
        return st.select_slider(label, options, key=key)
    return st.slider(label, lo, hi, key=key)


def choice(label, key, options, default=0):
    st.session_state.setdefault(key, options[default])
    return st.selectbox(label, options, key=key)


def reset(prefix):
    for key in [k for k in st.session_state if k.startswith(prefix)]:
        del st.session_state[key]


def show(items):
    """items = [(image, caption)]. Color images are BGR."""
    for col, (im, caption) in zip(st.columns(len(items)), items):
        col.image(im, caption=caption, channels="BGR" if im.ndim == 3 else "RGB",
                  use_container_width=True)


def download(im, name):
    st.download_button(f"Download {name}", cv2.imencode(".png", im)[1].tobytes(),
                       f"{name}.png", "image/png")


def gray_of(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


# ---- Project 1 -------------------------------------------------------------
FILTERS = ["None", "Grayscale", "HSV: Hue", "HSV: Saturation", "HSV: Value",
           "Brightness/contrast", "Gaussian blur", "Median blur", "Bilateral filter",
           "Sharpen", "Histogram equalization", "CLAHE"]


def apply_filter(im, tag, default):
    name = choice(f"Operation {tag}", f"p1_op{tag}", FILTERS, default)
    odd = list(range(3, 32, 2))
    if name == "Grayscale":
        return gray_of(im), name
    if name.startswith("HSV"):
        i = ["Hue", "Saturation", "Value"].index(name.split(": ")[1])
        return cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, i], name
    if name == "Brightness/contrast":
        a = slider("Contrast (alpha)", f"p1_alpha{tag}", 1.5, 0.1, 3.0)
        b = slider("Brightness (beta)", f"p1_beta{tag}", 30, -100, 100)
        return cv2.convertScaleAbs(im, alpha=a, beta=b), f"alpha={a:.2f}, beta={b}"
    if name in ("Gaussian blur", "Median blur", "Bilateral filter"):
        k = slider("Kernel size / diameter", f"p1_k{tag}", 9, options=odd)
        if name == "Gaussian blur":
            out = cv2.GaussianBlur(im, (k, k), 0)
        elif name == "Median blur":
            out = cv2.medianBlur(im, k)
        else:
            s = slider("Sigma (color and space)", f"p1_sigma{tag}", 75, 10, 200)
            out = cv2.bilateralFilter(im, k, s, s)
            return out, f"{name}, d={k}, sigma={s}"
        return out, f"{name}, k={k}"
    if name == "Sharpen":
        s = slider("Strength", f"p1_sharp{tag}", 1.0, 0.1, 3.0)
        kernel = np.array([[0, -s, 0], [-s, 1 + 4 * s, -s], [0, -s, 0]])
        return cv2.filter2D(im, -1, kernel), f"Sharpen, strength={s:.2f}"
    if name == "Histogram equalization":
        return cv2.equalizeHist(gray_of(im)), name
    if name == "CLAHE":
        clip = slider("Clip limit", f"p1_clip{tag}", 2.0, 0.5, 10.0)
        tile = slider("Tile grid", f"p1_tile{tag}", 8, 2, 16)
        out = cv2.createCLAHE(clip, (tile, tile)).apply(gray_of(im))
        return out, f"CLAHE, clip={clip:.1f}, tiles={tile}"
    return im.copy(), "No filter"


def project1(img):
    st.button("Reset settings", on_click=reset, args=("p1_",))
    h, w = img.shape[:2]
    for col, (label, value) in zip(st.columns(5), [
            ("Width", w), ("Height", h), ("Channels", img.shape[2]),
            ("Data type", str(img.dtype)), ("Value range", f"{img.min()}–{img.max()}")]):
        col.metric(label, value)

    with st.expander("Crop, resize, rotate, flip"):
        x0, x1 = slider("Crop width (%)", "p1_cx", (0, 100), 0, 100)
        y0, y1 = slider("Crop height (%)", "p1_cy", (0, 100), 0, 100)
        scale = slider("Resize (%)", "p1_scale", 100, 10, 200)
        interp = choice("Interpolation", "p1_interp", ["Linear", "Nearest", "Cubic", "Area"])
        angle = slider("Rotate (degrees)", "p1_angle", 0, -180, 180)
        flip = choice("Flip", "p1_flip", ["None", "Horizontal", "Vertical"])

    out = img[h * y0 // 100:h * y1 // 100, w * x0 // 100:w * x1 // 100].copy()
    if out.size == 0:
        st.warning("The crop is empty. Widen the crop range.")
        return
    size = (max(1, out.shape[1] * scale // 100), max(1, out.shape[0] * scale // 100))
    out = cv2.resize(out, size, interpolation=getattr(cv2, f"INTER_{interp.upper()}"))
    if angle:
        rh, rw = out.shape[:2]
        M = cv2.getRotationMatrix2D((rw / 2, rh / 2), angle, 1.0)
        out = cv2.warpAffine(out, M, (rw, rh))
    if flip != "None":
        out = cv2.flip(out, 1 if flip == "Horizontal" else 0)

    left, right = st.columns(2)
    with left:
        a, label_a = apply_filter(out, "A", FILTERS.index("Gaussian blur"))
    with right:
        b, label_b = apply_filter(out, "B", FILTERS.index("Median blur"))
    show([(img, "Original"), (a, f"A: {label_a}"), (b, f"B: {label_b}")])
    download(a, "result_A")
    download(b, "result_B")

    st.subheader("Grayscale histograms")
    for col, (title, im) in zip(st.columns(3), [("Original", img), ("A", a), ("B", b)]):
        g = gray_of(im) if im.ndim == 3 else im
        col.caption(title)
        col.bar_chart(np.bincount(g.ravel(), minlength=256))

    if st.checkbox("Show the BGR/RGB mistake", key="p1_bgr"):
        show([(img, "Correct"), (img[:, :, ::-1], "Red and blue swapped")])


# ---- Project 2 -------------------------------------------------------------
def clean(mask, op, k, shape, iterations):
    if op == "None":
        return mask
    shapes = {"Rectangle": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}
    kernel = cv2.getStructuringElement(shapes[shape], (k, k))
    ops = {"Erosion": cv2.MORPH_ERODE, "Dilation": cv2.MORPH_DILATE,
           "Opening": cv2.MORPH_OPEN, "Closing": cv2.MORPH_CLOSE}
    if op == "Open then close":
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
        op = "Closing"
    return cv2.morphologyEx(mask, ops[op], kernel, iterations=iterations)


def project2(img):
    st.button("Reset settings", on_click=reset, args=("p2_",))
    st.info("Thresholding and contours find regions by color or brightness. "
            "They do not recognize what an object is.")
    st.markdown("**Hue** is the color (0–179 in OpenCV), **saturation** is how vivid it is, "
                "and **value** is how bright it is (both 0–255).")
    c1, c2, c3 = st.columns(3)
    with c1:
        h0, h1 = slider("Hue", "p2_h", (90, 130), 0, 179)
        s0, s1 = slider("Saturation", "p2_s", (50, 255), 0, 255)
        v0, v1 = slider("Value", "p2_v", (50, 255), 0, 255)
        wrap = st.checkbox("Select hues outside this range (for red)", key="p2_wrap")
    with c2:
        method = choice("Grayscale method", "p2_method", ["Otsu", "Fixed", "Adaptive"])
        if method == "Fixed":
            t = slider("Threshold", "p2_t", 127, 0, 255)
        if method == "Adaptive":
            block = slider("Block size", "p2_block", 31, options=list(range(3, 102, 2)))
            const = slider("Constant C", "p2_c", 5, -20, 20)
        invert = st.checkbox("Invert grayscale mask", key="p2_inv")
    with c3:
        op = choice("Morphology", "p2_morph", ["Open then close", "None", "Erosion",
                                               "Dilation", "Opening", "Closing"])
        shape = choice("Kernel shape", "p2_shape", ["Rectangle", "Ellipse", "Cross"])
        k = slider("Kernel size", "p2_k", 5, options=list(range(3, 32, 2)))
        iterations = slider("Iterations", "p2_iter", 1, 1, 5)
        min_area = slider("Minimum contour area (px)", "p2_area", 300, 0, 5000)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, np.array([h0, s0, v0]), np.array([h1, s1, v1]))
    if wrap:
        sv = cv2.inRange(hsv, np.array([0, s0, v0]), np.array([179, s1, v1]))
        hue_in = cv2.inRange(hsv[:, :, 0], h0, h1)
        hsv_mask = cv2.bitwise_and(sv, cv2.bitwise_not(hue_in))

    gray = gray_of(img)
    kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "Otsu":
        value, gmask = cv2.threshold(gray, 0, 255, kind + cv2.THRESH_OTSU)
        label = f"Otsu, chose {value:.0f}"
    elif method == "Fixed":
        gmask = cv2.threshold(gray, t, 255, kind)[1]
        label = f"Fixed, {t}"
    else:
        gmask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      kind, block, const)
        label = f"Adaptive, block={block}, C={const}"

    for name, raw in [("HSV range", hsv_mask), (label, gmask)]:
        st.subheader(name)
        mask = clean(raw, op, k, shape, iterations)
        overlay = img.copy()
        green = np.full_like(img, (0, 255, 0))
        overlay[mask > 0] = cv2.addWeighted(img, 0.4, green, 0.6, 0)[mask > 0]
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        found = [c for c in found if cv2.contourArea(c) >= min_area]
        drawn = img.copy()
        cv2.drawContours(drawn, found, -1, (0, 255, 0), 2)
        rows = []
        for i, c in enumerate(found, 1):
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(drawn, (x, y), (x + w, y + h), (0, 0, 255), 1)
            cv2.putText(drawn, str(i), (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            rows.append({"Blob": i, "Area (px)": cv2.contourArea(c), "Box width": w, "Box height": h})
        show([(img, "Original"), (raw, "Raw mask"), (mask, f"After: {op}")])
        show([(overlay, "Overlay"), (drawn, f"{len(found)} contours"),
              (cv2.bitwise_and(img, img, mask=mask), "Selected pixels")])
        st.caption(f"Selected: {100 * np.count_nonzero(mask) / mask.size:.1f}% of the image")
        if rows:
            with st.expander("Measurements"):
                st.dataframe(rows, hide_index=True)


# ---- Project 3 -------------------------------------------------------------
def edges(gray, method, low, high):
    if method == "Canny":
        return cv2.Canny(gray, low, high)
    if method == "Laplacian":
        return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))


def project3(img):
    st.button("Reset settings", on_click=reset, args=("p3_",))
    st.info("An edge or keypoint is a visual cue. It does not say what the object is.")
    c1, c2 = st.columns(2)
    with c1:
        first = choice("Method A", "p3_a", ["Sobel", "Laplacian", "Canny"])
        second = choice("Method B", "p3_b", ["Sobel", "Laplacian", "Canny"], 2)
    with c2:
        low, high = slider("Canny thresholds (low, high)", "p3_t", (80, 160), 0, 500)
        k = slider("Gaussian blur before edges (0 = off)", "p3_blur", 5,
                   options=[0] + list(range(3, 22, 2)))

    gray = gray_of(img)
    smooth = cv2.GaussianBlur(gray, (k, k), 0) if k else gray
    show([(img, "Original"), (gray, "Grayscale")])
    for method in (first, second):
        before, after = edges(gray, method, low, high), edges(smooth, method, low, high)
        show([(before, f"{method}, no blur"), (after, f"{method}, blur={k}")])
        if method == "Canny":
            st.caption(f"Thresholds {low}/{high}. Edge pixels: "
                       f"{np.count_nonzero(before)} before blur, {np.count_nonzero(after)} after.")
        download(after, f"{method.lower()}_blur{k}")

    st.subheader("Scale, rotation and perspective")
    angle = slider("Rotate (degrees)", "p3_angle", 30, -180, 180)
    level = slider("Pyramid level (each halves the size)", "p3_level", 0, 0, 3)
    tilt = slider("Perspective tilt (%)", "p3_tilt", 0, 0, 30)
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    view = cv2.warpAffine(smooth, M, (w, h))
    d = w * tilt / 100
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d, 0], [w - d, 0], [w, h], [0, h]])
    view = cv2.warpPerspective(view, cv2.getPerspectiveTransform(src, dst), (w, h))
    for _ in range(level):
        view = cv2.pyrDown(view)
    show([(view, f"Transformed view, {view.shape[1]}x{view.shape[0]}"),
          (edges(view, "Canny", low, high), "Canny on transformed view")])

    st.subheader("ORB keypoint matching")
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(gray, None)
    kp2, des2 = orb.detectAndCompute(view, None)
    if des1 is None or des2 is None:
        st.warning("No keypoints in one view. Try less blur or a lower pyramid level.")
        return
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des1, des2),
                     key=lambda m: m.distance)
    st.write(f"{len(kp1)} keypoints in the original, {len(kp2)} in the view, "
             f"{len(matches)} cross-checked matches (some may be wrong).")
    st.image(cv2.drawMatches(gray, kp1, view, kp2, matches[:40], None, flags=2),
             caption="40 closest matches", channels="BGR", use_container_width=True)


# ---- Experiment notes ------------------------------------------------------
def open_failure(project):
    case = FAILURES[project]
    reset({"Project 1": "p1_", "Project 2": "p2_", "Project 3": "p3_"}[project])
    st.session_state.update(case["settings"])
    st.session_state["sample"] = case["file"]
    st.session_state["upload_n"] = st.session_state.get("upload_n", 0) + 1  # clear upload
    st.session_state["page"] = project


def notes(files):
    st.header("Failure cases")
    for project, case in FAILURES.items():
        st.subheader(project)
        if case["file"] not in files:
            st.write("Not documented yet.")
            continue
        st.write(f"**File:** {case['file']}  \n**Settings:** {case['settings'] or 'defaults'}  \n"
                 f"**What went wrong:** {case['what']}  \n**Likely reason:** {case['why']}  \n"
                 f"**Next test:** {case['next']}")
        st.button("Open this case", key=f"open_{project}", on_click=open_failure, args=(project,))
    st.header("Questions")
    for i, q in enumerate(QUESTIONS, 1):
        st.markdown(f"**{i}. {q}**")
        st.write(ANSWERS.get(i, "Not answered yet."))
    st.caption(f"Images: {KAGGLE}.")


# ---- App -------------------------------------------------------------------
st.title("OpenCV Image Lab")
files = sorted(p.name for p in SAMPLES.glob("*")
               if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
page = st.sidebar.radio("Page", ["Project 1", "Project 2", "Project 3", "Experiment notes"],
                        key="page", format_func=lambda p: {
                            "Project 1": "Pixel and filter studio",
                            "Project 2": "Color and shape detective",
                            "Project 3": "Edge and feature explorer"}.get(p, p))

if page == "Experiment notes":
    notes(files)
    st.stop()

name = st.sidebar.selectbox("Sample image", files, key="sample") if files else None
upload = st.sidebar.file_uploader("Or upload your own", type=["jpg", "jpeg", "png", "bmp"],
                                  key=f"upload_{st.session_state.get('upload_n', 0)}")
img = None
if upload:
    name = upload.name
    img = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
elif name:
    img = cv2.imread(str(SAMPLES / name))

if img is None:
    st.warning("Upload an image, or add sample images to the images/ folder next to app.py.")
    st.stop()
if max(img.shape[:2]) > 1200:
    f = 1200 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    st.sidebar.caption("Large image reduced to 1200 px on the long side.")
st.sidebar.caption(f"Using: {name}")

{"Project 1": project1, "Project 2": project2, "Project 3": project3}[page](img)
