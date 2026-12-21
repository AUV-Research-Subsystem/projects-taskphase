"""Project 1 - Pixel & Filter Studio."""
import cv2
import numpy as np
import pandas as pd

from common import odd, to_rgb, encode_png, to_bgr

INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
          "cubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA, "lanczos4": cv2.INTER_LANCZOS4}
OPS = ["None", "Grayscale", "HSV channel", "Brightness/Contrast", "Box blur", "Gaussian blur",
       "Median blur", "Bilateral filter", "Sharpen (unsharp mask)", "Histogram equalization", "CLAHE"]


def info(img):
    h, w = img.shape[:2]
    return {"width": w, "height": h, "channels": 1 if img.ndim == 2 else img.shape[2],
            "dtype": str(img.dtype), "min": int(img.min()), "max": int(img.max()), "shape": img.shape}


def geometry(img, crop=(0, 100, 0, 100), scale=1.0, angle=0, flip="none", interp="linear"):
    """crop = (x0%, x1%, y0%, y1%). Returns a NEW array (copy) - never edits the input."""
    h, w = img.shape[:2]
    x0, x1, y0, y1 = crop
    out = img[int(h * y0 / 100):int(h * y1 / 100), int(w * x0 / 100):int(w * x1 / 100)].copy()
    if out.size == 0:
        return img.copy()
    if scale != 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=INTERP[interp])
    if angle:
        hh, ww = out.shape[:2]
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
        out = cv2.warpAffine(out, M, (ww, hh), flags=INTERP[interp])
    if flip != "none":
        out = cv2.flip(out, {"horizontal": 1, "vertical": 0, "both": -1}[flip])
    return out


def apply_op(img, op, **p):
    if op == "None":
        return img.copy()
    if op == "Grayscale":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if op == "HSV channel":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        return hsv[..., {"H": 0, "S": 1, "V": 2}[p.get("channel", "V")]]
    if op == "Brightness/Contrast":
        # out = alpha * img + beta, saturated to 0..255
        return cv2.convertScaleAbs(img, alpha=p.get("alpha", 1.0), beta=p.get("beta", 0))
    if op == "Box blur":
        k = odd(p.get("k", 5))
        return cv2.blur(img, (k, k))
    if op == "Gaussian blur":
        k = odd(p.get("k", 5))
        return cv2.GaussianBlur(img, (k, k), p.get("sigma", 0))
    if op == "Median blur":
        return cv2.medianBlur(img, odd(p.get("k", 5)))
    if op == "Bilateral filter":
        return cv2.bilateralFilter(img, p.get("d", 9), p.get("sigma_color", 75), p.get("sigma_space", 75))
    if op == "Sharpen (unsharp mask)":
        blur = cv2.GaussianBlur(img, (0, 0), p.get("radius", 2.0))
        a = p.get("amount", 1.0)
        return cv2.addWeighted(img, 1 + a, blur, -a, 0)
    if op in ("Histogram equalization", "CLAHE"):
        # Equalise only the lightness channel so colours are not shifted per-channel.
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        if op == "CLAHE":
            c = cv2.createCLAHE(clipLimit=p.get("clip", 2.0), tileGridSize=(p.get("tile", 8),) * 2)
            lab[..., 0] = c.apply(lab[..., 0])
        else:
            lab[..., 0] = cv2.equalizeHist(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError(op)


def histogram_df(img):
    if img.ndim == 2:
        return pd.DataFrame({"gray": cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()})
    return pd.DataFrame({n: cv2.calcHist([img], [i], None, [256], [0, 256]).ravel()
                         for i, n in enumerate(["Blue", "Green", "Red"])})


def op_controls(st, key):
    """Widgets for one operation. Returns (op, params)."""
    op = st.selectbox("Operation", OPS, index=OPS.index("Gaussian blur") if key == "a" else OPS.index("Median blur"),
                      key=f"p1op{key}")
    p = {}
    if op == "HSV channel":
        p["channel"] = st.radio("Channel", ["H", "S", "V"], index=2, horizontal=True, key=f"p1ch{key}")
    elif op == "Brightness/Contrast":
        p["alpha"] = st.slider("Contrast (alpha)", 0.3, 3.0, 1.3, 0.05, key=f"p1al{key}")
        p["beta"] = st.slider("Brightness (beta)", -100, 100, 20, key=f"p1be{key}")
    elif op in ("Box blur", "Gaussian blur", "Median blur"):
        p["k"] = st.slider("Kernel size (odd)", 1, 51, 5, 2, key=f"p1k{key}")
        if op == "Gaussian blur":
            p["sigma"] = st.slider("sigma (0 = auto)", 0.0, 15.0, 0.0, 0.5, key=f"p1sg{key}")
    elif op == "Bilateral filter":
        p["d"] = st.slider("Neighbourhood diameter d", 1, 25, 9, key=f"p1d{key}")
        p["sigma_color"] = st.slider("sigmaColor", 5, 250, 75, key=f"p1sc{key}")
        p["sigma_space"] = st.slider("sigmaSpace", 5, 250, 75, key=f"p1ss{key}")
    elif op == "Sharpen (unsharp mask)":
        p["radius"] = st.slider("Blur radius", 0.5, 10.0, 2.0, 0.5, key=f"p1rad{key}")
        p["amount"] = st.slider("Amount", 0.0, 4.0, 1.0, 0.1, key=f"p1am{key}")
    elif op == "CLAHE":
        p["clip"] = st.slider("clipLimit", 1.0, 20.0, 2.0, 0.5, key=f"p1cl{key}")
        p["tile"] = st.slider("tileGridSize", 2, 16, 8, key=f"p1ti{key}")
    return op, p


def render(st, name, img):
    st.header("Project 1 - Pixel & Filter Studio")
    st.caption("Inspect an image as an array, change its geometry, then apply and compare filters.")

    i = info(img)
    c = st.columns(5)
    c[0].metric("Width", i["width"]); c[1].metric("Height", i["height"])
    c[2].metric("Channels", i["channels"]); c[3].metric("dtype", i["dtype"])
    c[4].metric("Value range", f"{i['min']}-{i['max']}")
    st.code(f"img.shape = {i['shape']}  # (rows=height, cols=width, channels)   img.dtype = {i['dtype']}", language="python")
    bgr_view = st.checkbox("Show it WRONG: display BGR data as if it were RGB (colour-order demo)", key="p1bgr")

    with st.expander("1. Geometry: crop / resize / rotate / flip", expanded=False):
        g1, g2 = st.columns(2)
        with g1:
            cx = st.slider("Crop x (% left-right)", 0, 100, (0, 100), key="p1cx")
            cy = st.slider("Crop y (% top-bottom)", 0, 100, (0, 100), key="p1cy")
            flip = st.selectbox("Flip", ["none", "horizontal", "vertical", "both"], key="p1fl")
        with g2:
            scale = st.slider("Resize scale", 0.1, 3.0, 1.0, 0.1, key="p1sc")
            interp = st.selectbox("Interpolation", list(INTERP), index=1, key="p1in")
            angle = st.slider("Rotate (degrees)", -180, 180, 0, key="p1an")
    base = geometry(img, (cx[0], cx[1], cy[0], cy[1]), scale, angle, flip, interp)
    st.caption(f"After geometry: {base.shape[1]}x{base.shape[0]} px")

    st.subheader("2. Filters: compare two settings on the same image")
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Setting A**")
        opa, pa = op_controls(st, "a")
    with cb:
        st.markdown("**Setting B**")
        opb, pb = op_controls(st, "b")
    ra, rb = apply_op(base, opa, **pa), apply_op(base, opb, **pb)

    cols = st.columns(3)
    for col, title, im in zip(cols, ["Original (after geometry)", f"A: {opa} {pa}", f"B: {opb} {pb}"], [base, ra, rb]):
        col.markdown(f"**{title}**")
        # BGR demo: pass BGR straight to st.image *without* converting, flagged as BGR... Streamlit assumes RGB.
        col.image(im if (bgr_view and im.ndim == 3) else to_rgb(im), width='stretch')
    st.caption(f"Image: `{name}`. Settings are shown in each title; note them in your Experiment Notes.")

    h1, h2 = st.columns(2)
    with h1:
        st.markdown("**Histogram - original**"); st.line_chart(histogram_df(base), height=200)
    with h2:
        st.markdown("**Histogram - result A**"); st.line_chart(histogram_df(ra), height=200)

    d1, d2, d3 = st.columns(3)
    d1.download_button("Download result A (PNG)", encode_png(ra), f"A_{opa.split()[0]}_{name}.png", "image/png")
    d2.download_button("Download result B (PNG)", encode_png(rb), f"B_{opb.split()[0]}_{name}.png", "image/png")
    if d3.button("Reset all settings"):
        for k in [k for k in st.session_state if k.startswith("p1")]:
            del st.session_state[k]
        st.rerun()

    with st.expander("What am I looking at?"):
        st.markdown("""
- **Array**: an image is a NumPy array `(rows, cols, 3)` of `uint8` (0-255). OpenCV orders channels **B, G, R**.
- **BGR vs RGB**: tick the box above to see an orange fish turn blue when the order is mixed up.
- **Median** removes salt-and-pepper noise and keeps step edges, but deletes thin features narrower than about half its kernel.
- **Gaussian** blurs everything evenly; **bilateral** smooths flat areas but keeps strong edges (slower, can look cartoon-like).
- **Equalization / CLAHE** stretch contrast; plain equalization can amplify noise, CLAHE limits that with `clipLimit`.
""")
