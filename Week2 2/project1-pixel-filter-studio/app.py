"""Project 1 - Pixel & Filter Studio (Streamlit UI)."""
import os
import sys

import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared import download, load_ops, pick_image, reset_button, screenshot, show  # noqa: E402

ops = load_ops("project1-pixel-filter-studio")
K = "p1"

OPERATIONS = ["none", "brightness / contrast", "Gaussian blur", "median blur", "bilateral filter",
              "sharpen", "histogram equalisation", "CLAHE", "box blur"]


def render():
    st.header("Project 1 · Pixel & Filter Studio")
    st.caption("Inspect an image array, change its geometry, apply one filter, and compare before/after.")
    img, label = pick_image(K, "UIEB_36.png")

    inf = ops.info(img)
    m = st.columns(5)
    m[0].metric("Width", inf["width"])
    m[1].metric("Height", inf["height"])
    m[2].metric("Channels", inf["channels"])
    m[3].metric("dtype", inf["dtype"])
    m[4].metric("Value range", f"{inf['min']}–{inf['max']}")
    st.caption(f"`img.shape = {inf['shape']}` → (rows = height, columns = width, channels in **B, G, R** order).")
    reset_button(K)

    with st.expander("1 · Geometry: crop, resize, rotate, flip", expanded=True):
        h, w = img.shape[:2]
        c1, c2 = st.columns(2)
        x0, x1 = c1.slider("Crop x (columns)", 0, w, (0, w), key=f"{K}_cx")
        y0, y1 = c2.slider("Crop y (rows)", 0, h, (0, h), key=f"{K}_cy")
        c3, c4, c5, c6 = st.columns(4)
        scale = c3.select_slider("Resize scale", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0], 1.0, key=f"{K}_scale")
        interp = c4.selectbox("Interpolation", list(ops.INTERPOLATIONS), 1, key=f"{K}_interp")
        angle = c5.slider("Rotate (°)", -180, 180, 0, 5, key=f"{K}_rot")
        flip = c6.selectbox("Flip", ["none", "horizontal", "vertical", "both"], key=f"{K}_flip")
        expand = st.checkbox("Rotate without cutting corners (grow canvas)", key=f"{K}_expand")

    out = img
    if (x1 - x0) > 1 and (y1 - y0) > 1:
        out = ops.crop(out, x0, y0, x1, y1)
    if scale != 1.0:
        out = ops.resize(out, scale, interp)
    if angle:
        out = ops.rotate(out, angle, keep_size=not expand)
    if flip != "none":
        out = ops.flip(out, flip)

    with st.expander("2 · Filter / contrast operation", expanded=True):
        op = st.selectbox("Operation", OPERATIONS, 3, key=f"{K}_op")
        setting = ""
        if op == "brightness / contrast":
            a = st.slider("Contrast α (gain)", 0.2, 3.0, 1.3, 0.1, key=f"{K}_a")
            b = st.slider("Brightness β (shift)", -100, 100, 10, key=f"{K}_b")
            out, setting = ops.brightness_contrast(out, a, b), f"α={a}, β={b}"
        elif op in ("Gaussian blur", "median blur", "box blur"):
            k = st.slider("Kernel size k (odd)", 1, 31, 7, 2, key=f"{K}_k")
            fn = {"Gaussian blur": ops.gaussian_blur, "median blur": ops.median_blur, "box blur": ops.box_blur}[op]
            out, setting = fn(out, k), f"k={k}"
        elif op == "bilateral filter":
            d = st.slider("Neighbourhood diameter d", 3, 25, 9, 2, key=f"{K}_d")
            sc = st.slider("σ colour (how different a colour may be and still blend)", 5, 200, 75, key=f"{K}_sc")
            ss = st.slider("σ space", 5, 200, 75, key=f"{K}_ss")
            out, setting = ops.bilateral(out, d, sc, ss), f"d={d}, σc={sc}, σs={ss}"
        elif op == "sharpen":
            amt = st.slider("Amount", 0.0, 3.0, 1.0, 0.1, key=f"{K}_amt")
            out, setting = ops.sharpen(out, amt), f"amount={amt}"
        elif op == "histogram equalisation":
            out, setting = ops.equalize(out), "global, on Y channel"
        elif op == "CLAHE":
            clip = st.slider("Clip limit", 0.5, 15.0, 2.0, 0.5, key=f"{K}_clip")
            tile = st.slider("Tile grid", 2, 16, 8, key=f"{K}_tile")
            out, setting = ops.clahe(out, clip, tile), f"clip={clip}, tile={tile}"

    c1, c2 = st.columns(2)
    show(c1, img, f"Original · {label}")
    show(c2, out, f"Result · {op} {setting} · {out.shape[1]}×{out.shape[0]}")
    s0, s1 = ops.sharpness(img), ops.sharpness(out)
    st.caption(f"Laplacian variance (detail/edge energy): {s0:.0f} → {s1:.0f}. "
               f"RMS contrast: {ops.rms_contrast(img):.1f} → {ops.rms_contrast(out):.1f}. "
               f"Clipped pixels: {ops.clipped_fraction(out):.1%}. These are measurements, not quality scores.")
    download(out, f"p1_{label.rsplit('.', 1)[0]}_{op.replace(' ', '_').replace('/', '')}.png", f"{K}_dl")

    with st.expander("3 · Look inside: channels and histogram"):
        view = st.radio("View", ["B, G, R channels", "H, S, V channels", "grayscale"], horizontal=True, key=f"{K}_view")
        cols = st.columns(3)
        if view.startswith("B"):
            for c, ch, n in zip(cols, ops.bgr_channels(out), "BGR"):
                show(c, ch, f"{n} channel, mean {ch.mean():.0f}")
        elif view.startswith("H"):
            for c, ch, n in zip(cols, ops.hsv_channels(out), ["Hue (0-179)", "Saturation", "Value"]):
                show(c, ch, f"{n}, mean {ch.mean():.0f}")
        else:
            show(cols[0], ops.gray(out), "grayscale = 0.299 R + 0.587 G + 0.114 B")
        fig, ax = plt.subplots(figsize=(8, 2.6))
        for name, hist in ops.histogram(out).items():
            ax.plot(hist, color={"blue": "tab:blue", "green": "tab:green", "red": "tab:red"}.get(name, "k"), label=name)
        ax.set_xlim(0, 255)
        ax.set_xlabel("pixel value")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("What each operation does"):
        st.markdown("""
- **Gaussian / box blur** average each pixel with its neighbours (weighted / equal). They cut noise but also soften every edge.
- **Median blur** takes the median of the neighbourhood: good at salt-and-pepper specks, but it erases fine texture and rounds corners at large k.
- **Bilateral** only averages neighbours of *similar colour*, so strong edges survive while flat areas get smoothed. It is slow and can give a cartoon look.
- **Sharpen** is a convolution that adds the difference between a pixel and its neighbours back in. It boosts real detail *and* noise and compression blocks.
- **Equalisation** spreads the brightness histogram over 0–255 for the whole image; **CLAHE** does it in tiles with a clip limit so noise is not amplified as much.
- **Brightness/contrast** is `out = α·in + β`, clipped to 0–255. Anything pushed past 0 or 255 is lost for good.
""")

    with st.expander("Documented results and failure case"):
        screenshot("p1_03_filter_comparison.png", "Filter comparison on UIEB_36")
        screenshot("p1_05_failure_cases.png", "Failure cases: equalisation, clipping, over-sharpening")


if __name__ == "__main__":
    st.set_page_config(page_title="Pixel & Filter Studio", layout="wide")
    render()
