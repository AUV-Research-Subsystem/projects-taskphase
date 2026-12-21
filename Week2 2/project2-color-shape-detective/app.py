"""Project 2 - Color & Shape Detective (Streamlit UI)."""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared import download, load_ops, pick_image, reset_button, screenshot, show  # noqa: E402

ops = load_ops("project2-color-shape-detective")
K = "p2"


def render():
    st.header("Project 2 · Color & Shape Detective")
    st.info("Thresholding and contours **do not recognise objects**. They select pixels by colour or "
            "brightness and trace the outline of whatever blobs result. A blob of orange pixels may be a "
            "sea fan, a diver's suit or lit-up reef; the tool cannot tell.")
    img, label = pick_image(K, "UIEB_594.png")
    reset_button(K)

    with st.expander("What hue, saturation and value mean", expanded=False):
        st.markdown("""
- **Hue (H)** is *which* colour, as an angle on the colour wheel. OpenCV stores it as 0–179 (degrees ÷ 2):
  red ≈ 0 and 170–179, orange ≈ 10–20, yellow ≈ 25–35, green ≈ 40–80, blue ≈ 100–125. Red sits at both ends,
  so a red range must **wrap** (e.g. 160 → 10).
- **Saturation (S)** is *how much* colour versus grey (0 = grey/white, 255 = pure colour).
  Hazy water pulls everything towards low saturation.
- **Value (V)** is *how bright* (0 = black). Shadows and depth lower V without changing the object.

Underwater, the water itself tints everything blue/green, so a "yellow" fin can measure as hue ≈ 41 instead of ≈ 30.
""")

    method = st.radio("Thresholding approach", ["HSV colour range", "grayscale: Otsu", "grayscale: fixed",
                                                "grayscale: adaptive"], horizontal=True, key=f"{K}_method")
    if method == "HSV colour range":
        preset = st.selectbox("Start from a preset", list(ops.PRESETS), key=f"{K}_preset")
        (h0, s0, v0), (h1, s1, v1) = ops.PRESETS[preset]
        c = st.columns(3)
        # two separate hue sliders so a wrap-around range (low > high) is possible
        h_lo = c[0].slider("Hue low (0-179)", 0, 179, h0, key=f"{K}_h0")
        h_hi = c[0].slider("Hue high", 0, 179, h1, key=f"{K}_h1")
        s_lo, s_hi = c[1].slider("Saturation", 0, 255, (s0, s1), key=f"{K}_s")
        v_lo, v_hi = c[2].slider("Value", 0, 255, (v0, v1), key=f"{K}_v")
        mask = ops.hsv_mask(img, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
        setting = f"H {h_lo}–{h_hi}, S {s_lo}–{s_hi}, V {v_lo}–{v_hi}"
    else:
        kind = method.split(": ")[1].lower()
        c = st.columns(4)
        inv = c[0].checkbox("Invert (select dark)", key=f"{K}_inv")
        blur = c[1].slider("Blur before threshold", 1, 15, 5, 2, key=f"{K}_gblur")
        value = c[2].slider("Fixed threshold", 0, 255, 127, key=f"{K}_t") if kind == "fixed" else 127
        block = c[2].slider("Adaptive block size", 3, 151, 51, 2, key=f"{K}_blk") if kind == "adaptive" else 31
        cc = c[3].slider("Adaptive C", -20, 20, 5, key=f"{K}_c") if kind == "adaptive" else 5
        mask, t = ops.gray_threshold(img, kind, value, block, cc, inv, blur)
        setting = f"{kind}{' inv' if inv else ''}, blur {blur}" + (f", T={t:.0f}" if t is not None else f", block {block}, C {cc}")

    c = st.columns(4)
    op = c[0].selectbox("Morphology", ["none", "erode", "dilate", "open", "close"], 3, key=f"{K}_op")
    k = c[1].slider("Kernel size", 1, 41, 5, 2, key=f"{K}_k")
    shape = c[2].selectbox("Kernel shape", list(ops.SHAPES), 1, key=f"{K}_shape")
    it = c[3].slider("Iterations", 1, 5, 1, key=f"{K}_it")
    clean = ops.morph(mask, op, k, shape, it)
    min_area = st.slider("Ignore contours smaller than (px²)", 0, 5000, 300, 50, key=f"{K}_min")
    shapes = ops.find_contours(clean, min_area)
    result = ops.draw_contours(ops.overlay(img, clean), shapes)

    cols = st.columns(3)
    show(cols[0], img, f"Original · {label}")
    show(cols[1], clean, f"Mask · {setting} · {op} k={k} · {ops.mask_coverage(clean):.1%} of pixels")
    show(cols[2], result, f"Overlay + {len(shapes)} contours ≥ {min_area} px²")
    download(result, f"p2_{label.rsplit('.', 1)[0]}_contours.png", f"{K}_dl")

    if shapes:
        st.dataframe(pd.DataFrame([{
            "#": i + 1, "area px²": round(s["area"]), "bbox w×h": f"{s['bbox'][2]}×{s['bbox'][3]}",
            "perimeter": round(s["perimeter"]), "circularity": round(s["circularity"], 2),
            "extent (area/box)": round(s["extent"], 2)} for i, s in enumerate(shapes[:15])]),
            hide_index=True, width="stretch")
        st.caption("Area is counted in pixels of *this image*, so it changes with distance, resolution and "
                   "camera angle. It says nothing about what the blob is.")

    with st.expander("Documented results and failure cases"):
        screenshot("p2_02_hsv_vs_gray_threshold.png", "HSV vs Otsu vs adaptive")
        screenshot("p2_03_morphology.png", "Morphology on one mask")
        screenshot("p2_04_failure_cases.png", "Failures: similar colours, dark lighting")


if __name__ == "__main__":
    st.set_page_config(page_title="Color & Shape Detective", layout="wide")
    render()
