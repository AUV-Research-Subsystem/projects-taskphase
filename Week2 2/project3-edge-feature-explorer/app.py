"""Project 3 - Edge & Feature Explorer (Streamlit UI)."""
import os
import sys

import cv2
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared import download, load_ops, pick_image, reset_button, screenshot, show  # noqa: E402

ops = load_ops("project3-edge-feature-explorer")
K = "p3"


def edges(gray, method, s):
    if method == "Canny":
        return ops.canny(gray, s["lo"], s["hi"])
    if method == "Canny (auto thresholds)":
        e, _ = ops.auto_canny(gray)
        return e
    if method == "Sobel magnitude":
        return ops.threshold_edges(ops.sobel(gray, s["ksize"])[2], s["t"])
    if method == "Laplacian":
        return ops.threshold_edges(ops.laplacian(gray, s["ksize"]), s["t"])
    if method == "Sobel magnitude (raw)":
        return ops.sobel(gray, s["ksize"])[2]
    return ops.laplacian(gray, s["ksize"])


def render():
    st.header("Project 3 · Edge & Feature Explorer")
    st.info("An edge is a place where brightness changes quickly; a keypoint is a patch distinctive enough "
            "to find again. Both are **visual cues, not labels**: an edge map does not know whether a line is "
            "a fish, a shadow, a wreck or a compression artefact.")
    img, label = pick_image(K, "UIEB_252.png")
    reset_button(K)

    c = st.columns(4)
    view = c[0].selectbox("View transform", ["none", "rotate", "perspective tilt", "pyramid level"], key=f"{K}_view")
    if view == "rotate":
        ang = c[1].slider("Angle", -90, 90, 30, 5, key=f"{K}_ang")
        work, vtxt = ops.rotate(img, ang), f"rotated {ang}°"
    elif view == "perspective tilt":
        tilt = c[1].slider("Tilt", 0.0, 0.6, 0.3, 0.05, key=f"{K}_tilt")
        work, vtxt = ops.perspective(img, tilt), f"tilt {tilt}"
    elif view == "pyramid level":
        lvl = c[1].slider("Level (each halves the size)", 0, 4, 1, key=f"{K}_lvl")
        work = ops.gaussian_pyramid(img, lvl + 1)[-1]
        vtxt = f"pyramid level {lvl} ({work.shape[1]}×{work.shape[0]})"
    else:
        work, vtxt = img, "original"
    blur_kind = c[2].selectbox("Blur first", ["gaussian", "median", "bilateral", "none"], key=f"{K}_bk")
    bk = c[3].slider("Blur kernel", 1, 21, 5, 2, key=f"{K}_bsz")

    gray = ops.to_gray(work)
    g = ops.preblur(gray, blur_kind, bk)

    methods = ["Canny", "Canny (auto thresholds)", "Sobel magnitude", "Laplacian",
               "Sobel magnitude (raw)", "Laplacian (raw)"]
    col_a, col_b = st.columns(2)
    results = []
    for col, default, tag in [(col_a, 0, "a"), (col_b, 2, "b")]:
        with col:
            m = st.selectbox(f"Method {tag.upper()}", methods, default, key=f"{K}_m{tag}")
            s = {"lo": 50, "hi": 150, "ksize": 3, "t": 60}
            if m == "Canny":
                s["lo"], s["hi"] = st.slider("Canny low / high", 0, 400, (50, 150), key=f"{K}_c{tag}")
            elif m != "Canny (auto thresholds)":
                s["ksize"] = st.select_slider("Kernel size", [1, 3, 5, 7], 3, key=f"{K}_ks{tag}")
                if "raw" not in m:
                    s["t"] = st.slider("Edge threshold", 1, 255, 60, key=f"{K}_t{tag}")
            results.append((m, edges(g, m, s), s))

    cols = st.columns(4)
    show(cols[0], work, f"{label} · {vtxt}")
    show(cols[1], g, f"grayscale, {blur_kind} blur k={bk}")
    for col, (m, e, s) in zip(cols[2:], results):
        extra = f" {s['lo']}/{s['hi']}" if m == "Canny" else ""
        show(col, e, f"{m}{extra} · {ops.edge_density(e):.1%} edge pixels")
    download(results[0][1], f"p3_{label.rsplit('.', 1)[0]}_edges.png", f"{K}_dl")

    with st.expander("Optional: ORB keypoints on two views of the same photo"):
        c = st.columns(3)
        ang = c[0].slider("Rotate view B", -180, 180, 30, 5, key=f"{K}_orbang")
        sc = c[1].select_slider("Scale view B", [0.25, 0.5, 0.75, 1.0, 1.5], 1.0, key=f"{K}_orbsc")
        n = c[2].slider("Max keypoints", 100, 3000, 1000, 100, key=f"{K}_orbn")
        b = ops.rotate(img, ang)
        if sc != 1.0:
            b = cv2.resize(b, None, fx=sc, fy=sc)
        ka, kb, good = ops.orb_match(img, b, n)
        inl = ops.ransac_inliers(ka, kb, good)
        show(st, ops.draw_matches(img, ka, b, kb, good),
             f"{len(ka)} / {len(kb)} keypoints · {len(good)} matches pass the ratio test · "
             f"{inl} agree with one geometric transform (RANSAC)")
        st.caption("A match only says two patches look alike. It does not say what the patch is.")

    with st.expander("Documented results and failure cases"):
        screenshot("p3_03_blur_helps_and_hurts.png", "Blur helps (coral texture) and hurts (urchin spines)")
        screenshot("p3_08_failure_low_contrast.png", "Failure: low-contrast outlines missed")


if __name__ == "__main__":
    st.set_page_config(page_title="Edge & Feature Explorer", layout="wide")
    render()
