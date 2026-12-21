"""Project 2 - Color & Shape Detective."""
import cv2
import numpy as np
import pandas as pd

from common import odd, to_rgb, to_bgr, encode_png

PRESETS = {  # OpenCV HSV: H 0-179, S 0-255, V 0-255
    "Orange (fish-like)": (5, 25, 120, 255, 100, 255),
    "Blue water": (95, 125, 60, 255, 40, 255),
    "Green (plants/algae)": (35, 85, 60, 255, 40, 255),
    "Yellow": (22, 38, 100, 255, 100, 255),
    "Custom": (0, 179, 0, 255, 0, 255),
}
SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}


def hsv_mask(img, hmin, hmax, smin, smax, vmin, vmax):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if hmin <= hmax:
        return cv2.inRange(hsv, (hmin, smin, vmin), (hmax, smax, vmax))
    # hue wraps around (e.g. red = 170..10): union of two ranges
    a = cv2.inRange(hsv, (hmin, smin, vmin), (179, smax, vmax))
    b = cv2.inRange(hsv, (0, smin, vmin), (hmax, smax, vmax))
    return cv2.bitwise_or(a, b)


def gray_mask(img, method="otsu", value=127, block=31, c=5, invert=False):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    t = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "fixed":
        return cv2.threshold(g, value, 255, t)[1]
    if method == "otsu":
        return cv2.threshold(g, 0, 255, t + cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, t, odd(max(block, 3)), c)
    raise ValueError(method)


def morph(mask, op="none", k=5, shape="ellipse", iters=1):
    if op == "none":
        return mask.copy()
    ker = cv2.getStructuringElement(SHAPES[shape], (odd(k), odd(k)))
    flag = {"erode": None, "dilate": None, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}[op]
    if op == "erode":
        return cv2.erode(mask, ker, iterations=iters)
    if op == "dilate":
        return cv2.dilate(mask, ker, iterations=iters)
    return cv2.morphologyEx(mask, flag, ker, iterations=iters)


def find_shapes(mask, min_area=100):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cnts if cv2.contourArea(c) >= min_area]


def draw_shapes(img, cnts, boxes=True):
    out = img.copy()
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    for n, c in enumerate(cnts, 1):
        x, y, w, h = cv2.boundingRect(c)
        if boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 1)
        cv2.putText(out, str(n), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(out, str(n), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out


def overlay(img, mask):
    """Show only masked pixels via bitwise_and, over a dimmed background."""
    kept = cv2.bitwise_and(img, img, mask=mask)
    dim = (img * 0.25).astype(np.uint8)
    return np.where(mask[..., None] > 0, kept, dim)


def measurements(cnts):
    rows = []
    for n, c in enumerate(cnts, 1):
        x, y, w, h = cv2.boundingRect(c)
        per = cv2.arcLength(c, True)
        rows.append({"#": n, "area_px": int(cv2.contourArea(c)), "bbox_w": w, "bbox_h": h,
                     "perimeter_px": round(per, 1),
                     "circularity": round(4 * np.pi * cv2.contourArea(c) / per ** 2, 2) if per else 0})
    return pd.DataFrame(rows)


def method_panel(st, img, key, method, mp):
    """mp = morphology settings dict. Returns (mask, cnts)."""
    if method == "HSV range":
        pre = st.selectbox("Preset", list(PRESETS), key=f"p2pre{key}")
        d = PRESETS[pre]
        h = st.slider("Hue (H)", 0, 179, (d[0], d[1]), key=f"p2h{key}{pre}")
        s = st.slider("Saturation (S)", 0, 255, (d[2], d[3]), key=f"p2s{key}{pre}")
        v = st.slider("Value (V)", 0, 255, (d[4], d[5]), key=f"p2v{key}{pre}")
        m = hsv_mask(img, h[0], h[1], s[0], s[1], v[0], v[1])
        desc = f"HSV H{h} S{s} V{v}"
    else:
        gm = st.selectbox("Grayscale method", ["otsu", "fixed", "adaptive"], key=f"p2gm{key}")
        inv = st.checkbox("Invert", key=f"p2inv{key}")
        val, blk, cc = 127, 31, 5
        if gm == "fixed":
            val = st.slider("Threshold", 0, 255, 127, key=f"p2fx{key}")
        if gm == "adaptive":
            blk = st.slider("Block size", 3, 101, 31, 2, key=f"p2bl{key}")
            cc = st.slider("C", -20, 20, 5, key=f"p2c{key}")
        m = gray_mask(img, gm, val, blk, cc, inv)
        desc = f"gray {gm} value={val} block={blk} C={cc} invert={inv}"
    m = morph(m, **mp)
    return m, desc


def render(st, name, img):
    st.header("Project 2 - Color & Shape Detective")
    st.caption("Isolate pixels by colour or brightness, clean the mask, then outline the blobs. "
               "Contours outline *connected white pixels* - they do **not** know what an object is.")
    with st.expander("What are hue, saturation and value?"):
        st.markdown("""
- **Hue (H)**: the colour itself as an angle, 0-179 in OpenCV (red ~0, orange ~15, yellow ~30, green ~60, blue ~110). It wraps: red sits at both ends.
- **Saturation (S)**: how pure the colour is. 0 is grey/white, 255 is vivid. Murky water lowers S.
- **Value (V)**: brightness. 0 is black, 255 is brightest. Shadows and depth lower V.
- HSV helps because *lighting changes mostly V*, so you can pick a colour range that stays more stable than RGB ranges. It still fails when the water tint itself shifts hue.
""")
    mc = st.columns(4)
    mop = mc[0].selectbox("Morphology", ["none", "erode", "dilate", "open", "close"], index=3, key="p2mop")
    mk = mc[1].slider("Kernel size", 1, 31, 5, 2, key="p2mk")
    msh = mc[2].selectbox("Kernel shape", list(SHAPES), index=1, key="p2msh")
    mit = mc[3].slider("Iterations", 1, 5, 1, key="p2mit")
    mp = dict(op=mop, k=mk, shape=msh, iters=mit)
    min_area = st.slider("Ignore contours smaller than (px area)", 0, 5000, 150, 50, key="p2min")
    boxes = st.checkbox("Draw bounding boxes", True, key="p2box")

    ca, cb = st.columns(2)
    with ca:
        st.markdown("### Method A")
        ma, da = method_panel(st, img, "a", "HSV range", mp)
    with cb:
        st.markdown("### Method B")
        mb, db = method_panel(st, img, "b", "Grayscale threshold", mp)

    for col, m, d, tag in [(ca, ma, da, "A"), (cb, mb, db, "B")]:
        cnts = find_shapes(m, min_area)
        with col:
            r = st.columns(3)
            r[0].image(to_rgb(img), caption="Original", width='stretch')
            r[1].image(m, caption=f"Mask {tag}", width='stretch')
            r[2].image(to_rgb(overlay(img, m)), caption="Mask overlay", width='stretch')
            out = draw_shapes(img, cnts, boxes)
            st.image(to_rgb(out), caption=f"{tag}: {len(cnts)} contour(s) - {d} | morph={mp}",
                     width='stretch')
            if cnts:
                st.dataframe(measurements(cnts), hide_index=True, width='stretch')
            st.download_button(f"Download mask {tag}", encode_png(m), f"mask_{tag}_{name}.png", "image/png", key=f"p2dl{tag}")
    st.warning("Thresholding + contours measure **pixels that passed a rule**. A contour area is in pixels "
               "(not cm), says nothing about species or identity, and merges/splits objects whenever colours, "
               "shadows or texture say so. Always check the overlay by eye.")
