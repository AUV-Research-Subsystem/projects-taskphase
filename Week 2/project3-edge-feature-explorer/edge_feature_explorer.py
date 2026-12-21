"""Project 3 - Edge & Feature Explorer."""
import cv2
import numpy as np

from common import odd, to_rgb, to_bgr


def gray_of(img, blur_k=0):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (odd(blur_k), odd(blur_k)), 0) if blur_k and blur_k > 1 else g


def sobel(gray, ksize=3, thresh=60):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=odd(ksize))
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=odd(ksize))
    mag = cv2.magnitude(gx, gy)
    mag = cv2.convertScaleAbs(mag * (255.0 / max(mag.max(), 1e-6)))
    return (mag > thresh).astype(np.uint8) * 255


def laplacian(gray, ksize=3, thresh=30):
    lap = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F, ksize=odd(ksize)))
    lap = cv2.convertScaleAbs(lap * (255.0 / max(lap.max(), 1)))
    return (lap > thresh).astype(np.uint8) * 255


def canny(gray, t1=60, t2=150):
    return cv2.Canny(gray, t1, t2)


def edges(img, method, blur_k=0, **p):
    g = gray_of(img, blur_k)
    if method == "Sobel":
        return sobel(g, p.get("ksize", 3), p.get("thresh", 60))
    if method == "Laplacian":
        return laplacian(g, p.get("ksize", 3), p.get("thresh", 30))
    return canny(g, p.get("t1", 60), p.get("t2", 150))


def pyramid(img, levels):
    out = [img]
    for _ in range(levels):
        out.append(cv2.pyrDown(out[-1]))
    return out


def transform(img, angle=0, scale=1.0, persp=0.0):
    h, w = img.shape[:2]
    out = img
    if angle or scale != 1.0:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        out = cv2.warpAffine(out, M, (w, h))
    if persp:
        d = persp * w
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[d, 0], [w - d, 0], [w, h], [0, h]])
        out = cv2.warpPerspective(out, cv2.getPerspectiveTransform(src, dst), (w, h))
    return out


def orb_match(img1, img2, nfeatures=500, max_dist=50):
    orb = cv2.ORB_create(nfeatures)
    g1, g2 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return len(k1 or []), len(k2 or []), [], None
    ms = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)
    good = [m for m in ms if m.distance <= max_dist]
    vis = cv2.drawMatches(img1, k1, img2, k2, good[:60], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return len(k1), len(k2), good, vis


def edge_controls(st, key, default):
    m = st.selectbox("Edge method", ["Sobel", "Laplacian", "Canny"], index=default, key=f"p3m{key}")
    p = {}
    if m in ("Sobel", "Laplacian"):
        p["ksize"] = st.select_slider("Kernel size", [1, 3, 5, 7], 3, key=f"p3k{key}")
        p["thresh"] = st.slider("Threshold on gradient magnitude (0-255)", 5, 250, 60 if m == "Sobel" else 30,
                                key=f"p3t{key}{m}")
    else:
        t = st.slider("Canny low / high threshold", 0, 400, (60, 150), key=f"p3c{key}")
        p["t1"], p["t2"] = t
    return m, p


def render(st, name, img):
    st.header("Project 3 - Edge & Feature Explorer")
    st.caption("Edges are places where brightness changes quickly. They are a visual cue, not a label for an object.")
    c = st.columns(4)
    blur_k = c[0].slider("Pre-blur (Gaussian kernel, 0/1 = off)", 0, 31, 0, key="p3blur")
    angle = c[1].slider("Rotate (deg)", -90, 90, 0, key="p3an")
    scale = c[2].slider("Zoom", 0.5, 2.0, 1.0, 0.1, key="p3sc")
    persp = c[3].slider("Perspective squeeze", 0.0, 0.3, 0.0, 0.02, key="p3pe")
    view = transform(img, angle, scale, persp)

    ca, cb = st.columns(2)
    with ca:
        st.markdown("### Method A")
        ma, pa = edge_controls(st, "a", 0)
    with cb:
        st.markdown("### Method B")
        mb, pb = edge_controls(st, "b", 2)

    ea, eb = edges(view, ma, blur_k, **pa), edges(view, mb, blur_k, **pb)
    r = st.columns(4)
    r[0].image(to_rgb(view), caption="Original (after transform)", width='stretch')
    r[1].image(gray_of(view), caption="Grayscale", width='stretch')
    r[2].image(ea, caption=f"A: {ma} {pa} pre-blur={blur_k}", width='stretch')
    r[3].image(eb, caption=f"B: {mb} {pb} pre-blur={blur_k}", width='stretch')
    st.caption(f"Image: `{name}`. Edge pixels: A = {int((ea > 0).sum())}, B = {int((eb > 0).sum())} "
               "(a count of white pixels, a rough measure of 'how busy' the result is).")

    st.subheader("Image pyramid: the same edge detector at different scales")
    lv = st.slider("Pyramid levels (each halves width and height)", 0, 4, 2, key="p3lv")
    pyr = pyramid(view, lv)
    cols = st.columns(lv + 1)
    for i, (col, im) in enumerate(zip(cols, pyr)):
        e = edges(im, mb, blur_k, **pb)
        col.image(to_rgb(im), caption=f"Level {i}: {im.shape[1]}x{im.shape[0]}", width='stretch')
        col.image(e, caption=f"{mb} edges, {int((e > 0).sum())} px", width='stretch')
    st.caption("Small scales keep coarse shapes and lose fine texture; vision systems use several scales so objects "
               "of different sizes can be found.")

    with st.expander("Optional: ORB keypoints on the original and the rotated/transformed view"):
        n = st.slider("Max features", 100, 2000, 500, 100, key="p3orbn")
        dist = st.slider("Max Hamming distance for a 'good' match", 10, 100, 50, key="p3orbd")
        a = angle if angle else 30
        other = transform(img, a, 1.0, 0.0)
        k1, k2, good, vis = orb_match(img, other, n, dist)
        st.write(f"Keypoints: original={k1}, rotated by {a} deg={k2}, good matches (distance <= {dist}): **{len(good)}**")
        if vis is not None:
            st.image(to_rgb(vis), width='stretch')
        st.caption("Matches are similar-looking patches. They do not tell you what the object is, and on repetitive "
                   "textures (sand, water) many can be wrong.")
    st.warning("An edge or keypoint is a **visual cue**, not a semantic label: nothing here says 'fish' or 'rock'.")
