"""Project 2 - Color & Shape Detective: masks, morphology and contours.

A mask is a single-channel uint8 image where 255 = "selected" and 0 = "not selected".
Nothing in this file knows what an object *is*: it only groups pixels by colour or
brightness and traces the outline of the groups.
"""
import cv2
import numpy as np

# A few starting ranges in OpenCV's HSV scale (H 0-179, S 0-255, V 0-255).
PRESETS = {
    "orange / yellow (fins, sponges, coral)": ((5, 120, 90), (35, 255, 255)),
    "red / pink (coral)": ((160, 60, 60), (10, 255, 255)),  # hue wraps around 0
    "deep blue water": ((95, 150, 40), (125, 255, 255)),
    "green water / algae": ((35, 60, 40), (85, 255, 255)),
    "dark (shadows, black objects)": ((0, 0, 0), (179, 255, 60)),
    "bright, low-saturation (sand, white)": ((0, 0, 170), (179, 60, 255)),
}


def hsv_mask(img, lo, hi):
    """Colour-range threshold. If lo hue > hi hue the range wraps through red (e.g. 160..10)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    (h0, s0, v0), (h1, s1, v1) = lo, hi
    if h0 <= h1:
        return cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    a = cv2.inRange(hsv, (h0, s0, v0), (179, s1, v1))
    b = cv2.inRange(hsv, (0, s0, v0), (h1, s1, v1))
    return cv2.bitwise_or(a, b)


def gray_threshold(img, method="otsu", value=127, block=31, c=5, invert=False, blur=5):
    """Grayscale threshold. method: 'fixed', 'otsu' or 'adaptive'.
    Returns (mask, threshold_used) - threshold_used is None for adaptive (it varies per pixel)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur and blur > 1:
        g = cv2.GaussianBlur(g, (blur | 1, blur | 1), 0)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "fixed":
        t, m = cv2.threshold(g, value, 255, mode)
        return m, float(t)
    if method == "otsu":
        t, m = cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)
        return m, float(t)
    if method == "adaptive":
        m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, block | 1, c)
        return m, None
    raise ValueError(method)


SHAPES = {"rectangle": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
OPS = {"erode": None, "dilate": None,
       "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}


def morph(mask, op="open", k=5, shape="ellipse", iterations=1):
    if op == "none" or k <= 1:
        return mask.copy()
    kernel = cv2.getStructuringElement(SHAPES[shape], (k, k))
    if op == "erode":
        return cv2.erode(mask, kernel, iterations=iterations)
    if op == "dilate":
        return cv2.dilate(mask, kernel, iterations=iterations)
    return cv2.morphologyEx(mask, OPS[op], kernel, iterations=iterations)


def find_contours(mask, min_area=200):
    """Outer contours with simple measurements, largest first."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        perim = cv2.arcLength(c, True)
        out.append({
            "contour": c,
            "area": float(area),
            "bbox": (x, y, w, h),
            "perimeter": float(perim),
            # 1.0 = perfect circle; long thin or ragged shapes score low
            "circularity": float(4 * np.pi * area / perim ** 2) if perim else 0.0,
            "extent": float(area / (w * h)) if w * h else 0.0,  # how much of its box it fills
        })
    out.sort(key=lambda d: -d["area"])
    return out


def overlay(img, mask, color=(255, 0, 255), alpha=0.45):
    """Tint the selected pixels so you can see the mask on top of the photo."""
    tint = np.zeros_like(img)
    tint[:] = color
    blended = cv2.addWeighted(img, 1 - alpha, tint, alpha, 0)
    out = img.copy()
    out[mask > 0] = blended[mask > 0]
    return out


def draw_contours(img, shapes, label=True, max_labels=10):
    out = img.copy()
    t = max(1, round(max(img.shape[:2]) / 400))
    for i, s in enumerate(shapes):
        cv2.drawContours(out, [s["contour"]], -1, (0, 255, 0), t + 1)
        x, y, w, h = s["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), t)
        if label and i < max_labels:
            cv2.putText(out, f"#{i + 1} A={s['area']:.0f}", (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (255, 255, 255), t, cv2.LINE_AA)
    return out


def mask_coverage(mask):
    return float((mask > 0).mean())
