"""Project 3 - Edge & Feature Explorer: gradients, edges, scale and keypoints.

An edge map marks where brightness changes quickly. A keypoint marks a small patch
that is distinctive enough to find again. Neither says what the patch belongs to.
"""
import cv2
import numpy as np


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def preblur(gray, kind="gaussian", k=5):
    if kind == "none" or k <= 1:
        return gray
    k = k | 1
    if kind == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if kind == "median":
        return cv2.medianBlur(gray, k)
    if kind == "bilateral":
        return cv2.bilateralFilter(gray, k, 50, 50)
    raise ValueError(kind)


def _to_u8(mag):
    mag = np.abs(mag)
    top = np.percentile(mag, 99.5) or 1.0
    return np.clip(mag / top * 255, 0, 255).astype(np.uint8)


def sobel(gray, ksize=3):
    """Returns (gx, gy, magnitude) as display-ready uint8 images."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    return _to_u8(gx), _to_u8(gy), _to_u8(np.hypot(gx, gy))


def laplacian(gray, ksize=3):
    return _to_u8(cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize))


def threshold_edges(mag_u8, t=60):
    """Turn a gradient magnitude into a binary edge map (simple cut, no thinning)."""
    return np.where(mag_u8 >= t, 255, 0).astype(np.uint8)


def canny(gray, low=50, high=150, aperture=3, l2=True):
    return cv2.Canny(gray, low, high, apertureSize=aperture, L2gradient=l2)


def auto_canny(gray, sigma=0.33):
    """Pick Canny thresholds around the median brightness - a common starting rule."""
    v = float(np.median(gray))
    lo, hi = int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v))
    return canny(gray, lo, hi), (lo, hi)


def edge_density(edges):
    return float((edges > 0).mean())


# ---------- scale / geometry ----------

def gaussian_pyramid(img, levels=4):
    out = [img]
    for _ in range(levels - 1):
        out.append(cv2.pyrDown(out[-1]))
    return out


def laplacian_pyramid(img, levels=4):
    g = gaussian_pyramid(img, levels)
    lap = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap.append(cv2.subtract(g[i], up))
    lap.append(g[-1])
    return lap


def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h))


def perspective(img, tilt=0.25):
    """Squeeze the top edge inwards to fake looking at the scene from a lower angle."""
    h, w = img.shape[:2]
    d = tilt * w / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d, 0], [w - d, 0], [w, h], [0, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))


# ---------- keypoints (optional stretch) ----------

def orb_match(img_a, img_b, n=1000, ratio=0.75):
    """Detect ORB keypoints in both images and keep matches that pass Lowe's ratio test.
    Returns (keypoints_a, keypoints_b, good_matches)."""
    orb = cv2.ORB_create(nfeatures=n)
    ka, da = orb.detectAndCompute(to_gray(img_a), None)
    kb, db = orb.detectAndCompute(to_gray(img_b), None)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return ka, kb, []
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return ka, kb, good


def ransac_inliers(ka, kb, matches, thresh=5.0):
    """How many matches agree with one single homography (a geometric sanity check)."""
    if len(matches) < 4:
        return 0
    src = np.float32([ka[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh)
    return int(mask.sum()) if mask is not None else 0


def draw_matches(img_a, ka, img_b, kb, matches, max_draw=60):
    m = sorted(matches, key=lambda x: x.distance)[:max_draw]
    return cv2.drawMatches(img_a, ka, img_b, kb, m, None,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
