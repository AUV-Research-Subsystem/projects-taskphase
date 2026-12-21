"""Project 1 - Pixel & Filter Studio: the image operations.

Every function takes and returns an OpenCV image (a NumPy array in BGR order,
dtype uint8) unless it says otherwise. Nothing here changes its input in place.
"""
import cv2
import numpy as np

INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


def info(img):
    """Basic facts about an image array."""
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    return {
        "width": w,
        "height": h,
        "channels": channels,
        "dtype": str(img.dtype),
        "shape": tuple(img.shape),
        "min": int(img.min()),
        "max": int(img.max()),
    }


def to_rgb(img):
    """OpenCV stores colour as BGR; most display libraries expect RGB."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- geometry ----------

def crop(img, x0, y0, x1, y1):
    """Region of interest: rows are y, columns are x. .copy() so edits don't leak back."""
    return img[y0:y1, x0:x1].copy()


def resize(img, scale, interp="linear"):
    h, w = img.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=INTERPOLATIONS[interp])


def rotate(img, angle, keep_size=True):
    """Rotate about the centre. keep_size=False grows the canvas so corners are not cut off."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    if keep_size:
        return cv2.warpAffine(img, m, (w, h))
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh))


def flip(img, mode):
    """mode: 'horizontal', 'vertical' or 'both'."""
    code = {"horizontal": 1, "vertical": 0, "both": -1}[mode]
    return cv2.flip(img, code)


# ---------- colour views ----------

def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def hsv_channels(img):
    """Returns H (0-179 in OpenCV), S (0-255), V (0-255) as three single-channel images."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    return h, s, v


def bgr_channels(img):
    b, g, r = cv2.split(img)
    return b, g, r


def histogram(img):
    """256-bin histogram per channel. Returns dict name -> counts array."""
    if img.ndim == 2:
        return {"gray": cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()}
    return {name: cv2.calcHist([img], [i], None, [256], [0, 256]).ravel()
            for i, name in enumerate(["blue", "green", "red"])}


# ---------- brightness / contrast ----------

def brightness_contrast(img, alpha=1.0, beta=0):
    """out = clip(alpha * in + beta). alpha = contrast gain, beta = brightness shift."""
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def equalize(img):
    """Global histogram equalisation on the luminance (Y) channel only, so hues stay put."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def clahe(img, clip=2.0, tile=8):
    """Contrast Limited Adaptive Histogram Equalisation on the L channel of LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------- smoothing / sharpening ----------

def _odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


def box_blur(img, k=5):
    return cv2.blur(img, (k, k))


def gaussian_blur(img, k=5):
    k = _odd(k)
    return cv2.GaussianBlur(img, (k, k), 0)


def median_blur(img, k=5):
    return cv2.medianBlur(img, _odd(k))


def bilateral(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


SHARPEN_KERNEL = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]], dtype=np.float32)


def sharpen(img, amount=1.0):
    """amount=1 is the classic 3x3 kernel above; larger amounts push the centre harder."""
    k = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32) * amount
    k[1, 1] += 1
    return cv2.filter2D(img, -1, k)


def unsharp_mask(img, k=5, amount=1.0):
    blur = gaussian_blur(img, k)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ---------- simple measurements used in the report ----------

def sharpness(img):
    """Variance of the Laplacian: a rough number for how much fine detail/edge energy there is."""
    g = gray(img) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def rms_contrast(img):
    g = gray(img) if img.ndim == 3 else img
    return float(g.std())


def clipped_fraction(img):
    """Share of pixels sitting at 0 or 255 in any channel (lost detail from clipping)."""
    hit = (img == 0) | (img == 255)
    if img.ndim == 3:
        hit = hit.any(axis=-1)
    return float(hit.mean())
