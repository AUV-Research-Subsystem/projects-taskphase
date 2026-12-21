"""Shared helpers: loading images, synthetic stand-in samples, BGR/RGB handling."""
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(HERE, "sample")
N_SYNTH = 16


def odd(k):
    """Kernel sizes for blur filters must be odd and >= 1."""
    k = int(k)
    return k if k % 2 == 1 else k + 1


def to_rgb(img):
    """OpenCV stores BGR; Streamlit/matplotlib expect RGB. Handles gray (2D) too."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def encode_png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def synthetic(i, size=(480, 360)):
    """Deterministic underwater-LIKE test image (NOT from UIEB).

    Used only so the app runs out-of-the-box. Each one has a water tint, a
    bright/dim region, a seabed texture, orange 'fish', a coral patch whose hue is
    close to the fish, and a thin rope line (a deliberate stress test for blur/edges).
    """
    rng = np.random.default_rng(i)
    w, h = size
    tints = [(185, 120, 40), (140, 165, 45), (115, 90, 30), (205, 175, 95)]
    tint = np.array(tints[i % 4], float)
    depth = np.linspace(1.0, 0.35, h)[:, None, None]
    img = np.ones((h, w, 3)) * tint * depth * (0.55 + 0.09 * (i % 5))
    tex = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    img += (tex[..., None] - 0.5) * (30 + 8 * (i % 4))
    cv2.rectangle(img, (0, int(h * 0.78)), (w, h), (60, 85, 110), -1)  # sandy seabed
    img[int(h * 0.78):] += (tex[int(h * 0.78):, :, None] - 0.5) * 60
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(2 + i % 3):  # orange fish
        c = (int(rng.integers(60, w - 60)), int(rng.integers(40, int(h * 0.65))))
        cv2.ellipse(img, c, (int(rng.integers(22, 40)), int(rng.integers(10, 18))),
                    int(rng.integers(-30, 30)), 0, 360, (30, 120, 235), -1)
        cv2.circle(img, (c[0] + 14, c[1] - 3), 2, (0, 0, 0), -1)
    if i % 3 == 0:  # coral patch with a hue similar to the fish
        cv2.circle(img, (int(w * 0.2), int(h * 0.85)), 38, (40, 130, 215), -1)
    cv2.line(img, (30, int(h * 0.15)), (w - 30, int(h * 0.55)), (205, 215, 220), 2)  # thin rope
    if i % 4 == 1:  # bright shaft of light
        light = np.zeros((h, w), np.float32)
        cv2.fillPoly(light, [np.array([[w // 2, 0], [w // 2 + 90, 0], [w // 2 - 40, h], [w // 2 - 130, h]])], 1)
        light = cv2.GaussianBlur(light, (0, 0), 25)
        img = np.clip(img + light[..., None] * 70, 0, 255).astype(np.uint8)
    noise = rng.normal(0, [2, 6, 12, 4][i % 4], img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def list_samples():
    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.png")) + glob.glob(os.path.join(SAMPLE_DIR, "*.jpg"))
                   + glob.glob(os.path.join(SAMPLE_DIR, "*.jpeg")))
    if files:
        return [os.path.basename(f) for f in files]
    return [f"synthetic_{i + 1:02d}.png" for i in range(N_SYNTH)]


def load_sample(name):
    path = os.path.join(SAMPLE_DIR, name)
    if os.path.exists(path):
        img = cv2.imread(path)  # BGR
        if img is not None:
            h, w = img.shape[:2]
            if max(h, w) > 900:  # keep the app responsive
                s = 900 / max(h, w)
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            return img
    if name.startswith("synthetic_"):
        return synthetic(int(name[10:12]) - 1)
    raise FileNotFoundError(name)


def decode_upload(data):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def pick_image(st):
    """Sidebar image picker shared by all tabs. Returns (name, BGR image)."""
    st.sidebar.header("Image")
    names = list_samples()
    if names[0].startswith("synthetic_"):
        st.sidebar.info("No UIEB images in `sample/`, so synthetic underwater-like stand-ins are shown. "
                        "Upload your own below or add UIEB files to `Week2/sample/`.")
    choice = st.sidebar.selectbox("Shared sample image", names)
    up = st.sidebar.file_uploader("...or upload a photo", type=["png", "jpg", "jpeg"])
    if up is not None:
        img = decode_upload(up.getvalue())
        if img is not None:
            return up.name, img
    return choice, load_sample(choice)
