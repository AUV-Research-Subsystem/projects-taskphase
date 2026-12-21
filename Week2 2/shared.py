"""Small helpers shared by the three Streamlit tools (image picker, display, download)."""
import glob
import importlib.util
import os

import cv2
import numpy as np
import streamlit as st

W2 = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(W2, "images")
SHOTS = os.path.join(W2, "screenshots")


def load_ops(folder):
    """Import <folder>/ops.py under a unique name (the three folders all have an ops.py)."""
    spec = importlib.util.spec_from_file_location(f"{folder}.ops", os.path.join(W2, folder, "ops.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_names():
    files = glob.glob(os.path.join(IMG_DIR, "UIEB_*.png"))
    return sorted((os.path.basename(f) for f in files), key=lambda n: int(n[5:-4]))


@st.cache_data
def read_sample(name):
    return cv2.imread(os.path.join(IMG_DIR, name))


def pick_image(key, default="UIEB_594.png"):
    """Sample picker + optional upload. Returns (BGR image, label)."""
    names = sample_names()
    c1, c2 = st.columns([1, 1])
    name = c1.selectbox("Sample image (UIEB raw)", names,
                        index=names.index(default) if default in names else 0, key=f"{key}_pick")
    up = c2.file_uploader("...or upload your own", type=["png", "jpg", "jpeg"], key=f"{key}_up")
    if up is not None:
        data = np.frombuffer(up.read(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img, up.name
        st.warning("Could not decode that file; using the sample instead.")
    return read_sample(name), name


def show(container, img, caption):
    """Display a BGR or single-channel uint8 image correctly."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    container.image(img, caption=caption, width="stretch")


def download(img, fname, key):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        st.download_button("Download result (PNG)", buf.tobytes(), file_name=fname, mime="image/png", key=key)


def reset_button(prefix, label="Reset settings"):
    if st.button(label, key=f"{prefix}_reset"):
        for k in list(st.session_state.keys()):
            if k.startswith(prefix) and not k.endswith(("_pick", "_up", "_reset")):
                del st.session_state[k]
        st.rerun()


def screenshot(name, caption):
    st.image(os.path.join(SHOTS, name), caption=caption, width="stretch")
