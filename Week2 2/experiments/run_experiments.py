"""Runs every experiment in the Week 2 report and writes the figures to ../screenshots/
and the measurements to results.csv.

    python experiments/run_experiments.py      (run from the Week2/ folder)

Each figure title carries the image filename and the exact settings used, so the
report can be read without running anything.
"""
import csv
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W2 = os.path.dirname(HERE)
IMG_DIR = os.path.join(W2, "images")
OUT = os.path.join(W2, "screenshots")
os.makedirs(OUT, exist_ok=True)


def load_ops(folder):
    import importlib.util
    spec = importlib.util.spec_from_file_location(folder, os.path.join(W2, folder, "ops.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p1 = load_ops("project1-pixel-filter-studio")
p2 = load_ops("project2-color-shape-detective")
p3 = load_ops("project3-edge-feature-explorer")

SAMPLE = [0, 18, 36, 162, 180, 252, 270, 306, 378, 396, 414, 504, 594, 612, 666, 846]
ROWS = []


def load(i):
    return cv2.imread(os.path.join(IMG_DIR, f"UIEB_{i}.png"))


def name(i):
    return f"UIEB_{i}.png"


def log(project, image, operation, settings, **metrics):
    ROWS.append({"project": project, "image": image, "operation": operation, "settings": settings,
                 "measurements": "; ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}"
                                           for k, v in metrics.items())})


def show(ax, img, title, cmap=None):
    if img.ndim == 3:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(img, cmap=cmap or "gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, fname, suptitle):
    fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=90)
    plt.close(fig)
    print("wrote", fname)


# =====================================================================
# PROJECT 1 - Pixel & Filter Studio
# =====================================================================

def p1_inspect():
    i = 306
    img = load(i)
    inf = p1.info(img)
    b, g, r = p1.bgr_channels(img)
    h, s, v = p1.hsv_channels(img)
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    show(ax[0, 0], img, f"Correct: BGR->RGB before display\nshape={inf['shape']} dtype={inf['dtype']}")
    ax[0, 1].imshow(img)  # deliberately wrong: BGR array shown as if it were RGB
    ax[0, 1].set_title("Wrong: BGR array shown as RGB\n(blue water turns orange-brown)", fontsize=9)
    ax[0, 1].axis("off")
    show(ax[0, 2], r, f"Red channel (mean {r.mean():.0f})")
    show(ax[0, 3], b, f"Blue channel (mean {b.mean():.0f})")
    show(ax[1, 0], h, "Hue (0-179): almost one value = one colour", cmap="hsv")
    ax[1, 0].images[0].set_clim(0, 179)
    show(ax[1, 1], s, f"Saturation (mean {s.mean():.0f})")
    show(ax[1, 2], v, f"Value (mean {v.mean():.0f})")
    hist = p1.histogram(img)
    for k, c in zip(["blue", "green", "red"], ["tab:blue", "tab:green", "tab:red"]):
        ax[1, 3].plot(hist[k], color=c, label=k)
    ax[1, 3].set_xlim(0, 255)
    ax[1, 3].set_title("Per-channel histogram", fontsize=9)
    ax[1, 3].legend(fontsize=8)
    log("P1", name(i), "inspect", "none", width=inf["width"], height=inf["height"],
        channels=inf["channels"], mean_b=float(b.mean()), mean_g=float(g.mean()), mean_r=float(r.mean()),
        red_pixels_below_20=float((r < 20).mean()))
    save(fig, "p1_01_inspect_channels.png",
         f"P1 · {name(i)} · image info, BGR vs RGB, channels, HSV and histogram")


def p1_geometry():
    i = 252
    img = load(i)
    x0, y0, x1, y1 = 60, 50, 140, 110
    roi = p1.crop(img, x0, y0, x1, y1)
    boxed = img.copy()
    cv2.rectangle(boxed, (x0, y0), (x1, y1), (0, 255, 255), 2)
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5))
    show(ax[0, 0], boxed, f"Original {img.shape[1]}x{img.shape[0]}, crop box x{x0}:{x1}, y{y0}:{y1}")
    for a, interp in zip(ax[0, 1:], ["nearest", "linear", "cubic"]):
        up = p1.resize(roi, 6, interp)
        show(a, up, f"Crop upscaled x6, interpolation={interp}\n{up.shape[1]}x{up.shape[0]}")
        log("P1", name(i), "crop+resize x6", f"crop=({x0},{y0})-({x1},{y1}) interp={interp}",
            sharpness=p1.sharpness(up))
    show(ax[1, 0], p1.rotate(img, 30, keep_size=True), "rotate 30°, keep size\n(corners cut off)")
    show(ax[1, 1], p1.rotate(img, 30, keep_size=False), "rotate 30°, expand canvas\n(black fill added)")
    show(ax[1, 2], p1.flip(img, "horizontal"), "flip horizontal")
    # Downscale then upscale: what interpolation can't bring back
    tex = load(414)
    small = p1.resize(tex, 0.25, "nearest")
    small_a = p1.resize(tex, 0.25, "area")
    both = np.hstack([p1.resize(small, 4, "nearest")[100:300, 100:300], p1.resize(small_a, 4, "nearest")[100:300, 100:300]])
    show(ax[1, 3], both, "UIEB_414 shrunk to 25%: nearest (left)\nvs area (right) - nearest aliases")
    log("P1", name(414), "downscale 0.25", "nearest vs area",
        sharp_nearest=p1.sharpness(small), sharp_area=p1.sharpness(small_a))
    save(fig, "p1_02_geometry_interpolation.png",
         f"P1 · {name(i)} (+UIEB_414) · crop, resize interpolation, rotate, flip")


def p1_filters():
    i = 36
    img = load(i)
    k = 7
    outs = [
        ("original", img),
        (f"box blur k={k}", p1.box_blur(img, k)),
        (f"Gaussian k={k}", p1.gaussian_blur(img, k)),
        (f"median k={k}", p1.median_blur(img, k)),
        ("bilateral d=9, σc=75, σs=75", p1.bilateral(img, 9, 75, 75)),
        ("sharpen (3x3, amount 1)", p1.sharpen(img, 1.0)),
    ]
    ys, xs = slice(250, 400), slice(180, 380)  # a patch of coral edge + texture
    fig, ax = plt.subplots(2, 6, figsize=(20, 6.5))
    base = p1.sharpness(img)
    for j, (t, o) in enumerate(outs):
        sh = p1.sharpness(o)
        show(ax[0, j], o, f"{t}\nLaplacian var {sh:.0f} ({sh / base:.0%} of orig)")
        show(ax[1, j], o[ys, xs], "zoom x180:380, y250:400")
        log("P1", name(i), t, f"k={k}" if "k=" in t else t, laplacian_var=sh, ratio_to_original=sh / base)
    save(fig, "p1_03_filter_comparison.png",
         f"P1 · {name(i)} · four smoothing filters and a sharpen kernel on the same photo")


def p1_kernel_and_contrast():
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    i = 414
    img = load(i)
    show(ax[0, 0], img, f"{name(i)} original")
    for a, k in zip(ax[0, 1:], [3, 9, 21]):
        o = p1.median_blur(img, k)
        sh = p1.sharpness(o)
        show(a, o, f"median blur k={k}\nLaplacian var {sh:.0f}")
        log("P1", name(i), "median blur sweep", f"k={k}", laplacian_var=sh)
    i2 = 180
    img2 = load(i2)
    show(ax[1, 0], img2, f"{name(i2)} original (hazy)\nRMS contrast {p1.rms_contrast(img2):.1f}")
    for a, clip in zip(ax[1, 1:], [1.0, 2.5, 12.0]):
        o = p1.clahe(img2, clip, 8)
        show(a, o, f"CLAHE clip={clip}, tile=8\nRMS contrast {p1.rms_contrast(o):.1f}, "
                   f"Laplacian var {p1.sharpness(o):.0f}")
        log("P1", name(i2), "CLAHE sweep", f"clip={clip} tile=8", rms_contrast=p1.rms_contrast(o),
            laplacian_var=p1.sharpness(o))
    save(fig, "p1_04_kernel_and_contrast_sweeps.png",
         "P1 · changing one parameter: median kernel size (top) and CLAHE clip limit (bottom)")


def p1_failures():
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    i = 306
    img = load(i)
    eq = p1.equalize(img)
    cl = p1.clahe(img, 2.0, 8)
    show(ax[0, 0], img, f"{name(i)} original")
    show(ax[0, 1], eq, "global equalizeHist on Y channel\nbanding + blocky compression noise in water")
    show(ax[0, 2], cl, "CLAHE clip=2, tile=8 (gentler)")
    log("P1", name(i), "equalizeHist (Y)", "global", rms_before=p1.rms_contrast(img),
        rms_after=p1.rms_contrast(eq), laplacian_before=p1.sharpness(img), laplacian_after=p1.sharpness(eq))
    i2 = 504
    img2 = load(i2)
    bc = p1.brightness_contrast(img2, 2.2, -60)
    show(ax[1, 0], img2, f"{name(i2)} original (murky green)\nclipped px {p1.clipped_fraction(img2):.1%}")
    show(ax[1, 1], bc, f"contrast α=2.2, brightness β=-60\nclipped px {p1.clipped_fraction(bc):.1%}")
    sh = p1.sharpen(img2, 2.0)
    show(ax[1, 2], sh, f"sharpen amount=2\nLaplacian var {p1.sharpness(img2):.0f} -> {p1.sharpness(sh):.0f} "
                       "(mostly noise)")
    log("P1", name(i2), "brightness/contrast", "alpha=2.2 beta=-60",
        clipped_before=p1.clipped_fraction(img2), clipped_after=p1.clipped_fraction(bc))
    log("P1", name(i2), "sharpen", "amount=2", laplacian_before=p1.sharpness(img2), laplacian_after=p1.sharpness(sh))
    save(fig, "p1_05_failure_cases.png",
         "P1 · failure cases: equalisation amplifies compression noise; strong contrast clips; sharpening boosts noise")


def p1_six():
    ids = [0, 18, 180, 270, 504, 612, 666, 846]
    fig, ax = plt.subplots(4, 4, figsize=(16, 13))
    for n, i in enumerate(ids):
        img = load(i)
        o = p1.clahe(img, 2.0, 8)
        r, c = divmod(n, 2)
        show(ax[r, c * 2], img, f"{name(i)}  RMS {p1.rms_contrast(img):.1f}")
        show(ax[r, c * 2 + 1], o, f"CLAHE 2.0/8  RMS {p1.rms_contrast(o):.1f}")
        log("P1", name(i), "CLAHE", "clip=2 tile=8", rms_before=p1.rms_contrast(img), rms_after=p1.rms_contrast(o),
            mean_r_before=float(img[..., 2].mean()), mean_r_after=float(o[..., 2].mean()))
    save(fig, "p1_06_clahe_on_eight_images.png",
         "P1 · the same CLAHE setting on 8 images: helps hazy/dark ones, cannot restore missing red")


# =====================================================================
# PROJECT 2 - Color & Shape Detective
# =====================================================================

ORANGE = ((5, 120, 90), (25, 255, 255))


def p2_main():
    i = 594
    img = load(i)
    lo, hi = ORANGE
    m = p2.hsv_mask(img, lo, hi)
    mc = p2.morph(m, "open", 5, "ellipse")
    mc = p2.morph(mc, "close", 9, "ellipse")
    shapes = p2.find_contours(mc, 300)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    show(ax[0], img, f"{name(i)} original")
    show(ax[1], m, f"HSV mask H{lo[0]}-{hi[0]} S{lo[1]}-{hi[1]} V{lo[2]}-{hi[2]}\ncoverage {p2.mask_coverage(m):.1%}")
    show(ax[2], mc, "open k=5 then close k=9 (ellipse)")
    show(ax[3], p2.draw_contours(p2.overlay(img, mc), shapes),
         f"{len(shapes)} contours ≥300 px²; largest area {shapes[0]['area']:.0f}, "
         f"box {shapes[0]['bbox'][2]}x{shapes[0]['bbox'][3]}")
    for s in shapes[:3]:
        log("P2", name(i), "HSV range + open5 + close9", f"lo={lo} hi={hi}", area=s["area"],
            bbox_w=s["bbox"][2], bbox_h=s["bbox"][3], circularity=s["circularity"], extent=s["extent"])
    save(fig, "p2_01_hsv_mask_contours.png", f"P2 · {name(i)} · orange colour range -> mask -> cleaned -> contours")


def p2_compare():
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.5))
    for row, i in enumerate([666, 612]):
        img = load(i)
        if i == 666:
            lo, hi = ((10, 120, 90), (35, 255, 255))
            inv = False
        else:
            lo, hi = ((0, 0, 0), (179, 255, 45))  # "very dark" range for the black urchin
            inv = True
        hm = p2.morph(p2.hsv_mask(img, lo, hi), "open", 5)
        om, t = p2.gray_threshold(img, "otsu", invert=inv)
        am, _ = p2.gray_threshold(img, "adaptive", block=51, c=5, invert=inv)
        show(ax[row, 0], img, f"{name(i)} original")
        show(ax[row, 1], p2.overlay(img, hm), f"HSV H{lo[0]}-{hi[0]} S{lo[1]}-{hi[1]} V{lo[2]}-{hi[2]} + open5\n"
                                              f"coverage {p2.mask_coverage(hm):.1%}")
        show(ax[row, 2], p2.overlay(img, om), f"Otsu{' inverted' if inv else ''} (auto T={t:.0f}, blur 5)\n"
                                              f"coverage {p2.mask_coverage(om):.1%}")
        show(ax[row, 3], p2.overlay(img, am), f"adaptive Gaussian block=51 C=5{' inv' if inv else ''}\n"
                                              f"coverage {p2.mask_coverage(am):.1%}")
        log("P2", name(i), "HSV vs Otsu vs adaptive", f"hsv lo={lo} hi={hi}; otsu inv={inv}",
            hsv_cov=p2.mask_coverage(hm), otsu_T=t, otsu_cov=p2.mask_coverage(om), adaptive_cov=p2.mask_coverage(am))
    save(fig, "p2_02_hsv_vs_gray_threshold.png",
         "P2 · HSV colour range vs Otsu vs adaptive grayscale threshold on the same images")


def p2_morph():
    i = 666
    img = load(i)
    m = p2.hsv_mask(img, (10, 120, 90), (35, 255, 255))
    ops = [("raw mask", m)] + [(f"{op} k=7", p2.morph(m, op, 7, "ellipse")) for op in ["erode", "dilate", "open", "close"]]
    ops.append(("close k=31 (too big)", p2.morph(m, "close", 31, "ellipse")))
    fig, ax = plt.subplots(2, 6, figsize=(21, 6.5))
    for j, (t, mm) in enumerate(ops):
        sh = p2.find_contours(mm, 50)
        show(ax[0, j], mm, f"{t}\n{len(sh)} contours ≥50 px², cov {p2.mask_coverage(mm):.1%}")
        show(ax[1, j], p2.draw_contours(img, sh, label=False), f"largest area {sh[0]['area']:.0f}" if sh else "none")
        log("P2", name(i), "morphology", t, n_contours=len(sh), coverage=p2.mask_coverage(mm),
            largest_area=sh[0]["area"] if sh else 0.0)
    save(fig, "p2_03_morphology.png", f"P2 · {name(i)} · erosion, dilation, opening and closing on one HSV mask")


def p2_failures():
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    i = 846
    img = load(i)
    lo, hi = ((15, 120, 90), (35, 255, 255))
    m = p2.morph(p2.hsv_mask(img, lo, hi), "open", 5)
    sh = p2.find_contours(m, 200)
    show(ax[0, 0], img, f"{name(i)} original: yellow object in yellow-green water")
    show(ax[0, 1], m, f"HSV H{lo[0]}-{hi[0]} S{lo[1]}+ V{lo[2]}+ open5\ncoverage {p2.mask_coverage(m):.1%}")
    show(ax[0, 2], p2.draw_contours(img, sh), f"largest contour area {sh[0]['area']:.0f}: object + water merged")
    om, t = p2.gray_threshold(img, "otsu")
    show(ax[0, 3], p2.overlay(img, om), f"Otsu T={t:.0f}: bright water also selected\ncoverage {p2.mask_coverage(om):.1%}")
    log("P2", name(i), "FAIL similar colours", f"lo={lo} hi={hi}", hsv_cov=p2.mask_coverage(m),
        largest_area=sh[0]["area"], otsu_cov=p2.mask_coverage(om))

    i = 162
    img = load(i)
    lo, hi = ((0, 0, 0), (179, 255, 60))
    m = p2.morph(p2.hsv_mask(img, lo, hi), "close", 7)
    sh = p2.find_contours(m, 200)
    show(ax[1, 0], img, f"{name(i)} original: diver in black wetsuit, dark water")
    show(ax[1, 1], m, f"HSV 'dark' V≤60 + close7\ncoverage {p2.mask_coverage(m):.1%}")
    show(ax[1, 2], p2.draw_contours(img, sh), f"wetsuit joined to shadowed water/reef\nlargest area {sh[0]['area']:.0f}")
    am, _ = p2.gray_threshold(img, "adaptive", block=51, c=5, invert=True)
    show(ax[1, 3], p2.overlay(img, am), "adaptive inv: outlines texture everywhere\n"
                                        f"coverage {p2.mask_coverage(am):.1%}")
    log("P2", name(i), "FAIL dark lighting", f"lo={lo} hi={hi} close7", hsv_cov=p2.mask_coverage(m),
        largest_area=sh[0]["area"], n_contours=len(sh))
    save(fig, "p2_04_failure_cases.png",
         "P2 · failure cases: similar colours (top) and dark lighting/shadows (bottom)")


def p2_six():
    cases = [
        (0, ((95, 150, 40), (125, 255, 255)), "deep blue"),
        (18, ((35, 60, 40), (85, 255, 255)), "green seagrass/water"),
        (36, ((160, 60, 60), (10, 255, 255)), "red/pink coral (wraps)"),
        (270, ORANGE, "orange suit + lit reef"),
        (378, ((25, 80, 150), (50, 255, 255)), "yellow fins (hue ~41)"),
        (396, ((20, 120, 120), (35, 255, 255)), "yellow fish"),
        (594, ORANGE, "orange sea fan"),
        (666, ((10, 120, 90), (35, 255, 255)), "yellow coral"),
    ]
    fig, ax = plt.subplots(4, 4, figsize=(16, 12.5))
    for n, (i, (lo, hi), label) in enumerate(cases):
        img = load(i)
        m = p2.morph(p2.hsv_mask(img, lo, hi), "open", 5)
        sh = p2.find_contours(m, 200)
        om, t = p2.gray_threshold(img, "otsu")
        r, c = divmod(n, 2)
        show(ax[r, c * 2], p2.draw_contours(p2.overlay(img, m), sh, label=False),
             f"{name(i)} {label}\nH{lo[0]}-{hi[0]} S{lo[1]}+ V{lo[2]}+: cov {p2.mask_coverage(m):.0%}, {len(sh)} contours")
        show(ax[r, c * 2 + 1], p2.overlay(img, om, (0, 255, 255)), f"Otsu T={t:.0f}: cov {p2.mask_coverage(om):.0%}")
        log("P2", name(i), "HSV range + open5 vs Otsu", f"{label}: lo={lo} hi={hi}",
            hsv_cov=p2.mask_coverage(m), n_contours=len(sh), otsu_T=t, otsu_cov=p2.mask_coverage(om))
    save(fig, "p2_05_eight_images.png",
         "P2 · colour range (magenta) vs Otsu brightness split (yellow) on 8 images")


# =====================================================================
# PROJECT 3 - Edge & Feature Explorer
# =====================================================================

def p3_main():
    i = 252
    img = load(i)
    g = p3.to_gray(img)
    gb = p3.preblur(g, "gaussian", 3)
    gx, gy, mag = p3.sobel(gb, 3)
    lap = p3.laplacian(gb, 3)
    can = p3.canny(gb, 50, 150)
    fig, ax = plt.subplots(2, 4, figsize=(17, 6.5))
    show(ax[0, 0], img, f"{name(i)} original")
    show(ax[0, 1], g, "grayscale")
    show(ax[0, 2], gx, "Sobel x (vertical edges)")
    show(ax[0, 3], gy, "Sobel y (horizontal edges)")
    show(ax[1, 0], mag, "Sobel magnitude k=3")
    show(ax[1, 1], p3.threshold_edges(mag, 80), f"Sobel ≥80: density {p3.edge_density(p3.threshold_edges(mag, 80)):.1%}")
    show(ax[1, 2], lap, "Laplacian k=3 (2nd derivative)")
    show(ax[1, 3], can, f"Canny 50/150: density {p3.edge_density(can):.1%}")
    log("P3", name(i), "Sobel vs Laplacian vs Canny", "gauss3; sobel k3 t80; canny 50/150",
        sobel_density=p3.edge_density(p3.threshold_edges(mag, 80)), canny_density=p3.edge_density(can))
    save(fig, "p3_01_sobel_laplacian_canny.png", f"P3 · {name(i)} · all with Gaussian blur k=3 first")


def p3_compare_methods():
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for row, i in enumerate([0, 378]):
        img = load(i)
        g = p3.preblur(p3.to_gray(img), "gaussian", 5)
        _, _, mag = p3.sobel(g, 3)
        se = p3.threshold_edges(mag, 70)
        le = p3.threshold_edges(p3.laplacian(g, 3), 70)
        ce = p3.canny(g, 40, 120)
        show(ax[row, 0], img, f"{name(i)}")
        show(ax[row, 1], se, f"Sobel mag ≥70: {p3.edge_density(se):.1%}")
        show(ax[row, 2], le, f"|Laplacian| ≥70: {p3.edge_density(le):.1%}")
        show(ax[row, 3], ce, f"Canny 40/120: {p3.edge_density(ce):.1%}")
        log("P3", name(i), "method compare", "gauss5; sobel t70; lap t70; canny 40/120",
            sobel=p3.edge_density(se), laplacian=p3.edge_density(le), canny=p3.edge_density(ce))
    save(fig, "p3_02_method_comparison.png", "P3 · Sobel vs Laplacian vs Canny, same blur (Gaussian k=5)")


def p3_blur():
    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    # helps: busy reef texture
    i = 414
    img = load(i)
    g = p3.to_gray(img)
    show(ax[0, 0], img, f"{name(i)} dense table-coral texture")
    for a, k in zip(ax[0, 1:], [1, 5, 9]):
        e = p3.canny(p3.preblur(g, "gaussian", k), 50, 150)
        show(a, e, f"Gaussian k={k} then Canny 50/150\ndensity {p3.edge_density(e):.1%}")
        log("P3", name(i), "blur before Canny (helps)", f"gauss k={k}; canny 50/150", density=p3.edge_density(e))
    # hurts: thin urchin spines
    i = 612
    img = load(i)
    g = p3.to_gray(img)
    ys, xs = slice(150, 450), slice(300, 600)
    show(ax[1, 0], img[ys, xs], f"{name(i)} zoom: thin urchin spines")
    for a, k in zip(ax[1, 1:], [1, 5, 9]):
        e = p3.canny(p3.preblur(g, "gaussian", k), 50, 150)[ys, xs]
        show(a, e, f"Gaussian k={k} then Canny 50/150\ndensity in zoom {p3.edge_density(e):.1%}")
        log("P3", name(i), "blur before Canny (hurts)", f"gauss k={k}; canny 50/150; zoom y150:450 x300:600",
            density=p3.edge_density(e))
    save(fig, "p3_03_blur_helps_and_hurts.png",
         "P3 · blur first: removes texture clutter (top) but erases thin spines (bottom)")


def p3_thresholds():
    i = 0
    img = load(i)
    g = p3.preblur(p3.to_gray(img), "gaussian", 5)
    fig, ax = plt.subplots(1, 5, figsize=(21, 3.8))
    show(ax[0], img, name(i))
    for a, (lo, hi) in zip(ax[1:], [(10, 30), (50, 150), (120, 250)]):
        e = p3.canny(g, lo, hi)
        show(a, e, f"Canny {lo}/{hi}: {p3.edge_density(e):.1%}")
        log("P3", name(i), "Canny threshold sweep", f"gauss5; {lo}/{hi}", density=p3.edge_density(e))
    e, (lo, hi) = p3.auto_canny(g)
    show(ax[4], e, f"auto (median±33%) {lo}/{hi}: {p3.edge_density(e):.1%}")
    log("P3", name(i), "Canny auto", f"gauss5; {lo}/{hi}", density=p3.edge_density(e))
    save(fig, "p3_04_canny_thresholds.png", f"P3 · {name(i)} · changing Canny thresholds (Gaussian k=5 first)")


def p3_pyramid():
    i = 378
    img = load(i)
    pyr = p3.gaussian_pyramid(img, 4)
    fig, ax = plt.subplots(2, 4, figsize=(17, 6.5))
    for j, level in enumerate(pyr):
        e = p3.canny(p3.preblur(p3.to_gray(level), "gaussian", 3), 50, 150)
        show(ax[0, j], level, f"level {j}: {level.shape[1]}x{level.shape[0]}")
        show(ax[1, j], e, f"Canny 50/150 at level {j}: {p3.edge_density(e):.1%}")
        log("P3", name(i), "pyramid", f"level {j} {level.shape[1]}x{level.shape[0]}; gauss3; canny 50/150",
            density=p3.edge_density(e))
    save(fig, "p3_05_pyramid_scale.png", f"P3 · {name(i)} · Gaussian pyramid: the same Canny setting at 4 scales")


def p3_orb():
    i = 666
    img = load(i)
    views = [("rotated 30°", p3.rotate(img, 30)), ("perspective tilt 0.3", p3.perspective(img, 0.3)),
             ("half size", cv2.resize(img, None, fx=0.5, fy=0.5)), ("blurred k=9", cv2.GaussianBlur(img, (9, 9), 0))]
    fig, ax = plt.subplots(2, 2, figsize=(18, 8.5))
    for a, (t, v) in zip(ax.ravel(), views):
        ka, kb, good = p3.orb_match(img, v, 1000)
        inl = p3.ransac_inliers(ka, kb, good)
        a.imshow(cv2.cvtColor(p3.draw_matches(img, ka, v, kb, good), cv2.COLOR_BGR2RGB))
        a.set_title(f"original vs {t}: {len(ka)} / {len(kb)} keypoints, {len(good)} ratio-test matches, {inl} RANSAC inliers", fontsize=9)
        a.axis("off")
        log("P3", name(i), "ORB match", f"original vs {t}; nfeatures=1000 ratio=0.75",
            kp_a=len(ka), kp_b=len(kb), good=len(good), ransac_inliers=inl)
    save(fig, "p3_06_orb_matching.png", f"P3 · {name(i)} · ORB keypoints matched across transformed views")


def p3_six():
    ids = [18, 36, 162, 180, 270, 306, 396, 504]
    fig, ax = plt.subplots(4, 4, figsize=(16, 12.5))
    for n, i in enumerate(ids):
        img = load(i)
        g = p3.preblur(p3.to_gray(img), "gaussian", 5)
        e = p3.canny(g, 50, 150)
        ea, (lo, hi) = p3.auto_canny(g)
        r, c = divmod(n, 2)
        show(ax[r, c * 2], e, f"{name(i)} Canny 50/150: {p3.edge_density(e):.1%}")
        show(ax[r, c * 2 + 1], ea, f"auto {lo}/{hi}: {p3.edge_density(ea):.1%}")
        log("P3", name(i), "fixed vs auto Canny", f"gauss5; fixed 50/150; auto {lo}/{hi}",
            fixed=p3.edge_density(e), auto=p3.edge_density(ea))
    save(fig, "p3_07_eight_images.png", "P3 · fixed Canny 50/150 vs median-based auto thresholds on 8 images")


def p3_failure():
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for row, i in enumerate([306, 180]):
        img = load(i)
        g = p3.preblur(p3.to_gray(img), "gaussian", 5)
        e = p3.canny(g, 50, 150)
        cl = p3.to_gray(p1.clahe(img, 2.5, 8))
        ec = p3.canny(p3.preblur(cl, "gaussian", 5), 50, 150)
        ec2 = p3.canny(p3.preblur(cl, "gaussian", 5), 20, 60)
        show(ax[row, 0], img, f"{name(i)} (low contrast, gray std {g.std():.1f})")
        show(ax[row, 1], e, f"Gaussian 5 + Canny 50/150: {p3.edge_density(e):.1%}\n(subject outline missing)")
        show(ax[row, 2], ec, f"CLAHE 2.5/8 first, Canny 50/150: {p3.edge_density(ec):.1%}")
        show(ax[row, 3], ec2, f"CLAHE 2.5/8 first, Canny 20/60: {p3.edge_density(ec2):.1%}")
        log("P3", name(i), "FAIL low contrast", "gauss5 canny 50/150 vs CLAHE2.5 first",
            plain=p3.edge_density(e), clahe=p3.edge_density(ec), clahe_low_thresh=p3.edge_density(ec2))
    save(fig, "p3_08_failure_low_contrast.png",
         "P3 · failure: fixed Canny thresholds miss low-contrast outlines; tested fix = CLAHE first")


def contact_sheet():
    fig, ax = plt.subplots(4, 4, figsize=(16, 10))
    for a, i in zip(ax.ravel(), SAMPLE):
        img = load(i)
        show(a, img, f"{name(i)}  {img.shape[1]}x{img.shape[0]}")
    save(fig, "00_sample_16_images.png", "The shared 16-image UIEB sample used in all three projects")


if __name__ == "__main__":
    contact_sheet()
    for f in [p1_inspect, p1_geometry, p1_filters, p1_kernel_and_contrast, p1_failures, p1_six,
              p2_main, p2_compare, p2_morph, p2_failures, p2_six,
              p3_main, p3_compare_methods, p3_blur, p3_thresholds, p3_pyramid, p3_orb, p3_six, p3_failure]:
        f()
    keys = ["project", "image", "operation", "settings", "measurements"]
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(ROWS)
    print("wrote results.csv with", len(ROWS), "rows")
