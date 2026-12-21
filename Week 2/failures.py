"""Documented failure cases. Each one is re-run live from its recorded settings.

Cases use images in Week2/sample/ (UIEB sample). Numbers were measured with the app code on the app-sized images (max 900 px).
"""
import cv2

import color_shape_detective as p2
import edge_feature_explorer as p3
import pixel_filter_studio as p1
import os
from common import SAMPLE_DIR, load_sample, to_rgb

CASES = [
    dict(
        project=1, image="15113.png", title="Median blur k=31 erases fine detail (and fades the blue line)",
        settings="Median blur, kernel 31 (kernel 15 and Gaussian k=5 shown in numbers below)",
        what="Rock texture is wiped out and the thin blue line is barely visible. Sharpness (variance of the Laplacian) falls from 35.9 (original) to 4.1 (median k=15) and 2.1 (median k=31); Gaussian k=5 gives 8.7 and bilateral (defaults) 17.4.",
        why="A median filter replaces each pixel with the middle value of a large window, so features narrower than about half the window are voted away along with the noise. The result looks smooth and 'clean' but is less correct.",
        next="Compare median k=3 and k=5 and bilateral on the same image and check whether the noise removed is worth the lost detail.",
        run=lambda im: (im, p1.apply_op(im, "Median blur", k=31)),
    ),
    dict(
        project=2, image="12336.png", title="Orange HSV range only half-finds the trumpetfish",
        settings="HSV H 5-25, S 120-255, V 100-255; opening, ellipse kernel 5, 1 iteration; min area 300 px. "
                 "(Same settings on 15426.png give a reasonable result: exactly the 2 orange bands, 2 contours.)",
        what="One contour (about 15,800 px, bounding box 403x117) covers only the pinker back half of the fish, with holes. The yellow-green head and snout are missing. A grayscale Otsu threshold on the same image is worse in another way: 35% of the pixels are white and it gives 17 contours of rock and fish mixed together.",
        why="The fish is not one colour: the head is yellow-green, the body orange-pink, and the water/rock behind it share some of the same hues. A single HSV box cannot follow that.",
        next="Widen the hue range to include yellow-green and add 'close' morphology, then check whether the background rock starts being included.",
        run=lambda im: (im, p2.draw_shapes(im, p2.find_shapes(p2.morph(p2.hsv_mask(im, 5, 25, 120, 255, 100, 255), "open", 5, "ellipse", 1), 300))),
    ),
    dict(
        project=3, image="15113.png", title="Canny after a 21x21 blur finds no edges at all",
        settings="Gaussian pre-blur k=21, Canny 60/150 (no blur: 12,382 edge px; blur k=9: 3,041 edge px)",
        what="With k=9 the rock-texture clutter is gone but the blue line survives (a useful use of blur). With k=21 the output is completely black, so the line and the hand outline are lost as well.",
        why="A large blur lowers gradient magnitude everywhere below the fixed Canny thresholds.",
        next="Lower the Canny thresholds in step with the blur (for example 10/30) and see which boundaries return first.",
        run=lambda im: (im, p3.edges(im, "Canny", 21, t1=60, t2=150)),
    ),
]


def render(st):
    st.header("Documented failure cases")
    st.caption("One per project. Each result is recomputed from the recorded settings, not a stored screenshot.")
    for c in CASES:
        with st.expander(f"Project {c['project']}: {c['title']}", expanded=True):
            if not os.path.exists(os.path.join(SAMPLE_DIR, c["image"])):
                st.info(f"`{c['image']}` is not in `sample/`, so this case cannot be re-run. Add that file to see it.")
                st.markdown(f"**What went wrong:** {c['what']}\n\n**Likely reason:** {c['why']}\n\n**Next test:** {c['next']}")
                continue
            img = load_sample(c["image"])
            before, after = c["run"](img)
            a, b = st.columns(2)
            a.image(to_rgb(before), caption=f"Before: {c['image']}", width='stretch')
            b.image(to_rgb(after), caption=f"After: {c['settings']}", width='stretch')
            st.markdown(f"**What went wrong:** {c['what']}\n\n**Likely reason:** {c['why']}\n\n**Next test:** {c['next']}")
