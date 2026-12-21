import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent

dataset_path = project_path / "dataset"

image_files = sorted([
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if not image_files:
    raise ValueError("No images found!")

image_path = image_files[0]

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Image loading failed!")

print("Image:", image_path.name)

# GRAYSCALE

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# SOBEL EDGE DETECTION

sobel_x = cv2.Sobel(
    gray,
    cv2.CV_64F,
    1,
    0,
    ksize=3
)

sobel_y = cv2.Sobel(
    gray,
    cv2.CV_64F,
    0,
    1,
    ksize=3
)

sobel = cv2.magnitude(
    sobel_x,
    sobel_y
)

sobel = cv2.convertScaleAbs(sobel)

# LAPLACIAN

laplacian = cv2.Laplacian(
    gray,
    cv2.CV_64F
)

laplacian = cv2.convertScaleAbs(
    laplacian
)

# CANNY EDGE DETECTION
canny = cv2.Canny(
    gray,
    100,
    200
)


image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 10)
)

results = [
    (image_rgb, "Original Image"),
    (gray, "Grayscale"),
    (sobel, "Sobel"),
    (laplacian, "Laplacian"),
    (canny, "Canny"),
]

for ax, (img, title) in zip(axes.flat, results):

    if len(img.shape) == 2:
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(img)

    ax.set_title(title)
    ax.axis("off")

axes[1, 2].axis("off")

plt.tight_layout()


save_path = (
    project_path /
    "screenshots" /
    "project3"
)

save_path.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    save_path / "edge_detection.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Edge detection completed!")


# BLUR BEFORE EDGE DETECTION
blurred = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
)

canny_original = cv2.Canny(
    gray,
    100,
    200
)

canny_blurred = cv2.Canny(
    blurred,
    100,
    200
)

# Compare
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(canny_original, cmap="gray")
plt.title("Canny Without Blur")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(canny_blurred, cmap="gray")
plt.title("Canny After Gaussian Blur")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "blur_comparison.png",
    dpi=150
)

plt.show()

# IMAGE PYRAMID
level1 = cv2.pyrDown(image)

level2 = cv2.pyrDown(level1)

level3 = cv2.pyrDown(level2)

pyramid = [
    (image, "Original"),
    (level1, "Level 1"),
    (level2, "Level 2"),
    (level3, "Level 3")
]

fig, axes = plt.subplots(
    1, 4,
    figsize=(16, 5)
)

for ax, (img, title) in zip(axes, pyramid):

    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    ax.imshow(img_rgb)
    ax.set_title(
        f"{title}\n{img.shape[1]}x{img.shape[0]}"
    )
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "image_pyramid.png",
    dpi=150
)

plt.show()
# GEOMETRIC TRANSFORMATION
rotated = cv2.rotate(
    image,
    cv2.ROTATE_90_CLOCKWISE
)

rotated_gray = cv2.cvtColor(
    rotated,
    cv2.COLOR_BGR2GRAY
)

rotated_edges = cv2.Canny(
    rotated_gray,
    100,
    200
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
)
plt.title("Rotated")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(rotated_edges, cmap="gray")
plt.title("Edges After Rotation")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "rotation_comparison.png",
    dpi=150
)

plt.show()